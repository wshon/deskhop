use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use thiserror::Error;

use nokhwa::utils::{CameraIndex, RequestedFormat};
use nokhwa::Camera;

use crate::decoder::{
    Decoder, GpuDecoder,
    decode_yuyv_to_color32_scalar, decode_yuyv_to_color32_simd,
    rgb_to_color32,
};

#[derive(Debug, Error)]
pub enum CameraError {
    #[error("Camera initialization failed: {0}")]
    InitError(String),

    #[error("Frame capture failed: {0}")]
    FrameError(String),
}

pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
    avx2_available: bool,
    raw_yuyv_buf: Vec<u8>,
    rgb_buf: Vec<u8>,
}

impl CameraCapture {
    pub fn new(
        index: CameraIndex,
        requested_format: RequestedFormat,
        decoder: Decoder,
    ) -> Result<Self, CameraError> {
        let mut camera = Camera::new(index, requested_format)
            .map_err(|e| CameraError::InitError(e.to_string()))?;

        camera
            .open_stream()
            .map_err(|e| CameraError::InitError(e.to_string()))?;

        let format = camera.camera_format();
        let (width, height) = (format.width(), format.height());

        let supported = camera.compatible_fourcc();
        eprintln!(
            "Camera format: {:?} {}x{} @{}fps decoder={:?}",
            format.format(),
            width,
            height,
            format.frame_rate(),
            decoder
        );
        if let Ok(formats) = &supported {
            eprintln!("Supported formats: {:?}", formats);
        }

        Ok(Self {
            camera,
            width,
            height,
            avx2_available: is_x86_feature_detected!("avx2"),
            raw_yuyv_buf: Vec::new(),
            rgb_buf: Vec::new(),
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let res = buffer.resolution();
        let width = res.width_x;
        let height = res.height_y;
        self.width = width;
        self.height = height;

        let is_yuyv = buffer.source_frame_format() == nokhwa::utils::FrameFormat::YUYV;

        if is_yuyv {
            let expected_len = width as usize * height as usize * 2;
            let raw = buffer.buffer();
            if raw.len() < expected_len {
                return Err(CameraError::FrameError(format!(
                    "YUYV buffer too small: {} < {} ({}x{})",
                    raw.len(),
                    expected_len,
                    width,
                    height
                )));
            }
            self.raw_yuyv_buf.resize(expected_len, 0);
            self.raw_yuyv_buf[..expected_len].copy_from_slice(&raw[..expected_len]);
            Ok(Frame {
                raw_yuyv: std::mem::take(&mut self.raw_yuyv_buf),
                rgb_data: Vec::new(),
                width,
                height,
            })
        } else {
            let img = buffer
                .decode_image::<nokhwa::pixel_format::RgbFormat>()
                .map_err(|e| CameraError::FrameError(e.to_string()))?;
            Ok(Frame {
                raw_yuyv: Vec::new(),
                width: img.width(),
                height: img.height(),
                rgb_data: img.to_vec(),
            })
        }
    }

    pub fn decode(
        &mut self,
        frame: &Frame,
        decoder: Decoder,
        gpu_decoder: &mut Option<GpuDecoder>,
    ) -> Vec<egui::Color32> {
        let w = frame.width() as usize;
        let h = frame.height() as usize;
        let n = w * h;
        let mut pixels = vec![egui::Color32::BLACK; n];

        if !frame.raw_yuyv.is_empty() {
            let yuyv = &frame.raw_yuyv;
            match decoder {
                Decoder::Gpu => {
                    let ok = gpu_decoder.as_mut()
                        .and_then(|dec| dec.decode(yuyv, w as u32, h as u32).ok());
                    match ok {
                        Some(result) => {
                            if let Some(px) = result.pixels {
                                return px;
                            }
                            decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h)
                        }
                        None => decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h),
                    }
                }
                Decoder::Scalar => {
                    decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h);
                }
                Decoder::Simd => {
                    if self.avx2_available {
                        decode_yuyv_to_color32_simd(yuyv, &mut pixels, w, h);
                    } else {
                        decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h);
                    }
                }
                Decoder::Nokhwa => {
                    self.rgb_buf.resize(n * 3, 0);
                    let _ = nokhwa::utils::buf_yuyv422_to_rgb(yuyv, &mut self.rgb_buf, false);
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
            }
        } else {
            rgb_to_color32(&frame.rgb_data, &mut pixels);
        }
        pixels
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        let _ = self.camera.stop_stream();
    }
}

pub struct Frame {
    raw_yuyv: Vec<u8>,
    rgb_data: Vec<u8>,
    width: u32,
    height: u32,
}

impl Frame {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn raw_yuyv(&self) -> &[u8] {
        &self.raw_yuyv
    }
}

pub struct InterFrameInterval {
    last_time: Mutex<Option<Instant>>,
    interval_ms: AtomicU32,
}

impl InterFrameInterval {
    pub fn new() -> Self {
        Self {
            last_time: Mutex::new(None),
            interval_ms: AtomicU32::new(0),
        }
    }

    pub fn tick(&self) {
        let now = Instant::now();
        let mut last = self.last_time.lock().unwrap();
        if let Some(prev) = *last {
            let interval = now.duration_since(prev).as_secs_f32() * 1000.0;
            self.interval_ms.store(interval as u32, Ordering::Relaxed);
        }
        *last = Some(now);
    }

    pub fn interval_ms(&self) -> u32 {
        self.interval_ms.load(Ordering::Relaxed)
    }
}

pub struct SharedInterFrameInterval {
    inner: Mutex<InterFrameInterval>,
}

impl SharedInterFrameInterval {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(InterFrameInterval::new()),
        }
    }

    pub fn tick(&self) {
        self.inner.lock().unwrap().tick();
    }

    pub fn interval_ms(&self) -> u32 {
        self.inner.lock().unwrap().interval_ms()
    }
}

pub struct SwapBuffer {
    buffers: [Option<TimestampedFrame>; 2],
    write_index: usize,
}

impl SwapBuffer {
    pub fn new() -> Self {
        Self {
            buffers: [None, None],
            write_index: 0,
        }
    }

    pub fn write(&mut self, frame: TimestampedFrame) {
        self.buffers[self.write_index] = Some(frame);
        self.write_index ^= 1;
    }

    pub fn read(&mut self) -> Option<TimestampedFrame> {
        let read_idx = self.write_index ^ 1;
        self.buffers[read_idx].take()
    }
}

pub struct SharedSwapBuffer {
    inner: Mutex<SwapBuffer>,
}

impl SharedSwapBuffer {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SwapBuffer::new()),
        }
    }

    pub fn write(&self, frame: TimestampedFrame) {
        self.inner.lock().unwrap().write(frame);
    }

    pub fn read(&self) -> Option<TimestampedFrame> {
        self.inner.lock().unwrap().read()
    }
}

pub struct TimestampedFrame {
    pub pixels: Vec<egui::Color32>,
    pub width: u32,
    pub height: u32,
    pub capture_time: Instant,
    pub gpu_texture_index: Option<usize>,
    pub gpu_textures_resized: bool,
}
