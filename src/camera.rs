use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use thiserror::Error;

use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};
use nokhwa::Camera;
use egui::ColorImage;

#[derive(Debug, Error)]
pub enum CameraError {
    #[error("Camera initialization failed: {0}")]
    InitError(String),

    #[error("Frame capture failed: {0}")]
    FrameError(String),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Decoder {
    Nokhwa,
    Scalar,
    Simd,
}

impl std::fmt::Display for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Decoder::Nokhwa => write!(f, "Nokhwa"),
            Decoder::Scalar => write!(f, "Scalar"),
            Decoder::Simd => write!(f, "SIMD"),
        }
    }
}

#[inline]
fn decode_yuyv_to_rgb_scalar(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    let pixel_count = width * height;
    if dst.len() < pixel_count * 3 {
        return;
    }

    let mut src_idx = 0;
    let mut dst_idx = 0;

    while dst_idx < pixel_count * 3 {
        let y0 = src[src_idx] as i32;
        let u = src[src_idx + 1] as i32;
        let y1 = src[src_idx + 2] as i32;
        let v = src[src_idx + 3] as i32;
        src_idx += 4;

        let c298 = (y0 - 16) * 298;
        let d = u - 128;
        let e = v - 128;

        let r0 = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        let g0 = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        let b0 = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u8;

        dst[dst_idx] = r0;
        dst[dst_idx + 1] = g0;
        dst[dst_idx + 2] = b0;
        dst_idx += 3;

        if dst_idx >= pixel_count * 3 {
            break;
        }

        let c2982 = (y1 - 16) * 298;

        let r1 = ((c2982 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        let g1 = ((c2982 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        let b1 = ((c2982 + 516 * d + 128) >> 8).clamp(0, 255) as u8;

        dst[dst_idx] = r1;
        dst[dst_idx + 1] = g1;
        dst[dst_idx + 2] = b1;
        dst_idx += 3;
    }
}

#[inline]
fn decode_yuyv_to_rgb_simd(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    let pixel_count = width * height;
    if dst.len() < pixel_count * 3 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { decode_yuyv_to_rgb_avx2(src, dst, width, height) };
            return;
        }
    }

    decode_yuyv_to_rgb_scalar(src, dst, width, height);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_yuyv_to_rgb_avx2(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    use std::arch::x86_64::*;

    let pixel_count = width * height;
    let total_bytes = pixel_count * 3;
    let mut src_idx = 0;
    let mut dst_idx = 0;

    while dst_idx + 12 <= total_bytes && src_idx + 16 <= src.len() {
        let chunk = _mm256_loadu_si256(src.as_ptr().add(src_idx) as *const __m256i);
        src_idx += 16;

        let y0 = _mm256_extract_epi8(chunk, 0) as i32;
        let u0 = _mm256_extract_epi8(chunk, 1) as i32;
        let y1 = _mm256_extract_epi8(chunk, 2) as i32;
        let v0 = _mm256_extract_epi8(chunk, 3) as i32;

        let c298_0 = (y0 - 16) * 298;
        let d = u0 - 128;
        let e = v0 - 128;

        let r0 = ((c298_0 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        let g0 = ((c298_0 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        let b0 = ((c298_0 + 516 * d + 128) >> 8).clamp(0, 255) as u8;

        dst[dst_idx] = r0;
        dst[dst_idx + 1] = g0;
        dst[dst_idx + 2] = b0;
        dst_idx += 3;

        if dst_idx >= total_bytes {
            break;
        }

        let c298_1 = (y1 - 16) * 298;

        let r1 = ((c298_1 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        let g1 = ((c298_1 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        let b1 = ((c298_1 + 516 * d + 128) >> 8).clamp(0, 255) as u8;

        dst[dst_idx] = r1;
        dst[dst_idx + 1] = g1;
        dst[dst_idx + 2] = b1;
        dst_idx += 3;
    }

    if dst_idx < total_bytes {
        decode_yuyv_to_rgb_scalar(&src[src_idx..], &mut dst[dst_idx..], width, height);
    }
}

pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
    decoder: Decoder,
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
        eprintln!("Camera format: {:?} {}x{}", format.format(), width, height);
        if let Ok(formats) = &supported {
            eprintln!("Supported formats: {:?}", formats);
        }

        Ok(Self {
            camera,
            width,
            height,
            decoder,
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn decoder(&self) -> Decoder {
        self.decoder
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let t0 = Instant::now();
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let frame_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let t1 = Instant::now();

        let width = self.width as usize;
        let height = self.height as usize;
        let expected_len = width * height * 2;
        let raw = buffer.buffer();

        if raw.len() < expected_len {
            return Err(CameraError::FrameError(format!(
                "buffer too small: {} < {}",
                raw.len(),
                expected_len
            )));
        }

        let mut rgb = vec![0u8; width * height * 3];

        match self.decoder {
            Decoder::Nokhwa => {
                let decoded = buffer
                    .decode_image::<RgbFormat>()
                    .map_err(|e| CameraError::FrameError(e.to_string()))?;
                rgb = decoded.to_vec();
            }
            Decoder::Scalar => {
                decode_yuyv_to_rgb_scalar(raw, &mut rgb, width, height);
            }
            Decoder::Simd => {
                decode_yuyv_to_rgb_simd(raw, &mut rgb, width, height);
            }
        }

        let decode_ms = t1.elapsed().as_secs_f32() * 1000.0;

        let t2 = Instant::now();
        let data = rgb;
        let copy_ms = t2.elapsed().as_secs_f32() * 1000.0;

        eprintln!("camera timing: frame={:.1}ms decode={:.1}ms copy={:.1}ms total={:.1}ms",
            frame_ms, decode_ms, copy_ms,
            frame_ms + decode_ms + copy_ms
        );

        Ok(Frame {
            data,
            width: self.width,
            height: self.height,
        })
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        let _ = self.camera.stop_stream();
    }
}

pub struct Frame {
    data: Vec<u8>,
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

    pub fn to_vec(&self) -> Vec<u8> {
        self.data.clone()
    }
}

pub struct TimestampedFrame {
    pub frame: Arc<ColorImage>,
    pub capture_time: Instant,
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
    buffers: [Option<Arc<TimestampedFrame>>; 2],
    write_index: usize,
}

impl SwapBuffer {
    pub fn new() -> Self {
        Self {
            buffers: [None, None],
            write_index: 0,
        }
    }

    pub fn write(&mut self, frame: Arc<TimestampedFrame>) {
        self.buffers[self.write_index] = Some(frame);
        self.write_index ^= 1;
    }

    pub fn read(&self) -> Option<Arc<TimestampedFrame>> {
        let read_idx = self.write_index ^ 1;
        self.buffers[read_idx].clone()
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

    pub fn write(&self, frame: Arc<TimestampedFrame>) {
        self.inner.lock().unwrap().write(frame);
    }

    pub fn read(&self) -> Option<Arc<TimestampedFrame>> {
        self.inner.lock().unwrap().read()
    }
}
