use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

use nokhwa::utils::{CameraIndex, RequestedFormat};
use nokhwa::Camera;

use deskhop_mirror_decoder::Decoder;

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
    frame_interval: Duration,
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
            frame_interval: if format.frame_rate() > 0 {
                Duration::from_secs_f64(1.0 / format.frame_rate() as f64)
            } else {
                Duration::from_millis(33)
            },
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let buffer = self.fresh_buffer()?;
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
            Ok(Frame {
                raw_yuyv: raw[..expected_len].to_vec(),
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

    /// MediaFoundation 的 ReadSample 同步返回"最旧"样本：一旦消费慢于生产
    /// （解码超时、启动积压等），SourceReader 队列会积压且延迟只增不减。
    /// 这里用样本的采集时间戳（MF 提供的近似壁钟时间）判断帧龄，跳过明显
    /// 滞后的帧，直到取到新鲜的帧为止。
    fn fresh_buffer(&mut self) -> Result<nokhwa::Buffer, CameraError> {
        const MAX_SKIPS_PER_READ: u32 = 20;
        let stale_after = Duration::from_secs_f64(self.frame_interval.as_secs_f64() * 2.5);
        let mut skipped = 0u32;
        loop {
            let buffer = self
                .camera
                .frame()
                .map_err(|e| CameraError::FrameError(e.to_string()))?;
            if let Some(ts) = buffer.capture_timestamp() {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default();
                let age = now.saturating_sub(ts);
                if age > stale_after && skipped < MAX_SKIPS_PER_READ {
                    skipped += 1;
                    if skipped <= 2 {
                        eprintln!("Dropping stale frame (age {age:?} > {stale_after:?})");
                    }
                    continue;
                }
            }
            return Ok(buffer);
        }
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

    pub fn rgb_data(&self) -> &[u8] {
        &self.rgb_data
    }
}

pub struct SharedInterFrameInterval {
    inner: std::sync::Mutex<InterFrameIntervalInner>,
}

struct InterFrameIntervalInner {
    last_time: Option<Instant>,
    interval_ms: u32,
}

impl SharedInterFrameInterval {
    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(InterFrameIntervalInner {
                last_time: None,
                interval_ms: 0,
            }),
        }
    }

    pub fn tick(&self) {
        let mut inner = self.inner.lock().unwrap();
        let now = Instant::now();
        if let Some(prev) = inner.last_time {
            inner.interval_ms = (now.duration_since(prev).as_secs_f32() * 1000.0) as u32;
        }
        inner.last_time = Some(now);
    }

    pub fn interval_ms(&self) -> u32 {
        self.inner.lock().unwrap().interval_ms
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
