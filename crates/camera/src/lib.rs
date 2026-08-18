use std::sync::Mutex;
use std::time::{Duration, Instant};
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
    /// 实测帧送达间隔（平滑），驱动报告的帧率不可靠时以此为据。
    frame_interval: Duration,
    prev_read_end: Option<Instant>,
    read_count: u32,
    read_elapsed: Duration,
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
            prev_read_end: None,
            read_count: 0,
            read_elapsed: Duration::ZERO,
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let buffer = self.fresh_buffer()?;
        let capture_ts = buffer.capture_timestamp();
        let read_elapsed = self.read_elapsed;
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
                capture_ts,
                read_elapsed,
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
                capture_ts,
                read_elapsed,
            })
        }
    }

    /// MF 的 ReadSample 是同步拉取，且总是返回最旧样本：消费慢于生产
    /// （解码超时、启动积压等）时队列积压，延迟只增不减。部分驱动的
    /// 样本时间戳不可靠（QPC 时钟基准），因此不用时间戳，改用读取阻塞
    /// 时间判断：队列排空时 ReadSample 会阻塞约一个帧间隔；立即返回则
    /// 说明队列里还有更新的样本——丢弃当前帧继续拉，直到阻塞（拿到
    /// 最新帧）或达到跳帧上限。
    fn fresh_buffer(&mut self) -> Result<nokhwa::Buffer, CameraError> {
        const MAX_SKIPS_PER_READ: u32 = 20;
        let mut skipped = 0u32;
        loop {
            let t = Instant::now();
            let buffer = self
                .camera
                .frame()
                .map_err(|e| CameraError::FrameError(e.to_string()))?;
            let elapsed = t.elapsed();
            self.read_elapsed = elapsed;
            self.update_frame_interval(t);
            if self.read_count >= 2
                && elapsed < self.frame_interval / 4
                && skipped < MAX_SKIPS_PER_READ
            {
                skipped += 1;
                if skipped <= 2 {
                    eprintln!(
                        "Dropping backlogged frame (read took {elapsed:?}, interval {:?})",
                        self.frame_interval
                    );
                }
                continue;
            }
            return Ok(buffer);
        }
    }

    /// 连续两次读返回的间隔恒等于真实生产间隔（队列排空时读阻塞到下一
    /// 帧，积压时快速读出排队的帧），因此实测间隔不依赖驱动报告的帧率。
    fn update_frame_interval(&mut self, read_end: Instant) {
        if let Some(prev) = self.prev_read_end {
            let delta = read_end.duration_since(prev);
            if delta >= Duration::from_millis(1) && delta <= Duration::from_secs(1) {
                self.frame_interval = if self.read_count <= 1 {
                    delta
                } else {
                    (self.frame_interval + delta) / 2
                };
            }
        }
        self.prev_read_end = Some(read_end);
        self.read_count += 1;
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
    capture_ts: Option<Duration>,
    read_elapsed: Duration,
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

    /// MF 样本时间戳（自 UNIX_EPOCH）。注意部分驱动的样本时间戳基于
    /// QPC 时钟，与墙钟偏差巨大，用作采集时刻前必须先校验可信度。
    pub fn capture_ts(&self) -> Option<Duration> {
        self.capture_ts
    }

    /// 本次取帧阻塞耗时（ReadSample 等待）。
    pub fn read_elapsed(&self) -> Duration {
        self.read_elapsed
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
    /// 帧请求时刻（Instant），仅用于 UI 去重。
    pub capture_time: Instant,
    /// MF 样本时间戳（自 UNIX_EPOCH），可信时用于计算真实采集时刻。
    pub capture_ts: Option<Duration>,
    /// 本次取帧阻塞耗时，用于时间戳不可信时估计采集时刻。
    pub read_elapsed: Duration,
    pub gpu_texture_index: Option<usize>,
    pub gpu_textures_resized: bool,
}
