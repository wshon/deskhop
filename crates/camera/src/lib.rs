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
    /// （解码超时、启动积压等）时队列积压，延迟只增不减。队列排空时
    /// ReadSample 会阻塞约一个帧间隔；几乎立即返回则说明队列里还有更新
    /// 的样本——丢弃当前帧继续拉，直到阻塞（拿到最新帧）或达到跳帧上限。
    fn fresh_buffer(&mut self) -> Result<nokhwa::Buffer, CameraError> {
        const MAX_SKIPS_PER_READ: u32 = 20;
        // 积压时读返回 <1ms；正常阻塞读至少一个帧间隔（30fps≈33ms）。
        // 固定阈值不依赖驱动报告的帧率（UVC 驱动常报告错误值）。
        const FAST_READ: Duration = Duration::from_millis(5);
        let mut skipped = 0u32;
        loop {
            let t = Instant::now();
            let buffer = self
                .camera
                .frame()
                .map_err(|e| CameraError::FrameError(e.to_string()))?;
            let elapsed = t.elapsed();
            self.read_elapsed = elapsed;
            if elapsed < FAST_READ && skipped < MAX_SKIPS_PER_READ {
                skipped += 1;
                if skipped <= 2 {
                    eprintln!("Dropping backlogged frame (read took {elapsed:?} < {FAST_READ:?})");
                }
                continue;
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

/// 运行期统计：min / avg / max（毫秒）。生产线程 push，UI 线程读取。
#[derive(Clone, Copy, Default)]
pub struct Stats {
    count: u64,
    min_ms: f32,
    sum_ms: f32,
    max_ms: f32,
}

impl Stats {
    pub fn push(&mut self, ms: f32) {
        if self.count == 0 || ms < self.min_ms {
            self.min_ms = ms;
        }
        if ms > self.max_ms {
            self.max_ms = ms;
        }
        self.sum_ms += ms;
        self.count += 1;
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn min_ms(&self) -> f32 {
        self.min_ms
    }

    pub fn avg_ms(&self) -> f32 {
        if self.count > 0 {
            self.sum_ms / self.count as f32
        } else {
            0.0
        }
    }

    pub fn max_ms(&self) -> f32 {
        self.max_ms
    }
}

pub struct SharedInterFrameInterval {
    inner: std::sync::Mutex<InterFrameIntervalInner>,
}

struct InterFrameIntervalInner {
    last_time: Option<Instant>,
    stats: Stats,
}

impl SharedInterFrameInterval {
    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(InterFrameIntervalInner {
                last_time: None,
                stats: Stats::default(),
            }),
        }
    }

    pub fn tick(&self) {
        let mut inner = self.inner.lock().unwrap();
        let now = Instant::now();
        if let Some(prev) = inner.last_time {
            inner.stats.push(now.duration_since(prev).as_secs_f32() * 1000.0);
        }
        inner.last_time = Some(now);
    }

    pub fn stats(&self) -> Stats {
        self.inner.lock().unwrap().stats
    }

    pub fn reset(&self) {
        self.inner.lock().unwrap().stats.reset();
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
