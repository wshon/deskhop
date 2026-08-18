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
        let t = Instant::now();
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        self.read_elapsed = t.elapsed();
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

/// 运行期统计：min / avg / max / RT（毫秒），基于最近 `WINDOW` 帧的
/// 滑动窗口——偶发尖峰滚出窗口即消失，avg 反映当前状态而非全生命周期。
/// 生产线程 push，UI 线程读取。
#[derive(Clone)]
pub struct Stats {
    buf: Vec<f32>,
    head: usize,
    /// 累计样本数（区分窗口未填满与已满）。
    total: u64,
    last_ms: f32,
    min_ms: f32,
    max_ms: f32,
    sum_ms: f64,
}

/// 窗口帧数：30fps 下约 10 秒，60fps 下约 5 秒。
const WINDOW: usize = 300;

impl Stats {
    pub fn new(window: usize) -> Self {
        Self {
            buf: vec![0.0; window.max(1)],
            head: 0,
            total: 0,
            last_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
            sum_ms: 0.0,
        }
    }

    pub fn push(&mut self, ms: f32) {
        self.last_ms = ms;
        let n = self.buf.len();
        // 窗口未满时 head 处是占位 0.0，减掉无影响，统一处理。
        let evicted = self.buf[self.head];
        let full = self.total >= n as u64;
        self.buf[self.head] = ms;
        self.head = (self.head + 1) % n;
        self.total += 1;
        self.sum_ms += (ms - evicted) as f64;
        // 被淘汰值若是当前极值，先写新值再重扫，避免扫到已淘汰样本。
        if full && (evicted == self.min_ms || evicted == self.max_ms) {
            self.recompute_extrema();
        }
        if self.total == 1 || ms < self.min_ms {
            self.min_ms = ms;
        }
        if ms > self.max_ms {
            self.max_ms = ms;
        }
    }

    /// 窗口内样本数（未填满时等于累计数）。
    fn filled(&self) -> usize {
        self.total.min(self.buf.len() as u64) as usize
    }

    fn recompute_extrema(&mut self) {
        let n = self.buf.len();
        let filled = self.filled();
        let start = (self.head + n - filled) % n;
        let mut min = f32::MAX;
        let mut max = f32::MIN;
        for i in 0..filled {
            let v = self.buf[(start + i) % n];
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }
        self.min_ms = min;
        self.max_ms = max;
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.buf.len());
    }

    pub fn count(&self) -> u64 {
        self.total
    }

    pub fn last_ms(&self) -> f32 {
        self.last_ms
    }

    pub fn min_ms(&self) -> f32 {
        self.min_ms
    }

    pub fn avg_ms(&self) -> f32 {
        let filled = self.filled();
        if filled > 0 {
            (self.sum_ms / filled as f64) as f32
        } else {
            0.0
        }
    }

    pub fn max_ms(&self) -> f32 {
        self.max_ms
    }
}

impl Default for Stats {
    fn default() -> Self {
        Self::new(WINDOW)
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
        self.inner.lock().unwrap().stats.clone()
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

#[cfg(test)]
mod tests {
    use super::Stats;

    #[test]
    fn stats_window_avg_matches_direct_sum() {
        let mut s = Stats::new(16);
        let mut sum = 0.0f64;
        for i in 1..=100_000u64 {
            let x = (i % 97) as f32 * 0.5 + 10.0;
            s.push(x);
            sum += x as f64;
            let filled = i.min(16);
            if i > 16 {
                let evicted = ((i - 16) % 97) as f32 * 0.5 + 10.0;
                sum -= evicted as f64;
            }
            let expected = (sum / filled as f64) as f32;
            assert!((s.avg_ms() - expected).abs() < 1e-3, "i={i}");
        }
    }

    #[test]
    fn stats_window_slides_out_spikes() {
        let mut s = Stats::new(4);
        for x in [1.0, 2.0, 3.0, 4.0] {
            s.push(x);
        }
        assert_eq!(s.min_ms(), 1.0);
        assert_eq!(s.max_ms(), 4.0);
        assert_eq!(s.avg_ms(), 2.5);

        // 尖峰进入窗口
        s.push(100.0);
        assert_eq!(s.max_ms(), 100.0);
        assert_eq!(s.min_ms(), 2.0); // 1.0 已被淘汰
        assert_eq!(s.avg_ms(), (2.0 + 3.0 + 4.0 + 100.0) / 4.0);

        // 尖峰滚出窗口（需 4 次 push 淘汰 100）
        for _ in 0..4 {
            s.push(3.0);
        }
        assert_eq!(s.max_ms(), 3.0);
        assert_eq!(s.min_ms(), 3.0);
        assert_eq!(s.avg_ms(), 3.0);
    }
}
