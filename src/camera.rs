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

pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
}

impl CameraCapture {
    pub fn new(
        index: CameraIndex,
        requested_format: RequestedFormat,
    ) -> Result<Self, CameraError> {
        let mut camera = Camera::new(index, requested_format)
            .map_err(|e| CameraError::InitError(e.to_string()))?;

        camera
            .open_stream()
            .map_err(|e| CameraError::InitError(e.to_string()))?;

        let format = camera.camera_format();
        let (width, height) = (format.width(), format.height());

        Ok(Self {
            camera,
            width,
            height,
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let t0 = Instant::now();
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let frame_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let t1 = Instant::now();
        let decoded = buffer.decode_image::<RgbFormat>()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let decode_ms = t1.elapsed().as_secs_f32() * 1000.0;

        let t2 = Instant::now();
        let data = decoded.to_vec();
        let copy_ms = t2.elapsed().as_secs_f32() * 1000.0;

        eprintln!("camera timing: frame={:.1}ms decode={:.1}ms copy={:.1}ms total={:.1}ms",
            frame_ms, decode_ms, copy_ms,
            frame_ms + decode_ms + copy_ms
        );

        Ok(Frame {
            data,
            width: decoded.width(),
            height: decoded.height(),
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
