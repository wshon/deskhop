use std::sync::Arc;
use std::thread;
use thiserror::Error;

use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;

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
    running: Arc<std::sync::atomic::AtomicBool>,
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

        let (width, height) = camera
            .camera_format()
            .map(|f| (f.width(), f.height()))
            .unwrap_or((640, 480));

        Ok(Self {
            camera,
            width,
            height,
            running: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let frame = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;

        let decoded = frame.decode_image::<RgbFormat>()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;

        Ok(Frame {
            data: decoded.to_vec(),
            width: decoded.width(),
            height: decoded.height(),
        })
    }

    pub fn is_running(&self) -> bool {
        self.running.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        self.running.store(false, std::sync::atomic::Ordering::Relaxed);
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
