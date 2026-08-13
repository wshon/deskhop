#![warn(clippy::all)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use eframe::egui::{self, TextureOptions, Vec2};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};

mod camera;
use camera::{
    decode_yuyv_to_rgb_scalar, decode_yuyv_to_rgb_simd, CameraCapture, Decoder, GpuDecoder,
    SharedInterFrameInterval, SharedSwapBuffer, TimestampedFrame,
};

struct DeskHopMirrorApp {
    frame_buffer: Arc<SharedSwapBuffer>,
    camera_running: Arc<AtomicBool>,
    status: String,
    ui_fps_counter: FPSCounter,
    camera_fps: Arc<CameraFpsCounter>,
    inter_frame_interval: Arc<SharedInterFrameInterval>,
    resolution: (u32, u32),
    texture_handle: Option<egui::TextureHandle>,
    decoder: Decoder,
    gpu_decoder: std::sync::Mutex<Option<GpuDecoder>>,
}

struct FPSCounter {
    frames: u32,
    last_update: Instant,
    fps: f32,
}

impl FPSCounter {
    fn new() -> Self {
        Self {
            frames: 0,
            last_update: Instant::now(),
            fps: 0.0,
        }
    }

    fn tick(&mut self) {
        self.frames += 1;
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_update).as_secs_f32();
        if elapsed >= 1.0 {
            self.fps = self.frames as f32 / elapsed;
            self.frames = 0;
            self.last_update = now;
        }
    }
}

struct CameraFpsCounter {
    frames: AtomicU32,
    last_update: Instant,
    fps: AtomicU32,
}

impl CameraFpsCounter {
    fn new() -> Self {
        Self {
            frames: AtomicU32::new(0),
            last_update: Instant::now(),
            fps: AtomicU32::new(0),
        }
    }

    fn tick(&self) {
        self.frames.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_update).as_secs_f32();
        if elapsed >= 1.0 {
            let count = self.frames.swap(0, Ordering::Relaxed);
            let fps = (count as f32 / elapsed).round() as u32;
            self.fps.store(fps, Ordering::Relaxed);
        }
    }

    fn fps(&self) -> u32 {
        self.fps.load(Ordering::Relaxed)
    }
}

impl DeskHopMirrorApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let frame_buffer = Arc::new(SharedSwapBuffer::new());
        let camera_running = Arc::new(AtomicBool::new(false));
        let camera_fps = Arc::new(CameraFpsCounter::new());
        let inter_frame_interval = Arc::new(SharedInterFrameInterval::new());

        Self {
            frame_buffer,
            camera_running,
            status: "Ready".to_string(),
            ui_fps_counter: FPSCounter::new(),
            camera_fps,
            inter_frame_interval,
            resolution: (640, 480),
            texture_handle: None,
            decoder: Decoder::Scalar,
            gpu_decoder: std::sync::Mutex::new(None),
        }
    }

    fn start_camera(&mut self) {
        if self.camera_running.load(Ordering::SeqCst) {
            return;
        }

        self.status = "Starting camera...".to_string();

        let buffer = self.frame_buffer.clone();
        let running = self.camera_running.clone();
        let camera_fps = self.camera_fps.clone();
        let inter_frame_interval = self.inter_frame_interval.clone();
        let decoder = self.decoder;

        std::thread::spawn(move || {
            let mut cam = match CameraCapture::new(
                CameraIndex::default(),
                RequestedFormat::new::<RgbFormat>(
                    nokhwa::utils::RequestedFormatType::AbsoluteHighestResolution,
                ),
                decoder,
            ) {
                Ok(cam) => cam,
                Err(e) => {
                    eprintln!("Camera init error: {e}");
                    return;
                }
            };

            let (_width, _height) = cam.resolution();
            running.store(true, Ordering::SeqCst);

            let mut frame_count = 0u32;

            while running.load(Ordering::SeqCst) {
                match cam.next_frame() {
                    Ok(frame) => {
                        camera_fps.tick();
                        inter_frame_interval.tick();
                        frame_count += 1;

                        if frame_count % 30 == 0 {
                            eprintln!("Camera captured frame #{}: {}x{}", frame_count, frame.width(), frame.height());
                        }

                        let color_image = if let Some(yuyv) = frame.raw_yuyv() {
                            if matches!(decoder, Decoder::Gpu) {
                                Arc::new(egui::ColorImage::from_rgb(
                                    [frame.width() as usize, frame.height() as usize],
                                    &vec![128u8; frame.width() as usize * frame.height() as usize * 3],
                                ))
                            } else {
                                let mut rgb = vec![0u8; frame.width() as usize * frame.height() as usize * 3];
                                decode_yuyv_to_rgb_scalar(yuyv, &mut rgb, frame.width() as usize, frame.height() as usize);
                                Arc::new(egui::ColorImage::from_rgb(
                                    [frame.width() as usize, frame.height() as usize],
                                    &rgb,
                                ))
                            }
                        } else {
                            Arc::new(egui::ColorImage::from_rgb(
                                [frame.width() as usize, frame.height() as usize],
                                &frame.to_vec(),
                            ))
                        };

                        let timestamped = TimestampedFrame {
                            frame: color_image,
                            raw_yuyv: frame.raw_yuyv.clone(),
                            width: frame.width(),
                            height: frame.height(),
                            capture_time: Instant::now(),
                        };

                        buffer.write(Arc::new(timestamped));
                    }
                    Err(e) => {
                        eprintln!("Camera frame error: {e}");
                        break;
                    }
                }
            }

            eprintln!("Camera thread stopped, total frames: {}", frame_count);
            running.store(false, Ordering::SeqCst);
        });

        self.camera_running.store(true, Ordering::SeqCst);
        self.status = "Camera running".to_string();
        eprintln!("Camera started, waiting for frames...");
    }

    fn stop_camera(&mut self) {
        if !self.camera_running.load(Ordering::SeqCst) {
            return;
        }

        self.camera_running.store(false, Ordering::SeqCst);
        self.texture_handle = None;
        self.status = "Camera stopped".to_string();
        eprintln!("Camera stopped");
    }
}

impl eframe::App for DeskHopMirrorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("DeskHop Mirror");

            ui.horizontal(|ui| {
                if ui.button("Start Camera").clicked() {
                    self.start_camera();
                }

                if ui.button("Stop Camera").clicked() {
                    self.stop_camera();
                }
            });

            ui.horizontal(|ui| {
                ui.label("Decoder:");
                for decoder in [Decoder::Nokhwa, Decoder::Scalar, Decoder::Simd, Decoder::Gpu] {
                    ui.radio_value(&mut self.decoder, decoder, format!("{}", decoder));
                }
            });

            ui.label(format!("Decoder: {}", self.decoder));

            if self.decoder == Decoder::Gpu {
                if let Some(render_state) = _frame.wgpu_render_state() {
                    let mut gpu_opt = self.gpu_decoder.lock().unwrap();
                    if gpu_opt.is_none() {
                        *gpu_opt = Some(GpuDecoder::new(
                            render_state.device.clone(),
                            render_state.queue.clone(),
                            render_state.target_format,
                        ));
                    }
                } else {
                    ui.label("GPU decoder requires wgpu backend");
                }
            }

            ui.label(format!("Status: {}", self.status));

            let running = self.camera_running.load(Ordering::SeqCst);
            if running {
                if let Some(timestamped) = self.frame_buffer.read() {
                    let frame = &timestamped.frame;
                    let width = timestamped.width;
                    let height = timestamped.height;
                    self.resolution = (width, height);

                    let now = Instant::now();
                    let latency = now.duration_since(timestamped.capture_time).as_secs_f32() * 1000.0;

                    self.ui_fps_counter.tick();
                    ui.label(format!("Resolution: {}x{}", width, height));
                    ui.label(format!("Camera FPS: {}", self.camera_fps.fps()));
                    ui.label(format!("UI FPS: {:.1}", self.ui_fps_counter.fps));
                    ui.label(format!("Frame interval: {:.1}ms", self.inter_frame_interval.interval_ms() as f32));
                    ui.label(format!("Latency: {:.1}ms", latency));

                    let color_image = if let Some(yuyv) = timestamped.raw_yuyv.as_ref() {
                        if self.decoder == Decoder::Gpu {
                            if let Ok(mut guard) = self.gpu_decoder.lock() {
                                if let Some(decoder) = guard.as_mut() {
                                    match decoder.decode(yuyv, width, height) {
                                        Ok(img) => img,
                                        Err(e) => {
                                            eprintln!("GPU decode error: {e}");
                                            let mut rgb = vec![0u8; width as usize * height as usize * 3];
                                            decode_yuyv_to_rgb_scalar(yuyv, &mut rgb, width as usize, height as usize);
                                            egui::ColorImage::from_rgb([width as usize, height as usize], &rgb)
                                        }
                                    }
                                } else {
                                    let mut rgb = vec![0u8; width as usize * height as usize * 3];
                                    decode_yuyv_to_rgb_scalar(yuyv, &mut rgb, width as usize, height as usize);
                                    egui::ColorImage::from_rgb([width as usize, height as usize], &rgb)
                                }
                            } else {
                                let mut rgb = vec![0u8; width as usize * height as usize * 3];
                                decode_yuyv_to_rgb_scalar(yuyv, &mut rgb, width as usize, height as usize);
                                egui::ColorImage::from_rgb([width as usize, height as usize], &rgb)
                            }
                        } else {
                            let mut rgb = vec![0u8; width as usize * height as usize * 3];
                            match self.decoder {
                                Decoder::Scalar => decode_yuyv_to_rgb_scalar(yuyv, &mut rgb, width as usize, height as usize),
                                Decoder::Simd => decode_yuyv_to_rgb_simd(yuyv, &mut rgb, width as usize, height as usize, true),
                                _ => decode_yuyv_to_rgb_scalar(yuyv, &mut rgb, width as usize, height as usize),
                            }
                            egui::ColorImage::from_rgb([width as usize, height as usize], &rgb)
                        }
                    } else {
                        frame.as_ref().clone()
                    };

                    match &mut self.texture_handle {
                        Some(handle) => {
                            handle.set(color_image, TextureOptions::LINEAR);
                        }
                        None => {
                            self.texture_handle = Some(
                                ui.ctx().load_texture(
                                    "camera_frame",
                                    color_image,
                                    TextureOptions::LINEAR,
                                ),
                            );
                            eprintln!("Texture created: {}x{}", width, height);
                        }
                    }

                    if let Some(handle) = &self.texture_handle {
                        ui.image(handle);
                    }
                } else {
                    ui.label("Waiting for camera frames...");
                }
            } else {
                ui.label("Camera preview will appear here");
            }
        });

        if self.camera_running.load(Ordering::SeqCst) {
            ctx.request_repaint();
        }
    }
}

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt::init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size(Vec2::new(800.0, 600.0)),
        ..Default::default()
    };

    eframe::run_native(
        "DeskHop Mirror",
        options,
        Box::new(|cc| Ok(Box::new(DeskHopMirrorApp::new(cc)))),
    )
}
