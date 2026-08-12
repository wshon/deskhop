#![warn(clippy::all)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use eframe::egui::{self, TextureOptions, Vec2};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};

mod camera;
use camera::{CameraCapture, SharedSwapBuffer};

struct DeskHopMirrorApp {
    frame_buffer: Arc<SharedSwapBuffer>,
    camera_running: Arc<AtomicBool>,
    status: String,
    fps_counter: FPSCounter,
    resolution: (u32, u32),
    texture_handle: Option<egui::TextureHandle>,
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

impl DeskHopMirrorApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let frame_buffer = Arc::new(SharedSwapBuffer::new());
        let camera_running = Arc::new(AtomicBool::new(false));

        Self {
            frame_buffer,
            camera_running,
            status: "Ready".to_string(),
            fps_counter: FPSCounter::new(),
            resolution: (640, 480),
            texture_handle: None,
        }
    }

    fn start_camera(&mut self) {
        if self.camera_running.load(Ordering::SeqCst) {
            return;
        }

        self.status = "Starting camera...".to_string();

        let buffer = self.frame_buffer.clone();
        let running = self.camera_running.clone();

        std::thread::spawn(move || {
            let mut cam = match CameraCapture::new(
                CameraIndex::default(),
                RequestedFormat::new::<RgbFormat>(
                    nokhwa::utils::RequestedFormatType::AbsoluteHighestResolution,
                ),
            ) {
                Ok(cam) => cam,
                Err(_) => return,
            };

            let (_width, _height) = cam.resolution();
            running.store(true, Ordering::SeqCst);

            while running.load(Ordering::SeqCst) {
                match cam.next_frame() {
                    Ok(frame) => {
                        let color_image = Arc::new(egui::ColorImage::from_rgb(
                            [frame.width() as usize, frame.height() as usize],
                            &frame.to_vec(),
                        ));
                        buffer.write(color_image);
                    }
                    Err(_) => break,
                }
            }

            running.store(false, Ordering::SeqCst);
        });

        self.camera_running.store(true, Ordering::SeqCst);
        self.status = "Camera running".to_string();
    }

    fn stop_camera(&mut self) {
        if !self.camera_running.load(Ordering::SeqCst) {
            return;
        }

        self.camera_running.store(false, Ordering::SeqCst);
        self.texture_handle = None;
        self.status = "Camera stopped".to_string();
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

            ui.label(format!("Status: {}", self.status));

            let running = self.camera_running.load(Ordering::SeqCst);
            if running {
                if let Some(frame) = self.frame_buffer.read() {
                    let (width, height) = (frame.width() as u32, frame.height() as u32);
                    self.resolution = (width, height);

                    self.fps_counter.tick();
                    ui.label(format!("Resolution: {}x{}", width, height));
                    ui.label(format!("FPS: {:.1}", self.fps_counter.fps));

                    match &mut self.texture_handle {
                        Some(handle) => {
                            handle.set(frame.as_ref().clone(), TextureOptions::LINEAR);
                        }
                        None => {
                            self.texture_handle = Some(
                                ui.ctx().load_texture(
                                    "camera_frame",
                                    frame.as_ref().clone(),
                                    TextureOptions::LINEAR,
                                ),
                            );
                        }
                    }

                    if let Some(handle) = &self.texture_handle {
                        ui.image(handle);
                    }
                }
            } else {
                ui.label("Camera preview will appear here");
            }
        });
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
