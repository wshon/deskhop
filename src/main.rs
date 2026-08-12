#![warn(clippy::all)]

use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use eframe::egui::{self, Color32, TextureHandle, TextureOptions, Vec2};
use egui::mutex::Mutex;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;
use pollster::block_on;

mod camera;
use camera::CameraCapture;

struct DeskHopMirrorApp {
    camera: Arc<Mutex<Option<CameraCapture>>>,
    latest_frame: Arc<Mutex<Option<egui::ColorImage>>>,
    camera_running: bool,
    status: String,
    fps_counter: FPSCounter,
    resolution: (u32, u32),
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
        let camera = Arc::new(Mutex::new(None));
        let latest_frame = Arc::new(Mutex::new(None));

        Self {
            camera,
            latest_frame,
            camera_running: false,
            status: "Ready".to_string(),
            fps_counter: FPSCounter::new(),
            resolution: (640, 480),
        }
    }

    fn start_camera(&mut self) {
        if self.camera_running {
            return;
        }

        self.status = "Starting camera...".to_string();

        match CameraCapture::new(
            CameraIndex::Default,
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestResolution),
        ) {
            Ok(mut cam) => {
                let (width, height) = cam.resolution();
                self.resolution = (width, height);

                let frame_tx = self.latest_frame.clone();
                let status_tx = self.camera.clone();
                let status_str = self.status.clone();

                std::thread::spawn(move || {
                    loop {
                        match cam.next_frame() {
                            Ok(frame) => {
                                let color_image = egui::ColorImage::from_rgb(
                                    [frame.width(), frame.height()],
                                    frame.to_vec(),
                                );
                                *frame_tx.lock() = Some(color_image);
                            }
                            Err(_) => break,
                        }
                    }

                    let mut cam_guard = status_tx.lock();
                    cam_guard.take();
                });

                self.camera.lock().replace(cam);
                self.camera_running = true;
                self.status = format!("Camera running ({}x{})", width, height);
            }
            Err(e) => {
                self.status = format!("Camera error: {e}");
            }
        }
    }

    fn stop_camera(&mut self) {
        if !self.camera_running {
            return;
        }

        self.camera_running = false;
        self.camera.lock().take();
        self.latest_frame.lock().take();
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
            ui.label(format!("Resolution: {}x{}", self.resolution.0, self.resolution.1));

            if self.camera_running {
                self.fps_counter.tick();
                ui.label(format!("FPS: {:.1}", self.fps_counter.fps));
            }

            ui.separator();

            let frame = self.latest_frame.lock();
            if let Some(color_image) = frame.as_ref() {
                let texture = ui.ctx().load_texture(
                    "camera_frame",
                    color_image.clone(),
                    TextureOptions::LINEAR,
                );

                let available_size = ui.available_size();
                let aspect_ratio = color_image.width() as f32 / color_image.height() as f32;

                let display_size = if available_size.x / available_size.y > aspect_ratio {
                    Vec2::new(available_size.y * aspect_ratio, available_size.y)
                } else {
                    Vec2::new(available_size.x, available_size.x / aspect_ratio)
                };

                ui.image(TextureHandle::from(texture), display_size);
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("Camera preview will appear here");
                });
            }
        });
    }
}

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt::init();

    let options = eframe::NativeOptions {
        initial_window_size: Some(Vec2::new(800.0, 600.0)),
        ..Default::default()
    };

    eframe::run_native(
        "DeskHop Mirror",
        options,
        Box::new(|cc| Box::new(DeskHopMirrorApp::new(cc))),
    )
}
