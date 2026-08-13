#![warn(clippy::all)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use eframe::egui::{self, TextureOptions, Vec2};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};

mod camera;
use camera::{
    decode_yuyv_to_image, CameraCapture, Decoder, GpuDecoder, SharedInterFrameInterval,
    SharedSwapBuffer, TimestampedFrame,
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
    camera_list: Vec<(String, CameraIndex)>,
    selected_camera: usize,
    paused: bool,
    show_hud: bool,
    fullscreen: bool,
    maximized: bool,
    last_latency_ms: f32,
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

/// 枚举可用摄像头。失败时回退到默认索引 0。
fn list_cameras() -> Vec<(String, CameraIndex)> {
    let mut list: Vec<(String, CameraIndex)> = Vec::new();
    if let Some(backend) = nokhwa::native_api_backend() {
        if let Ok(cams) = nokhwa::query(backend) {
            for c in cams {
                let name = c.human_name();
                let idx = c.index().clone();
                let label = if name.is_empty() {
                    format!("Camera {:?}", idx)
                } else {
                    name
                };
                list.push((label, idx));
            }
        }
    }
    if list.is_empty() {
        list.push(("Default Camera".to_string(), CameraIndex::default()));
    }
    list
}

/// 在保持宽高比的前提下把图片缩放到可用区域内。
fn fit_keep_aspect(avail: Vec2, image: Vec2) -> Vec2 {
    if image.x <= 0.0 || image.y <= 0.0 || avail.x <= 0.0 || avail.y <= 0.0 {
        return avail;
    }
    let scale = (avail.x / image.x).min(avail.y / image.y);
    (image * scale).min(avail)
}

impl DeskHopMirrorApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let frame_buffer = Arc::new(SharedSwapBuffer::new());
        let camera_running = Arc::new(AtomicBool::new(false));
        let camera_fps = Arc::new(CameraFpsCounter::new());
        let inter_frame_interval = Arc::new(SharedInterFrameInterval::new());
        let camera_list = list_cameras();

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
            camera_list,
            selected_camera: 0,
            paused: false,
            show_hud: true,
            fullscreen: false,
            maximized: false,
            last_latency_ms: 0.0,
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
        let index = self
            .camera_list
            .get(self.selected_camera)
            .map(|(_, idx)| idx.clone())
            .unwrap_or_default();

        std::thread::spawn(move || {
            let mut cam = match CameraCapture::new(
                index,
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

                        if frame_count.is_multiple_of(30) {
                            eprintln!("Camera captured frame #{}: {}x{}", frame_count, frame.width(), frame.height());
                        }

                        let width = frame.width();
                        let height = frame.height();
                        let timestamped = TimestampedFrame {
                            frame: Arc::new(frame),
                            width,
                            height,
                            capture_time: Instant::now(),
                            avx2_available: cam.avx2_available(),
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
        self.paused = false;
        self.texture_handle = None;
        self.status = "Camera stopped".to_string();
        eprintln!("Camera stopped");
    }

    /// 摄像头已由工具栏 ComboBox 更新：若正在运行则停止并重启流。
    fn restart_for_camera(&mut self) {
        let was_running = self.camera_running.load(Ordering::SeqCst);
        if was_running {
            self.stop_camera();
            self.start_camera();
        }
        if let Some((name, _)) = self.camera_list.get(self.selected_camera) {
            self.status = format!("Camera: {}", name);
        }
    }

    /// 顶部工具栏：开始/暂停、摄像头选择、解码器切换、HUD 开关、最大化与全屏。
    fn draw_toolbar(&mut self, ctx: &egui::Context) {
        let old_camera = self.selected_camera;
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                let running = self.camera_running.load(Ordering::SeqCst);
                let label = if !running {
                    "Start"
                } else if self.paused {
                    "Resume"
                } else {
                    "Pause"
                };
                if ui.button(label).clicked() {
                    if !running {
                        self.start_camera();
                    } else {
                        self.paused = !self.paused;
                        self.status = if self.paused {
                            "Paused".to_string()
                        } else {
                            "Camera running".to_string()
                        };
                    }
                }

                ui.separator();

                ui.label("Camera:");
                let cam_text = self
                    .camera_list
                    .get(self.selected_camera)
                    .map(|(name, _)| name.clone())
                    .unwrap_or_default();
                egui::ComboBox::from_id_salt("camera_select")
                    .selected_text(cam_text)
                    .show_ui(ui, |ui| {
                        for (i, (name, _)) in self.camera_list.iter().enumerate() {
                            ui.selectable_value(&mut self.selected_camera, i, name.clone());
                        }
                    });

                ui.separator();

                ui.label("Decoder:");
                egui::ComboBox::from_id_salt("decoder_select")
                    .selected_text(self.decoder.to_string())
                    .show_ui(ui, |ui| {
                        for d in [Decoder::Nokhwa, Decoder::Scalar, Decoder::Simd, Decoder::Gpu] {
                            ui.selectable_value(&mut self.decoder, d, d.to_string());
                        }
                    });

                ui.separator();

                ui.toggle_value(&mut self.show_hud, "HUD");

                ui.separator();

                if ui
                    .button(if self.maximized { "Restore" } else { "Maximize" })
                    .clicked()
                {
                    self.maximized = !self.maximized;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(self.maximized));
                }

                if ui
                    .button(if self.fullscreen {
                        "Exit Fullscreen"
                    } else {
                        "Fullscreen"
                    })
                    .clicked()
                {
                    self.fullscreen = !self.fullscreen;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                }
            });
            ui.add_space(2.0);
        });

        // ComboBox 直接修改了 selected_camera，在面板闭包结束后统一处理切换。
        if self.selected_camera != old_camera {
            self.restart_for_camera();
        }
    }

    /// 主画布：相机画面充满可用区域（保持宽高比、居中），并叠加 HUD。
    fn draw_canvas(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(egui::Color32::BLACK))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                if let Some(handle) = &self.texture_handle {
                    let img_size = handle.size_vec2();
                    let fitted = fit_keep_aspect(avail, img_size);
                    let rect = egui::Rect::from_center_size(ui.max_rect().center(), fitted);
                    ui.painter().image(
                        handle.id(),
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );

                    if self.show_hud {
                        self.draw_hud(ui, rect);
                    }
                } else {
                    ui.centered_and_justified(|ui| {
                        let text = if self.camera_running.load(Ordering::SeqCst) {
                            if self.paused {
                                "Paused"
                            } else {
                                "Waiting for camera frames..."
                            }
                        } else {
                            "Camera preview will appear here"
                        };
                        ui.label(
                            egui::RichText::new(text)
                                .color(egui::Color32::GRAY)
                                .size(18.0),
                        );
                    });
                }
            });
    }

    /// 在画面左上角叠加半透明状态面板。
    fn draw_hud(&self, ui: &egui::Ui, image_rect: egui::Rect) {
        let running = self.camera_running.load(Ordering::SeqCst);
        let (w, h) = self.resolution;
        let state = if !running {
            "Stopped"
        } else if self.paused {
            "Paused"
        } else {
            "Running"
        };
        let text = format!(
            "Resolution: {}x{}\nCamera FPS: {}\nUI FPS: {:.1}\nFrame interval: {:.1} ms\nLatency: {:.1} ms\nDecoder: {}\nState: {}",
            w,
            h,
            self.camera_fps.fps(),
            self.ui_fps_counter.fps,
            self.inter_frame_interval.interval_ms() as f32,
            self.last_latency_ms,
            self.decoder,
            state,
        );
        let padding = egui::vec2(10.0, 10.0);
        let galley = ui
            .painter()
            .layout_no_wrap(text, egui::FontId::monospace(13.0), egui::Color32::WHITE);
        let size = galley.size();
        let box_rect =
            egui::Rect::from_min_size(image_rect.min + padding, size + padding * 2.0);
        ui.painter()
            .rect_filled(box_rect, 4.0, egui::Color32::from_black_alpha(110));
        ui.painter()
            .galley(box_rect.min + padding, galley, egui::Color32::WHITE);
    }
}

impl eframe::App for DeskHopMirrorApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.draw_toolbar(ctx);

        let running = self.camera_running.load(Ordering::SeqCst);

        // GPU 解码器需要 wgpu render state，切到 Gpu 时初始化一次。
        if self.decoder == Decoder::Gpu {
            if let Some(render_state) = frame.wgpu_render_state() {
                let mut gpu_opt = self.gpu_decoder.lock().unwrap();
                if gpu_opt.is_none() {
                    *gpu_opt = Some(GpuDecoder::new(
                        render_state.device.clone(),
                        render_state.queue.clone(),
                        render_state.target_format,
                    ));
                }
            }
        }

        // 仅在运行且未暂停时消费新帧并刷新画面（暂停即冻结最后一帧）。
        if running && !self.paused {
            if let Some(timestamped) = self.frame_buffer.read() {
                let width = timestamped.width;
                let height = timestamped.height;
                self.resolution = (width, height);
                self.ui_fps_counter.tick();
                self.last_latency_ms =
                    Instant::now().duration_since(timestamped.capture_time).as_secs_f32() * 1000.0;

                let color_image = if let Some(yuyv) = timestamped.frame.raw_yuyv() {
                    let mut gpu_opt = self.gpu_decoder.lock().unwrap();
                    decode_yuyv_to_image(
                        yuyv,
                        width,
                        height,
                        self.decoder,
                        &mut gpu_opt,
                        frame.wgpu_render_state(),
                        timestamped.avx2_available,
                    )
                } else {
                    let rgb = timestamped.frame.to_vec();
                    egui::ColorImage::from_rgb([width as usize, height as usize], &rgb)
                };

                match &mut self.texture_handle {
                    Some(handle) => {
                        handle.set(color_image, TextureOptions::LINEAR);
                    }
                    None => {
                        self.texture_handle = Some(
                            ctx.load_texture("camera_frame", color_image, TextureOptions::LINEAR),
                        );
                        eprintln!("Texture created: {}x{}", width, height);
                    }
                }
            }
        }

        self.draw_canvas(ctx);

        if running && !self.paused {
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
