#![warn(clippy::all)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::time::Instant;

use eframe::egui::{self, TextureOptions, Vec2};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};

mod camera;
mod decoder;
mod utilization;
use camera::{
    CameraCapture, SharedInterFrameInterval, SharedSwapBuffer, TimestampedFrame,
};
use decoder::{
    decode_yuyv_to_color32_scalar, decode_yuyv_to_color32_simd, Decoder, GpuDecoder,
};
use utilization::UtilizationSampler;

struct DeskHopMirrorApp {
    frame_buffer: Arc<SharedSwapBuffer>,
    camera_running: Arc<AtomicBool>,
    camera_thread: Option<std::thread::JoinHandle<()>>,
    ui_fps_counter: FPSCounter,
    camera_fps: Arc<CameraFpsCounter>,
    frame_timing: Arc<SharedFrameTiming>,
    inter_frame_interval: Arc<SharedInterFrameInterval>,
    resolution: (u32, u32),
    texture_handle: Option<egui::TextureHandle>,
    gpu_display_tid: Option<egui::TextureId>,
    gpu_texture_ids: [Option<egui::TextureId>; 2],
    decoder: Decoder,
    prev_decoder: Decoder,
    decoder_shared: Arc<AtomicU8>,
    gpu_decoder: Arc<std::sync::Mutex<Option<GpuDecoder>>>,
    camera_list: Vec<(String, CameraIndex)>,
    selected_camera: usize,
    paused: bool,
    show_hud: bool,
    fullscreen: bool,
    last_latency_ms: f32,
    hud_text: String,
    hud_last_update: Instant,
    last_frame_capture: Option<Instant>,
    utilization: UtilizationSampler,
    cpu_usage: f32,
    gpu_usage: f32,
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
    last_update: std::sync::Mutex<Instant>,
    fps: AtomicU32,
}

impl CameraFpsCounter {
    fn new() -> Self {
        Self {
            frames: AtomicU32::new(0),
            last_update: std::sync::Mutex::new(Instant::now()),
            fps: AtomicU32::new(0),
        }
    }

    fn tick(&self) {
        self.frames.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        let mut last = self.last_update.lock().unwrap();
        let elapsed = now.duration_since(*last).as_secs_f32();
        if elapsed >= 1.0 {
            let count = self.frames.swap(0, Ordering::Relaxed);
            let fps = (count as f32 / elapsed).round() as u32;
            self.fps.store(fps, Ordering::Relaxed);
            *last = now;
        }
    }

    fn fps(&self) -> u32 {
        self.fps.load(Ordering::Relaxed)
    }
}

/// 记录相机线程每帧的解码数据（原运行时日志打印的内容），供 HUD 展示。
#[derive(Clone, Default)]
struct FrameTiming {
    format: &'static str,
    decode_ms: f32,
    frame_count: u64,
}

struct SharedFrameTiming {
    inner: std::sync::Mutex<FrameTiming>,
}

impl SharedFrameTiming {
    fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(FrameTiming::default()),
        }
    }

    fn record(&self, timing: FrameTiming) {
        *self.inner.lock().unwrap() = timing;
    }

    fn snapshot(&self) -> FrameTiming {
        self.inner.lock().unwrap().clone()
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
        let frame_timing = Arc::new(SharedFrameTiming::new());
        let inter_frame_interval = Arc::new(SharedInterFrameInterval::new());
        let camera_list = list_cameras();

        Self {
            frame_buffer,
            camera_running,
            camera_thread: None,
            ui_fps_counter: FPSCounter::new(),
            camera_fps,
            frame_timing,
            inter_frame_interval,
            resolution: (640, 480),
            texture_handle: None,
            gpu_display_tid: None,
            gpu_texture_ids: [None, None],
            decoder: Decoder::Scalar,
            prev_decoder: Decoder::Scalar,
            decoder_shared: Arc::new(AtomicU8::new(Decoder::Scalar.to_u8())),
            gpu_decoder: Arc::new(std::sync::Mutex::new(None)),
            camera_list,
            selected_camera: 0,
            paused: false,
            show_hud: true,
            fullscreen: false,
            last_latency_ms: 0.0,
            hud_text: String::new(),
            hud_last_update: Instant::now(),
            last_frame_capture: None,
            utilization: UtilizationSampler::new(),
            cpu_usage: 0.0,
            gpu_usage: 0.0,
        }
    }

    fn start_camera(&mut self, ctx: &egui::Context) {
        if self.camera_running.load(Ordering::SeqCst) {
            return;
        }

        let buffer = self.frame_buffer.clone();
        let running = self.camera_running.clone();
        let camera_fps = self.camera_fps.clone();
        let frame_timing = self.frame_timing.clone();
        let inter_frame_interval = self.inter_frame_interval.clone();
        let decoder_shared = self.decoder_shared.clone();
        let egui_ctx = ctx.clone();
        let gpu_decoder = self.gpu_decoder.clone();
        let index = self
            .camera_list
            .get(self.selected_camera)
            .map(|(_, idx)| idx.clone())
            .unwrap_or_default();

        let handle = std::thread::spawn(move || {
            let decoder = Decoder::from_u8(decoder_shared.load(Ordering::Relaxed));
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
                let t0 = Instant::now();
                match cam.next_frame() {
                    Ok(frame) => {
                        camera_fps.tick();
                        inter_frame_interval.tick();
                        frame_count += 1;

                        let width = frame.width();
                        let height = frame.height();

                        let decoder = Decoder::from_u8(decoder_shared.load(Ordering::Relaxed));
                        let (pixels, gpu_texture_index, gpu_textures_resized) = if decoder == Decoder::Gpu {
                            let mut gpu_guard = gpu_decoder.lock().unwrap();
                            if let Some(ref mut gpu_dec) = *gpu_guard {
                                if !frame.raw_yuyv().is_empty() {
                                    match gpu_dec.decode(frame.raw_yuyv(), width, height) {
                                        Ok(result) => {
                                            (result.pixels.unwrap_or_default(), result.texture_index, result.resized)
                                        }
                                        Err(_) => {
                                            let mut px = vec![egui::Color32::BLACK; (width * height) as usize];
                                            decode_yuyv_to_color32_scalar(frame.raw_yuyv(), &mut px, width as usize, height as usize);
                                            (px, None, false)
                                        }
                                    }
                                } else {
                                    (vec![egui::Color32::BLACK; (width * height) as usize], None, false)
                                }
                            } else {
                                (vec![egui::Color32::BLACK; (width * height) as usize], None, false)
                            }
                        } else {
                            let mut none = None;
                            let gpu_opt: &mut Option<GpuDecoder> = &mut none;
                            (cam.decode(&frame, decoder, gpu_opt), None, false)
                        };

                        frame_timing.record(FrameTiming {
                            format: if !frame.raw_yuyv().is_empty() { "YUYV" } else { "RGB" },
                            decode_ms: t0.elapsed().as_secs_f32() * 1000.0,
                            frame_count: frame_count as u64,
                        });

                        let timestamped = TimestampedFrame {
                            pixels,
                            width,
                            height,
                            capture_time: Instant::now(),
                            gpu_texture_index,
                            gpu_textures_resized,
                        };

                        buffer.write(timestamped);
                        // 事件驱动：写新帧后唤醒 UI 线程重绘，避免 UI 空转。
                        egui_ctx.request_repaint();
                    }
                    Err(e) => {
                        eprintln!("Camera frame error: {e}");
                        break;
                    }
                }
            }

            running.store(false, Ordering::SeqCst);
        });

        self.camera_thread = Some(handle);
        self.camera_running.store(true, Ordering::SeqCst);
    }

    /// 停止相机线程（信号 + 等待退出）。暂停与切换共用。
    fn stop_camera_thread(&mut self) {
        if self.camera_running.load(Ordering::SeqCst) {
            self.camera_running.store(false, Ordering::SeqCst);
        }
        if let Some(handle) = self.camera_thread.take() {
            let _ = handle.join();
        }
    }

    /// 摄像头已由工具栏 ComboBox 更新：若正在运行则停止并重启流。
    fn restart_for_camera(&mut self, ctx: &egui::Context) {
        let was_running = self.camera_running.load(Ordering::SeqCst);
        self.stop_camera_thread();
        self.paused = false;
        if was_running {
            self.start_camera(ctx);
        }
    }

    /// 顶部工具栏：开始/暂停、摄像头选择、解码器切换、HUD 开关与全屏。
    fn draw_toolbar(&mut self, ctx: &egui::Context) {
        let old_camera = self.selected_camera;
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
        let running = self.camera_running.load(Ordering::SeqCst);

        // 解码器切换后强制用新解码器重解当前帧（立即生效，无需等新帧）。
        if self.decoder != self.prev_decoder {
            self.prev_decoder = self.decoder;
            self.decoder_shared.store(self.decoder.to_u8(), Ordering::Relaxed);
            self.last_frame_capture = None;
            self.gpu_display_tid = None;
        }
                let label = if self.paused {
                    "Resume"
                } else if running {
                    "Pause"
                } else {
                    "Start"
                };
                if ui.button(label).clicked() {
                    if self.paused {
                        // 恢复：重新启动采集线程
                        self.paused = false;
                        self.start_camera(ctx);
                    } else if running {
                        // 暂停：停止相机线程（真正停止捕获），保留最后一帧
                        self.paused = true;
                        self.stop_camera_thread();
                    } else {
                        self.start_camera(ctx);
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
            self.restart_for_camera(ctx);
        }
    }

    /// 主画布：相机画面充满可用区域（保持宽高比、居中），并叠加 HUD。
    fn draw_canvas(&mut self, ctx: &egui::Context) {
        let show_hud = self.show_hud;
        let texture_id = self.gpu_display_tid
            .or_else(|| self.texture_handle.as_ref().map(|h| h.id()));
        let img_size = if self.gpu_display_tid.is_some() {
            Some(egui::vec2(self.resolution.0 as f32, self.resolution.1 as f32))
        } else {
            self.texture_handle.as_ref().map(|h| h.size_vec2())
        };

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(egui::Color32::BLACK))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                if let (Some(tid), Some(isz)) = (texture_id, img_size) {
                    let fitted = fit_keep_aspect(avail, isz);
                    let rect = egui::Rect::from_center_size(ui.max_rect().center(), fitted);
                    ui.painter().image(
                        tid,
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );

                    if show_hud {
                        self.draw_hud(ui, rect);
                    }
                } else {
                    ui.centered_and_justified(|ui| {
                        let text = if self.paused {
                            "Paused"
                        } else if self.camera_running.load(Ordering::SeqCst) {
                            "Waiting for camera frames..."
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

    /// 在画面左上角叠加半透明状态面板。文本每 ~250ms 重建一次，数值不会
    /// 变化过快；展示的是原运行时日志打印的数据（格式/解码耗时/帧数等）。
    fn draw_hud(&mut self, ui: &egui::Ui, image_rect: egui::Rect) {
        let now = Instant::now();
        if now.duration_since(self.hud_last_update).as_millis() >= 250 || self.hud_text.is_empty()
        {
            let running = self.camera_running.load(Ordering::SeqCst);
            let (w, h) = self.resolution;
            let state = if self.paused {
                "Paused"
            } else if !running {
                "Stopped"
            } else {
                "Running"
            };
            let timing = self.frame_timing.snapshot();
            let (cpu, gpu) = self.utilization.tick();
            self.cpu_usage = cpu;
            self.gpu_usage = gpu;
            self.hud_text = format!(
                "Resolution: {}x{}\nFormat: {}\nCamera FPS: {}\nUI FPS: {:.1}\nDecode: {:.1} ms\nFrame interval: {:.1} ms\nLatency: {:.1} ms\nFrames: {}\nDecoder: {}\nCPU: {:.0}%  GPU: {:.0}%\nState: {}",
                w,
                h,
                timing.format,
                self.camera_fps.fps(),
                self.ui_fps_counter.fps,
                timing.decode_ms,
                self.inter_frame_interval.interval_ms() as f32,
                self.last_latency_ms,
                timing.frame_count,
                self.decoder,
                self.cpu_usage,
                self.gpu_usage,
                state,
            );
            self.hud_last_update = now;
        }

        let text = self.hud_text.clone();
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
        // GPU 解码器需要 wgpu render state，且必须在 UI 线程创建。这里先初始化，
        // 再处理相机启动，确保采集线程在需要时能拿到已就绪的 GpuDecoder。
        if self.decoder == Decoder::Gpu {
            if let Some(render_state) = frame.wgpu_render_state() {
                let mut gpu_opt = self.gpu_decoder.lock().unwrap();
                if gpu_opt.is_none() {
                    let gpu_dec = GpuDecoder::new(
                        render_state.device.clone(),
                        render_state.queue.clone(),
                        false,
                    );
                    let device = render_state.device.clone();
                    let mut renderer = render_state.renderer.write();
                    for i in 0..2 {
                        let tex = gpu_dec.output_texture(i);
                        let srgb_view = tex.create_view(&wgpu::TextureViewDescriptor {
                            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                            ..Default::default()
                        });
                        self.gpu_texture_ids[i] = Some(renderer.register_native_texture(
                            &device,
                            &srgb_view,
                            wgpu::FilterMode::Linear,
                        ));
                    }
                    *gpu_opt = Some(gpu_dec);
                }
            }
        }

        self.draw_toolbar(ctx);

        let running = self.camera_running.load(Ordering::SeqCst);

        // 仅在运行且未暂停时消费新帧并刷新画面（暂停即冻结最后一帧）。
        // 用 capture_time 去重：UI 重绘频率可能高于相机帧率，相同帧不重复处理。
        if running && !self.paused {
            if let Some(mut timestamped) = self.frame_buffer.read() {
                if self.last_frame_capture != Some(timestamped.capture_time) {
                    self.last_frame_capture = Some(timestamped.capture_time);

                    let width = timestamped.width;
                    let height = timestamped.height;
                    self.resolution = (width, height);
                    self.ui_fps_counter.tick();
                    self.last_latency_ms =
                        Instant::now().duration_since(timestamped.capture_time).as_secs_f32() * 1000.0;

                    if let Some(idx) = timestamped.gpu_texture_index {
                        if timestamped.gpu_textures_resized {
                            if let Some(render_state) = frame.wgpu_render_state() {
                                let gpu_guard = self.gpu_decoder.lock().unwrap();
                                if let Some(ref gpu_dec) = *gpu_guard {
                                    let device = render_state.device.clone();
                                    let mut renderer = render_state.renderer.write();
                                    for i in 0..2 {
                                        let tex = gpu_dec.output_texture(i);
                                        let srgb_view = tex.create_view(&wgpu::TextureViewDescriptor {
                                            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                                            ..Default::default()
                                        });
                                        self.gpu_texture_ids[i] = Some(renderer.register_native_texture(
                                            &device,
                                            &srgb_view,
                                            wgpu::FilterMode::Linear,
                                        ));
                                    }
                                }
                            }
                        }
                        self.gpu_display_tid = self.gpu_texture_ids[idx];
                        self.texture_handle = None;
                    } else if !timestamped.pixels.is_empty() {
                        self.gpu_display_tid = None;
                        let color_image = egui::ColorImage {
                            size: [width as usize, height as usize],
                            pixels: std::mem::take(&mut timestamped.pixels),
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
            }
        }

        self.draw_canvas(ctx);
    }
}

/// 进程累计 CPU 时间（秒），用于基准模式计算 CPU 占用率。
/// Windows 通过 GetProcessTimes 取内核+用户时间；其它平台返回 0。
#[cfg(target_os = "windows")]
fn process_cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    unsafe {
        let mut create = FileTime { low: 0, high: 0 };
        let mut exit = FileTime { low: 0, high: 0 };
        let mut kernel = FileTime { low: 0, high: 0 };
        let mut user = FileTime { low: 0, high: 0 };
        let h = GetCurrentProcess();
        if GetProcessTimes(h, &mut create, &mut exit, &mut kernel, &mut user) != 0 {
            let k = ((kernel.high as u64) << 32) | kernel.low as u64;
            let u = ((user.high as u64) << 32) | user.low as u64;
            (k + u) as f64 / 10_000_000.0
        } else {
            0.0
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn process_cpu_seconds() -> f64 {
    0.0
}

/// 用指定解码器对单帧 YUYV 解码（与 GUI 相同的代码路径）。
fn bench_decode(
    decoder: Decoder,
    gpu: &mut Option<GpuDecoder>,
    yuyv: &[u8],
    width: u32,
    height: u32,
) {
    match decoder {
        Decoder::Gpu => {
            if let Some(g) = gpu.as_mut() {
                let _ = g.decode(yuyv, width, height);
            }
        }
        Decoder::Simd => {
            let mut pixels = vec![egui::Color32::BLACK; (width * height) as usize];
            decode_yuyv_to_color32_simd(
                yuyv,
                &mut pixels,
                width as usize,
                height as usize,
            );
        }
        Decoder::Nokhwa | Decoder::Scalar => {
            let mut pixels = vec![egui::Color32::BLACK; (width * height) as usize];
            decode_yuyv_to_color32_scalar(yuyv, &mut pixels, width as usize, height as usize);
        }
    }
}

/// 单解码器基准：采集 + 解码运行 `seconds` 秒，返回统计摘要。
/// `res` 为 Some((w,h)) 时用 Exact 请求该分辨率（默认 AbsoluteHighestResolution）。
fn bench_single(seconds: f64, decoder: Decoder, res: Option<(u32, u32)>) -> String {
    let mut gpu: Option<GpuDecoder> = None;
    if decoder == Decoder::Gpu {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("wgpu adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("wgpu device");
        gpu = Some(GpuDecoder::new(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
            true,
        ));
    }

    let requested = match res {
        Some((w, h)) => RequestedFormat::with_formats(
            nokhwa::utils::RequestedFormatType::Closest(nokhwa::utils::CameraFormat::new(
                nokhwa::utils::Resolution::new(w, h),
                nokhwa::utils::FrameFormat::YUYV,
                30,
            )),
            &[nokhwa::utils::FrameFormat::YUYV],
        ),
        None => RequestedFormat::new::<RgbFormat>(
            nokhwa::utils::RequestedFormatType::AbsoluteHighestResolution,
        ),
    };

    let mut cam = match CameraCapture::new(CameraIndex::default(), requested, decoder) {
        Ok(c) => c,
        Err(e) => return format!("decoder={:12} camera init failed: {e}", decoder),
    };

    let cpu0 = process_cpu_seconds();
    let start = Instant::now();
    let mut frames: u64 = 0;
    let mut frame_ms_sum: f64 = 0.0;

    while start.elapsed().as_secs_f64() < seconds {
        let t_frame = Instant::now();
        match cam.next_frame() {
            Ok(frame) => {
                let (w, h) = (frame.width(), frame.height());
                // YUYV 帧额外做所选解码器的 YUYV→RGB；非 YUYV（如 MJPEG）已在
                // next_frame 内完成 RGB 直通解码，这里不重复。
                if let Some(yuyv) = Some(frame.raw_yuyv()).filter(|r| !r.is_empty()) {
                    bench_decode(decoder, &mut gpu, yuyv, w, h);
                }
                frames += 1;
                frame_ms_sum += t_frame.elapsed().as_secs_f64() * 1000.0;
            }
            Err(e) => {
                eprintln!("frame error: {e}");
                break;
            }
        }
    }

    let wall = start.elapsed().as_secs_f64().max(0.001);
    let cpu = (process_cpu_seconds() - cpu0).max(0.0);
    let cpu_pct = cpu / wall * 100.0;
    let avg = if frames > 0 { frame_ms_sum / frames as f64 } else { 0.0 };
    format!(
        "{:<12} {:>10.2} {:>9.1} {:>8} {:>8.1} {:>14.3}",
        decoder,
        wall,
        cpu_pct,
        frames,
        frames as f64 / wall,
        avg,
    )
}

/// CLI 基准入口：`--bench [seconds] [nokhwa|scalar|simd|gpu|all] [width] [height]`。
fn run_benchmark(seconds: f64, decoder: Option<Decoder>, res: Option<(u32, u32)>) {
    let decoders: Vec<Decoder> = match decoder {
        Some(d) => vec![d],
        None => vec![Decoder::Nokhwa, Decoder::Scalar, Decoder::Simd, Decoder::Gpu],
    };
    println!(
        "=== DeskHop Mirror benchmark: {:.1}s capture+decode per decoder ===",
        seconds
    );
    println!(
        "{:<12} {:>10} {:>9} {:>8} {:>8} {:>14}",
        "decoder", "wall(s)", "cpu(%)", "frames", "fps", "avg_frame(ms)"
    );
    println!("{}", "-".repeat(66));
    for d in decoders {
        println!("{}", bench_single(seconds, d, res));
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let seconds: f64 = args
            .get(pos + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(5.0);
        let name = args.get(pos + 2).map(|s| s.as_str()).unwrap_or("all");
        let decoder = match name {
            "nokhwa" => Some(Decoder::Nokhwa),
            "scalar" => Some(Decoder::Scalar),
            "simd" => Some(Decoder::Simd),
            "gpu" => Some(Decoder::Gpu),
            "all" => None,
            _ => {
                eprintln!("unknown decoder '{name}' (use nokhwa/scalar/simd/gpu/all)");
                return Ok(());
            }
        };
        let res = match (args.get(pos + 3), args.get(pos + 4)) {
            (Some(w), Some(h)) => match (w.parse::<u32>(), h.parse::<u32>()) {
                (Ok(w), Ok(h)) => Some((w, h)),
                _ => None,
            },
            _ => None,
        };
        run_benchmark(seconds, decoder, res);
        return Ok(());
    }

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
