#![warn(clippy::all)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::time::Instant;

use eframe::egui::{self, TextureOptions, Vec2};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};

mod hid;
mod utilization;
use deskhop_mirror_camera::{
    CameraCapture, CameraInfo, SharedInterFrameInterval, SharedSwapBuffer, Stats, TimestampedFrame,
};
use deskhop_mirror_decoder::{DecodeResult, Decoder, FrameDecoder, PixelFormat};
use hid::{HidDeviceEntry, HidManager};
use utilization::{process_cpu_seconds, UtilizationSampler};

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
    frame_decoder: Arc<std::sync::Mutex<FrameDecoder>>,
    camera_list: Vec<(String, CameraIndex)>,
    selected_camera: usize,
    /// 采集线程写入的摄像头协商结果（实际格式 + 支持列表），供格式菜单与 HUD。
    camera_info: Arc<std::sync::Mutex<Option<CameraInfo>>>,
    /// 用户手动指定的摄像头格式（None = 自动选最快）。
    selected_format: Option<PixelFormat>,
    paused: bool,
    show_hud: bool,
    show_toolbar: bool,
    fullscreen: bool,
    last_latency_ms: f32,
    e2e_stats: Stats,
    hud_text: String,
    hud_last_update: Instant,
    last_frame_capture: Option<Instant>,
    utilization: UtilizationSampler,
    cpu_usage: f32,
    gpu_usage: f32,
    auto_start: bool,
    /// DeskHop Vendor HID 下发（mirror mouse）：设备管理器与 UI 状态。
    hid: HidManager,
    hid_entries: Vec<HidDeviceEntry>,
    hid_selected: usize,
    /// 目标板：0 = OUTPUT_A，1 = OUTPUT_B（默认控制另一侧）。
    hid_target: u8,
    mirror_mouse_enabled: bool,
    last_mirror_sent: Option<(i16, i16, u8)>,
    hid_status: String,
    /// 最近一帧画面在窗口中的矩形，用于把鼠标位置换算为绝对坐标。
    canvas_rect: Option<egui::Rect>,
    /// 悬浮工具栏当前是否可见（顶边触发）
    float_bar_visible: bool,
    /// 上一帧工具栏矩形，用于 hover 判定与离开检测
    float_bar_rect: Option<egui::Rect>,
    /// 本帧指针是否位于本地 UI 区（触发条∪工具栏∪其弹层）
    local_ui_hit: bool,
    /// 上一帧的 local_ui_hit（吸收关闭弹层的最后一次点击）
    local_ui_hit_prev: bool,
    /// 本帧（上一帧保留值用于判定的）☰ 菜单或右键菜单是否打开：打开时
    /// 悬浮工具栏不隐藏、不把输入透传远端。egui 菜单走 LayerState::open_popups，
    /// 不走 Memory::popup，故用闭包内置位自行跟踪。
    menu_open: bool,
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

/// 记录相机线程每帧的分段耗时（采集/解码/整帧），供 HUD 展示。
#[derive(Clone, Default)]
struct FrameTiming {
    format: &'static str,
    read: Stats,
    decode: Stats,
    total: Stats,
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

    fn record(&self, format: &'static str, read_ms: f32, decode_ms: f32, total_ms: f32) {
        let mut t = self.inner.lock().unwrap();
        t.format = format;
        t.read.push(read_ms);
        t.decode.push(decode_ms);
        t.total.push(total_ms);
        t.frame_count += 1;
    }

    fn reset(&self) {
        *self.inner.lock().unwrap() = FrameTiming::default();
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

/// 无可靠采集时间戳时估计"拍到→显示"延迟：取帧阻塞结束后即最新帧送达
/// 时刻，用它替代采集时刻（误差为驱动送达延迟，通常几毫秒到几十毫秒）。
fn latency_estimate(frame: &TimestampedFrame) -> f32 {
    Instant::now()
        .saturating_duration_since(frame.capture_time + frame.read_elapsed)
        .as_secs_f32()
        * 1000.0
}

/// 命令 ID：工具栏和右键菜单通过统一的命令路由执行动作。
#[derive(Clone, Copy, PartialEq)]
enum CmdId {
    TogglePlay,
    NextCamera,
    PrevCamera,
    Decoder(Decoder),
    ToggleHud,
    ToggleToolbar,
    ToggleFullscreen,
}

impl DeskHopMirrorApp {
    fn new(
        _cc: &eframe::CreationContext<'_>,
        decoder: Decoder,
        auto_start: bool,
        selected_format: Option<PixelFormat>,
    ) -> Self {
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
            decoder,
            prev_decoder: decoder,
            decoder_shared: Arc::new(AtomicU8::new(decoder.to_u8())),
            frame_decoder: Arc::new(std::sync::Mutex::new(FrameDecoder::new(decoder))),
            camera_list,
            selected_camera: 0,
            camera_info: Arc::new(std::sync::Mutex::new(None)),
            selected_format,
            paused: false,
            show_hud: false,
            show_toolbar: true,
            fullscreen: false,
            last_latency_ms: 0.0,
            e2e_stats: Stats::default(),
            hud_text: String::new(),
            hud_last_update: Instant::now() - std::time::Duration::from_millis(250),
            last_frame_capture: None,
            utilization: UtilizationSampler::new(),
            cpu_usage: 0.0,
            gpu_usage: 0.0,
            auto_start,
            hid: HidManager::new(),
            hid_entries: HidManager::enumerate(),
            hid_selected: 0,
            hid_target: 1,
            mirror_mouse_enabled: false,
            last_mirror_sent: None,
            hid_status: String::new(),
            canvas_rect: None,
            float_bar_visible: false,
            float_bar_rect: None,
            local_ui_hit: false,
            local_ui_hit_prev: false,
            menu_open: false,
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
        let frame_decoder = self.frame_decoder.clone();
        let camera_info = self.camera_info.clone();
        let selected_format = self.selected_format;
        let index = self
            .camera_list
            .get(self.selected_camera)
            .map(|(_, idx)| idx.clone())
            .unwrap_or_default();

        let handle = std::thread::spawn(move || {
            let decoder = Decoder::from_u8(decoder_shared.load(Ordering::Relaxed));
            let (mut cam, info) = match CameraCapture::new(
                index,
                RequestedFormat::new::<RgbFormat>(
                    nokhwa::utils::RequestedFormatType::AbsoluteHighestResolution,
                ),
                selected_format,
                decoder,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("Camera init error: {e}");
                    return;
                }
            };
            *camera_info.lock().unwrap() = Some(info);

            let (_width, _height) = cam.resolution();
            running.store(true, Ordering::SeqCst);

            while running.load(Ordering::SeqCst) {
                let t0 = Instant::now();
                match cam.next_frame() {
                    Ok(frame) => {
                        let read_ms = t0.elapsed().as_secs_f32() * 1000.0;
                        camera_fps.tick();
                        inter_frame_interval.tick();

                        let width = frame.width();
                        let height = frame.height();
                        let format_name = frame.format_name();

                        let mut fd = frame_decoder.lock().unwrap();
                        fd.set_kind(Decoder::from_u8(decoder_shared.load(Ordering::Relaxed)));
                        let t_decode = Instant::now();
                        let result = fd.decode_frame(frame.payload(), width, height);
                        drop(fd);

                        // 驱动可能谎报协商格式：以每帧实际负载为准更新。
                        {
                            let actual = frame.payload().format();
                            let mut guard = camera_info.lock().unwrap();
                            if let Some(info) = guard.as_mut() {
                                info.current = actual;
                            }
                        }
                        let (pixels, gpu_texture_index, gpu_textures_resized) = match result {
                            DecodeResult::Pixels(px) => (px, None, false),
                            DecodeResult::GpuTexture { texture_index, resized } => {
                                (vec![], Some(texture_index), resized)
                            }
                        };

                        frame_timing.record(
                            format_name,
                            read_ms,
                            t_decode.elapsed().as_secs_f32() * 1000.0,
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );

                        let timestamped = TimestampedFrame {
                            pixels,
                            width,
                            height,
                            capture_time: t0,
                            capture_ts: frame.capture_ts(),
                            read_elapsed: frame.read_elapsed(),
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

    /// 统一命令入口：工具栏按钮与右键菜单都通过 CmdId 路由到这里执行。
    fn execute_cmd(&mut self, cmd: CmdId, ctx: &egui::Context) {
        match cmd {
            CmdId::TogglePlay => {
                let running = self.camera_running.load(Ordering::SeqCst);
                if self.paused {
                    self.paused = false;
                    self.start_camera(ctx);
                } else if running {
                    self.paused = true;
                    self.stop_camera_thread();
                } else {
                    self.start_camera(ctx);
                }
            }
            CmdId::NextCamera => {
                let n = self.camera_list.len();
                if n > 0 {
                    self.selected_camera = (self.selected_camera + 1) % n;
                    self.restart_for_camera(ctx);
                }
            }
            CmdId::PrevCamera => {
                let n = self.camera_list.len();
                if n > 0 {
                    self.selected_camera = (self.selected_camera + n - 1) % n;
                    self.restart_for_camera(ctx);
                }
            }
            CmdId::Decoder(d) => {
                self.decoder = d;
                self.prev_decoder = Decoder::Scalar; // 强制触发解码器切换逻辑
            }
            CmdId::ToggleHud => {
                self.show_hud = !self.show_hud;
                self.reset_stats();
            }
            CmdId::ToggleToolbar => self.show_toolbar = !self.show_toolbar,
            CmdId::ToggleFullscreen => {
                self.fullscreen = !self.fullscreen;
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
            }
        }
    }

    /// 重置 min/avg/max 统计：HUD 开关与解码器切换时调用，便于对比。
    fn reset_stats(&mut self) {
        self.frame_timing.reset();
        self.inter_frame_interval.reset();
        self.e2e_stats.reset();
    }

    /// 顶部传统菜单栏：与右键菜单渲染同一棵菜单树（draw_menus），功能完全同步。
    fn draw_toolbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| self.draw_menus(ui, ctx));
        });
    }

    /// 完整菜单树：Camera / Decoder / Format / Display / DeskHop，
    /// 顶部菜单栏与右键菜单共用，保证功能同步。
    fn draw_menus(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.menu_button("Camera", |ui| self.draw_camera_menu(ui, ctx));
        ui.menu_button("Decoder", |ui| self.draw_decoder_menu(ui, ctx));
        ui.menu_button("Format", |ui| self.draw_format_menu(ui, ctx));
        ui.menu_button("Display", |ui| self.draw_display_menu(ui, ctx));
        ui.menu_button("DeskHop", |ui| self.draw_deskhop_menu(ui));
    }

    /* ==================== 菜单内容（菜单栏与右键菜单共用） ==================== */

    /// 播放控制 + 摄像头选择/切换。
    fn draw_camera_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let running = self.camera_running.load(Ordering::SeqCst);
        let play_label =
            if self.paused { "Resume" } else if running { "Pause" } else { "Start" };
        if ui.button(play_label).clicked() {
            self.execute_cmd(CmdId::TogglePlay, ctx);
            ui.close_menu();
        }

        ui.separator();

        let selected = self.selected_camera;
        let cam_names: Vec<String> = self.camera_list.iter().map(|(n, _)| n.clone()).collect();
        for (i, name) in cam_names.iter().enumerate() {
            if ui.selectable_label(selected == i, name.clone()).clicked() {
                self.selected_camera = i;
                self.restart_for_camera(ctx);
                ui.close_menu();
            }
        }

        ui.separator();

        if ui.button("Next Camera").clicked() {
            self.execute_cmd(CmdId::NextCamera, ctx);
            ui.close_menu();
        }
        if ui.button("Previous Camera").clicked() {
            self.execute_cmd(CmdId::PrevCamera, ctx);
            ui.close_menu();
        }
    }

    /// 解码实现切换（格式×实现矩阵自动回退）。
    fn draw_decoder_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        for d in [Decoder::Nokhwa, Decoder::Scalar, Decoder::Simd, Decoder::Gpu] {
            if ui.selectable_label(self.decoder == d, d.to_string()).clicked() {
                self.execute_cmd(CmdId::Decoder(d), ctx);
                ui.close_menu();
            }
        }
    }

    /// 摄像头采集格式：Auto（最快优先）或手动指定。
    fn draw_format_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let supported: Vec<PixelFormat> = self
            .camera_info
            .lock()
            .unwrap()
            .as_ref()
            .map(|i| i.supported.clone())
            .unwrap_or_default();
        let selected_format = self.selected_format;

        if ui
            .selectable_label(selected_format.is_none(), "Auto (fastest)")
            .clicked()
        {
            self.selected_format = None;
            self.reset_stats();
            self.restart_for_camera(ctx);
            ui.close_menu();
        }
        for f in supported {
            if ui
                .selectable_label(selected_format == Some(f), f.name())
                .clicked()
            {
                self.selected_format = Some(f);
                self.reset_stats();
                self.restart_for_camera(ctx);
                ui.close_menu();
            }
        }
    }

    /// 显示设置：HUD、菜单栏显隐、全屏。
    fn draw_display_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut hud_on = self.show_hud;
        if ui.toggle_value(&mut hud_on, "HUD").changed() {
            self.execute_cmd(CmdId::ToggleHud, ctx);
            ui.close_menu();
        }
        let mut tb_on = self.show_toolbar;
        if ui.toggle_value(&mut tb_on, "Toolbar").changed() {
            self.execute_cmd(CmdId::ToggleToolbar, ctx);
            ui.close_menu();
        }
        if ui
            .button(if self.fullscreen {
                "Exit Fullscreen"
            } else {
                "Fullscreen"
            })
            .clicked()
        {
            self.execute_cmd(CmdId::ToggleFullscreen, ctx);
            ui.close_menu();
        }
    }

    /// DeskHop HID 下发：mirror mouse 开关、目标板、设备连接与状态。
    fn draw_deskhop_menu(&mut self, ui: &mut egui::Ui) {
        if ui
            .toggle_value(&mut self.mirror_mouse_enabled, "Mirror Mouse")
            .changed()
        {
            self.last_mirror_sent = None;
            ui.close_menu();
        }

        ui.menu_button("Target", |ui| {
            ui.selectable_value(&mut self.hid_target, 0, "Output A");
            ui.selectable_value(&mut self.hid_target, 1, "Output B");
        });

        ui.menu_button("Device", |ui| {
            if ui.button("Refresh").clicked() {
                self.hid_entries = HidManager::enumerate();
                self.hid_selected =
                    self.hid_selected.min(self.hid_entries.len().saturating_sub(1));
                self.last_mirror_sent = None;
            }

            if self.hid_entries.is_empty() {
                ui.label(egui::RichText::new("No device").weak());
            }

            let connected = self.hid.is_connected();
            for (i, d) in self.hid_entries.iter().enumerate() {
                let name =
                    format!("DeskHop {:04X}:{:04X} #{}", d.vendor_id, d.product_id, i + 1);
                if ui.selectable_label(connected && self.hid_selected == i, name).clicked() {
                    self.hid_selected = i;
                    match self.hid.connect(&d.path) {
                        Ok(()) => {
                            self.hid_status = format!(
                                "connected {:04X}:{:04X}",
                                d.vendor_id, d.product_id
                            );
                            self.last_mirror_sent = None;
                        }
                        Err(e) => self.hid_status = e,
                    }
                    ui.close_menu();
                }
            }

            if connected {
                ui.separator();
                if ui.button("Disconnect").clicked() {
                    self.hid.disconnect();
                    self.mirror_mouse_enabled = false;
                    self.last_mirror_sent = None;
                    self.hid_status.clear();
                    ui.close_menu();
                }
            }
        });

        if !self.hid_status.is_empty() {
            ui.label(
                egui::RichText::new(&self.hid_status)
                    .small()
                    .color(egui::Color32::GRAY),
            );
        }
    }

    /// 悬浮工具栏内容（顶边呼出，镜像期间的紧凑控制条）：所有输入只作用于
    /// 本地 UI；☰ 内为完整菜单树（与顶部菜单栏同源）。
    fn draw_float_bar_contents(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
        let running = self.camera_running.load(Ordering::SeqCst);
        let play_label =
            if self.paused { "Resume" } else if running { "Pause" } else { "Start" };
        if ui.button(play_label).clicked() {
            self.execute_cmd(CmdId::TogglePlay, ctx);
        }

        let connected = self.hid.is_connected();
        ui.label(egui::RichText::new("●").color(if connected {
            egui::Color32::from_rgb(0x4C, 0xAF, 0x50)
        } else {
            egui::Color32::GRAY
        }));

        let mut mirror_on = self.mirror_mouse_enabled;
        let mirror_resp = ui.add_enabled(
            connected,
            egui::Button::new("Mirror Mouse").selected(mirror_on),
        );
        if mirror_resp.clicked() {
            mirror_on = !mirror_on;
        }
        if mirror_on != self.mirror_mouse_enabled {
            self.mirror_mouse_enabled = mirror_on;
            self.last_mirror_sent = None;
        }

        if ui.selectable_label(self.hid_target == 0, "A").clicked() {
            self.hid_target = 0;
            self.last_mirror_sent = None;
        }
        if ui.selectable_label(self.hid_target == 1, "B").clicked() {
            self.hid_target = 1;
            self.last_mirror_sent = None;
        }

        if connected {
            if ui.button("Disconnect").clicked() {
                self.hid.disconnect();
                self.mirror_mouse_enabled = false;
                self.last_mirror_sent = None;
                self.hid_status.clear();
            }
        } else if ui.button("Connect").clicked() {
            if let Some(d) = self.hid_entries.get(self.hid_selected).cloned() {
                match self.hid.connect(&d.path) {
                    Ok(()) => {
                        self.hid_status =
                            format!("connected {:04X}:{:04X}", d.vendor_id, d.product_id);
                        self.last_mirror_sent = None;
                    }
                    Err(e) => self.hid_status = e,
                }
            }
        }

        let mut hud_on = self.show_hud;
        if ui.toggle_value(&mut hud_on, "HUD").changed() {
            self.execute_cmd(CmdId::ToggleHud, ctx);
        }

        if ui
            .button(if self.fullscreen { "Windowed" } else { "Fullscreen" })
            .clicked()
        {
            self.execute_cmd(CmdId::ToggleFullscreen, ctx);
        }

            ui.separator();
            ui.menu_button("☰", |ui| {
                self.menu_open = true;
                self.draw_menus(ui, ctx);
            });

        if !self.hid_status.is_empty() {
            ui.label(
                egui::RichText::new(&self.hid_status)
                    .small()
                    .color(egui::Color32::GRAY),
            );
        }
        });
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
                    self.canvas_rect = Some(rect);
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

                // 顶边触发条 + 悬浮工具栏：镜像期间的本地 UI 入口（仿远程桌面连接栏）。
                // 仅在顶部菜单栏隐藏、且没有任何菜单（☰/右键）打开时才显示；
                // 工具栏及其弹层上的输入全部本地消费，HID 下发据此冻结
                // （见 update 中 local_ui_hit 的消费）。
                // egui 菜单走 LayerState::open_popups，不走 Memory::popup，
                // 故用 self.menu_open 由菜单闭包内置位自行跟踪（取上一帧值判定）。
                let menu_open_prev = self.menu_open;
                self.menu_open = false;

                let screen = ui.max_rect();
                let strip = egui::Rect::from_min_size(screen.min, egui::vec2(screen.width(), 5.0));
                let _strip_resp =
                    ui.interact(strip, egui::Id::new("mirror_top_strip"), egui::Sense::hover());
                let pointer = ctx.input(|i| i.pointer.hover_pos());
                let over_strip = pointer.is_some_and(|p| strip.expand(2.0).contains(p));
                let over_bar = self.float_bar_visible
                    && pointer
                        .zip(self.float_bar_rect)
                        .is_some_and(|(p, r)| r.expand(6.0).contains(p));

                // 显示：顶边触发，且顶部菜单栏未显示、且当前无菜单打开
                if over_strip && !self.show_toolbar && !menu_open_prev {
                    self.float_bar_visible = true;
                }

                // 隐藏：顶部菜单栏已显示（优先用原生菜单栏）→ 不再需要悬浮条；
                // 或指针明确回到画布内且不在悬浮条/弹层（菜单打开时 menu_open_prev 为真）上。
                let into_canvas = pointer.is_some_and(|p| {
                    p.y > strip.bottom() + 8.0
                        && self.float_bar_rect.is_some_and(|r| !r.contains(p))
                });
                let hide = self.float_bar_visible
                    && (self.show_toolbar
                        || (into_canvas && !over_bar && !over_strip && !menu_open_prev));
                if hide {
                    self.float_bar_visible = false;
                    self.float_bar_rect = None;
                }

                self.local_ui_hit = over_strip || over_bar;
                if self.float_bar_visible {
                    egui::Area::new(egui::Id::new("mirror_float_bar"))
                        .order(egui::Order::Foreground)
                        .anchor(egui::Align2::CENTER_TOP, [0.0, 0.0])
                        .show(ctx, |ui| {
                            // 平铺工具条（非弹出对话框样式）：深色半透明底，无边框阴影
                            let frame = egui::Frame::default()
                                .fill(egui::Color32::from_black_alpha(210))
                                .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                                .rounding(6.0);
                            frame.show(ui, |ui| {
                                self.draw_float_bar_contents(ui, ctx);
                            });
                            self.float_bar_rect = Some(ui.min_rect());
                        });
                    // 渲染了工具栏本身也算本地交互（覆盖首帧 rect 尚未记录的情况，
                    // 并覆盖 ☰ 弹层打开的每一帧）
                    self.local_ui_hit = true;
                }

                // 右键菜单：覆盖整个画面区域；镜像期间左右键需 100% 透传远端，
                // 本地右键菜单整体禁用。打开时置位 menu_open，使悬浮条保持可见且不透传。
                let resp = ui.interact(
                    ui.max_rect(),
                    egui::Id::new("canvas_context_menu"),
                    egui::Sense::click(),
                );
                if !self.mirror_mouse_enabled {
                    resp.context_menu(|ui| {
                        self.menu_open = true;
                        self.draw_context_menu(ui, ctx);
                    });
                }
            });
    }

    /// 右键菜单：包含工具栏的全部功能与显示设置，通过 CmdId 统一路由。
    /// 右键菜单：与顶部菜单栏渲染同一棵菜单树，保持嵌套子菜单结构。
    fn draw_context_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.draw_menus(ui, ctx);
    }

    /// 在画面左上角叠加半透明状态面板。文本每 ~250ms 重建一次，数值不会
    /// 变化过快；展示的是原运行时日志打印的数据（格式/解码耗时/帧数等）。
    fn draw_hud(&mut self, ui: &egui::Ui, image_rect: egui::Rect) {
        let now = Instant::now();
        if now.duration_since(self.hud_last_update).as_millis() >= 250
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
            let interval = self.inter_frame_interval.stats();
            let (cpu, gpu) = self.utilization.tick();
            self.cpu_usage = cpu;
            self.gpu_usage = gpu;
            self.hud_text = format!(
                "Resolution: {}x{}\nFormat: {}\nCamera FPS: {}\nUI FPS: {:.1}\nFrames: {}\nDecoder: {}\nCPU: {:.0}%  GPU: {:.0}%\nState: {}\n-- min / avg / max / RT (ms) --\nFrame interval: {:.1} / {:.1} / {:.1} / {:.1}\nRead block: {:.1} / {:.1} / {:.1} / {:.1}\nDecode: {:.1} / {:.1} / {:.1} / {:.1}\nFrame total: {:.1} / {:.1} / {:.1} / {:.1}\nE2E latency: {:.1} / {:.1} / {:.1} / {:.1}",
                w,
                h,
                timing.format,
                self.camera_fps.fps(),
                self.ui_fps_counter.fps,
                timing.frame_count,
                self.decoder,
                self.cpu_usage,
                self.gpu_usage,
                state,
                interval.min_ms(),
                interval.avg_ms(),
                interval.max_ms(),
                interval.last_ms(),
                timing.read.min_ms(),
                timing.read.avg_ms(),
                timing.read.max_ms(),
                timing.read.last_ms(),
                timing.decode.min_ms(),
                timing.decode.avg_ms(),
                timing.decode.max_ms(),
                timing.decode.last_ms(),
                timing.total.min_ms(),
                timing.total.avg_ms(),
                timing.total.max_ms(),
                timing.total.last_ms(),
                self.e2e_stats.min_ms(),
                self.e2e_stats.avg_ms(),
                self.e2e_stats.max_ms(),
                self.e2e_stats.last_ms(),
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
                let mut fd = self.frame_decoder.lock().unwrap();
                if !fd.has_gpu() {
                    fd.init_gpu(
                        render_state.device.clone(),
                        render_state.queue.clone(),
                        false,
                    );
                    let device = render_state.device.clone();
                    let mut renderer = render_state.renderer.write();
                    for i in 0..2 {
                        if let Some(tex) = fd.output_texture(i) {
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
        }

        // 解码器切换后强制用新解码器重解当前帧（立即生效，无需等新帧）。
        // 放在 update 开头，保证 toolbar 隐藏时切换依然生效。
        if self.decoder != self.prev_decoder {
            self.prev_decoder = self.decoder;
            self.decoder_shared.store(self.decoder.to_u8(), Ordering::Relaxed);
            self.last_frame_capture = None;
            self.gpu_display_tid = None;
            self.reset_stats();
        }

        if self.show_toolbar {
            self.draw_toolbar(ctx);
        }

        // 命令行指定 --camera 时自动开启摄像头（仅首次）
        if self.auto_start && !self.camera_running.load(Ordering::SeqCst) {
            self.auto_start = false;
            self.start_camera(ctx);
        }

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
                    // 优先用 MF 样本时间戳算"拍到→显示"真实延迟；但部分驱动
                    // 的样本时间戳基于 QPC 时钟（未来时间/恒偏差），不可信时
                    // 用"请求时刻 + 取帧阻塞耗时"估计采集时刻。
                    self.last_latency_ms = match timestamped.capture_ts {
                        Some(ts) => {
                            let now = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default();
                            let age = now.saturating_sub(ts);
                            if now >= ts && age.as_millis() < 1000 {
                                age.as_secs_f32() * 1000.0
                            } else {
                                latency_estimate(&timestamped)
                            }
                        }
                        None => latency_estimate(&timestamped),
                    };
                    self.e2e_stats.push(self.last_latency_ms);

                    if let Some(idx) = timestamped.gpu_texture_index {
                        if timestamped.gpu_textures_resized {
                            if let Some(render_state) = frame.wgpu_render_state() {
                                let fd = self.frame_decoder.lock().unwrap();
                                let device = render_state.device.clone();
                                let mut renderer = render_state.renderer.write();
                                for i in 0..2 {
                                    if let Some(tex) = fd.output_texture(i) {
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

        // Mirror mouse：把鼠标在画面上的相对位置换算为绝对坐标（0..32767），
        // 经 Vendor HID 以 MIRROR_MOUSE_MSG 下发到目标板；坐标或按键变化时才发送。
        // 指针位于本地 UI 区（顶边触发条/悬浮工具栏/其弹层，含上一帧）时不透传：
        // 位置与按键全部冻结不发，并清空 last_mirror_sent，
        // 保证移回画布后第一帧立即重新同步绝对坐标。
        let suppress = !self.mirror_mouse_enabled
            || !self.hid.is_connected()
            || self.local_ui_hit
            || self.local_ui_hit_prev;

        if suppress {
            self.last_mirror_sent = None;
        } else {
            let (hover, primary, secondary, middle) = ctx.input(|i| {
                (
                    i.pointer.hover_pos(),
                    i.pointer.button_down(egui::PointerButton::Primary),
                    i.pointer.button_down(egui::PointerButton::Secondary),
                    i.pointer.button_down(egui::PointerButton::Middle),
                )
            });

            if let (Some(rect), Some(p)) = (self.canvas_rect, hover) {
                if rect.width() > 0.0 && rect.height() > 0.0 {
                    let nx = ((p.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                    let ny = ((p.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                    let x = (nx * hid::MAX_SCREEN_COORD as f32) as i16;
                    let y = (ny * hid::MAX_SCREEN_COORD as f32) as i16;

                    let mut buttons = 0u8;
                    if primary {
                        buttons |= 1; // left
                    }
                    if secondary {
                        buttons |= 2; // right
                    }
                    if middle {
                        buttons |= 4; // middle
                    }

                    if self.last_mirror_sent != Some((x, y, buttons)) {
                        match self
                            .hid
                            .send_mirror_mouse(self.hid_target, buttons, x, y, 0)
                        {
                            Ok(()) => self.last_mirror_sent = Some((x, y, buttons)),
                            Err(e) => self.hid_status = e,
                        }
                    }
                }
            }
        }

        // draw_canvas 先于本段执行：local_ui_hit 同帧置位同帧消费；跨帧吸收
        // 靠 prev。读完即清零，下一帧由 draw_canvas 重新置位。
        self.local_ui_hit_prev = self.local_ui_hit;
        self.local_ui_hit = false;
    }
}

/// 单解码器基准：采集 + 解码运行 `seconds` 秒，返回统计摘要。
/// `res` 为 Some((w,h)) 时用 Exact 请求该分辨率（默认 AbsoluteHighestResolution）；
/// `format` 为 Some 时优先以该格式重开摄像头（None = 自动选最快）。
fn bench_single(seconds: f64, decoder: Decoder, res: Option<(u32, u32)>, format: Option<PixelFormat>) -> String {
    let mut frame_decoder = FrameDecoder::new(decoder);
    if decoder == Decoder::Gpu {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("wgpu adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("wgpu device");
        frame_decoder.init_gpu(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
            true,
        );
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

    let (mut cam, _info) = match CameraCapture::new(CameraIndex::default(), requested, format, decoder) {
        Ok(v) => v,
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
                frame_decoder.decode_frame(frame.payload(), w, h);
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

/// CLI 基准入口：`--bench [seconds] [nokhwa|scalar|simd|gpu|all] [width] [height] [yuyv|nv12|mjpeg|bgr|rgb]`。
fn run_benchmark(
    seconds: f64,
    decoder: Option<Decoder>,
    res: Option<(u32, u32)>,
    format: Option<PixelFormat>,
) {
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
        println!("{}", bench_single(seconds, d, res, format));
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    // HID 诊断：列出全部 HID 顶层集合，核对 DeskHop Vendor 接口是否被系统枚举。
    if args.iter().any(|a| a == "--hid-scan") {
        let devices = hid::scan_all();
        println!("scanning HID top-level collections ... {} found", devices.len());
        for d in &devices {
            let deskhop = if d.usage_page == hid::DESKHOP_USAGE_PAGE
                && d.usage == hid::DESKHOP_USAGE
            {
                "  <== DeskHop vendor"
            } else {
                ""
            };
            println!(
                "{:04X}:{:04X}  page=0x{:04X} usage=0x{:02X}{}",
                d.vendor_id, d.product_id, d.usage_page, d.usage, deskhop
            );
        }
        return Ok(());
    }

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
        let format = match args.get(pos + 5).map(|s| s.as_str()) {
            None => None,
            Some(name) => match PixelFormat::from_name(name) {
                Some(f) => Some(f),
                None => {
                    eprintln!("unknown format '{name}' (use yuyv/nv12/mjpeg/bgr/rgb)");
                    return Ok(());
                }
            },
        };
        run_benchmark(seconds, decoder, res, format);
        return Ok(());
    }

    tracing_subscriber::fmt::init();

    // GUI 参数：--decoder <nokhwa|scalar|simd|gpu> 指定初始解码器；
    // --format <yuyv|nv12|mjpeg|bgr|rgb> 指定初始摄像头格式（默认自动选最快）；
    // --camera / --no-camera 控制启动后是否自动开启摄像头（默认不开启）。
    let mut decoder = Decoder::Scalar;
    let mut auto_start = false;
    let mut selected_format: Option<PixelFormat> = None;
    {
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--decoder" => {
                    i += 1;
                    if let Some(name) = args.get(i) {
                        decoder = match name.as_str() {
                            "nokhwa" => Decoder::Nokhwa,
                            "scalar" => Decoder::Scalar,
                            "simd" => Decoder::Simd,
                            "gpu" => Decoder::Gpu,
                            other => {
                                eprintln!(
                                    "unknown decoder '{other}' (use nokhwa/scalar/simd/gpu)"
                                );
                                return Ok(());
                            }
                        };
                    }
                }
                "--format" => {
                    i += 1;
                    if let Some(name) = args.get(i) {
                        match PixelFormat::from_name(name) {
                            Some(f) => selected_format = Some(f),
                            None => {
                                eprintln!(
                                    "unknown format '{name}' (use yuyv/nv12/mjpeg/bgr/rgb)"
                                );
                                return Ok(());
                            }
                        }
                    }
                }
                "--camera" => auto_start = true,
                "--no-camera" => auto_start = false,
                _ => {}
            }
            i += 1;
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size(Vec2::new(800.0, 600.0)),
        ..Default::default()
    };

    eframe::run_native(
        "DeskHop Mirror",
        options,
        Box::new(move |cc| {
            Ok(Box::new(DeskHopMirrorApp::new(
                cc,
                decoder,
                auto_start,
                selected_format,
            )))
        }),
    )
}
