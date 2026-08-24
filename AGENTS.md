# AGENT.md — deskhop-mirror

## 项目概述

Windows 桌面摄像头镜像工具。使用 nokhwa（MSMF，vendor 补丁启用 MF_LOW_LATENCY）采集摄像头帧（YUYV/NV12/MJPEG/RAWBGR），按"格式×实现"矩阵实时解码为 RGB 并通过 egui/wgpu 渲染到窗口。支持全屏、暂停、多解码器切换、摄像头格式自动/手动选择、HUD 性能监控、CPU/GPU 占用采样，以及 `--bench` 无界面基准模式。

## 构建与运行

```bash
cargo run --release                       # 启动 GUI（必须用 release，debug 模式性能不足）
cargo run --release -- --camera           # GUI 并自动开启摄像头
cargo run --release -- --bench            # 无界面基准模式（采集+解码+输出资源占用表）
cargo run --release -- --bench 5 all 1920 1080 nv12   # bench 可指定 秒/解码器/宽/高/格式
cargo test --workspace                    # 运行全部测试（注意 --workspace，根包只含 main 测试）
cargo check                               # 仅编译检查
```

GUI 参数：`--decoder <nokhwa|scalar|simd|gpu>`、`--format <yuyv|nv12|mjpeg|bgr|rgb>`、`--camera`/`--no-camera`。

Release 构建启用 LTO + codegen-units=1（见 Cargo.toml `[profile.release]`）。

## 架构

Cargo workspace：

```
src/
├── main.rs              # egui App、UI 工具栏/右键菜单、相机线程管理、HUD、--bench
└── utilization.rs       # Windows API CPU/GPU 占用采样
crates/
├── camera/              # CameraCapture（两阶段格式协商）、Frame/FramePayload、双缓冲、Stats
└── decoder/
    ├── lib.rs           # Decoder/PixelFormat 矩阵、FramePayload、FrameDecoder 统一接口、测试
    ├── yuyv.rs          # YUYV→Color32 标量（BT.601）+ SIMD 共享尾部处理
    ├── nv12.rs          # NV12→Color32 标量（2×2 共享 UV）
    ├── rgb.rs / bgr.rs  # RGB/BGR→Color32 标量打包
    ├── jpeg.rs          # MJPEG→RGB（zune-jpeg，Nokhwa/mozjpeg 对照）
    ├── simd/            # AVX2 内核（运行时检测，无 AVX2 回退标量）
    │   ├── mod.rs       # 各格式 simd wrapper：检测 + 回退分发
    │   ├── yuyv.rs / nv12.rs / pack.rs
    └── gpu/
        └── mod.rs       # GpuDecoder：compute shader YUYV→RGB，零拷贝纹理输出
```

### 格式×实现矩阵

`PixelFormat`（Yuyv/Nv12/Jpeg/Rgb/Bgr）声明每种格式支持的解码实现
（`PixelFormat::supported_decoders`），`Decoder::effective_for(format)` 在所选实现
不支持该格式时按支持列表首位回退（如 GPU 遇 NV12/MJPEG 回退 SIMD）：

| 格式 | Scalar | SIMD | GPU | Nokhwa | 说明 |
|------|--------|------|-----|--------|------|
| YUYV | ✓ | ✓ | ✓ | ✓ | GPU 仅此格式 |
| NV12 | ✓ | ✓ | →SIMD | ✓ | 2×2 共享 UV |
| MJPEG | zune | zune | →SIMD | mozjpeg | zune 解码包 catch_unwind |
| RAWBGR/RAWRGB | ✓ | ✓ | →SIMD | ✓ | 纯打包（无色彩转换） |

- 自动选格式优先级：YUYV > NV12 > RAWBGR > RAWRGB > MJPEG（`PixelFormat::priority`）
- 摄像头打开为两阶段：先默认打开探测 `compatible_camera_formats()`，再按
  preferred/自动优先级携带原分辨率/fps 用 `Closest` 重开；失败回退原格式
- `Frame.payload: FramePayload` 携带实际格式；`next_frame` 按
  `source_frame_format()` 分发，未知格式兜底 nokhwa `decode_image` 转 RGB

### 数据流

```
摄像头 → [采集线程] CameraCapture::next_frame() → Frame(FramePayload)
       → FrameDecoder::decode_frame()（矩阵分发）→ DecodeResult
       → SharedSwapBuffer（TimestampedFrame）
       → [UI 线程] SwapBuffer::read() → 上传纹理 / GPU 纹理直接渲染 → egui
```

- 采集线程在 `main.rs::start_camera()` 中 spawn；解码在采集线程完成
- `FrameDecoder` 内部复用 `rgb_buf`，避免每帧分配中间缓冲
- 事件驱动重绘：新帧写入后调用 `egui::request_repaint()`
- `CameraInfo`（实际格式+支持列表）经 `Arc<Mutex<Option<CameraInfo>>>` 共享给 UI：
  右键菜单 Format 子菜单（Auto (fastest) + 各格式），HUD Format 行显示真实格式名；
  驱动谎报时以每帧实际负载格式更新

### FrameDecoder 统一接口

```rust
pub struct FrameDecoder {
    kind: Decoder,             // 当前解码实现选择
    gpu: Option<GpuDecoder>,   // GPU 解码器（延迟初始化）
    rgb_buf: Vec<u8>,          // 中间缓冲复用
}

pub enum DecodeResult {
    Pixels(Vec<egui::Color32>),
    GpuTexture { texture_index: usize, resized: bool },
}
```

关键方法：`new(kind)`、`init_gpu(device, queue, readback)`、`set_kind(kind)`、
`decode_frame(&FramePayload, w, h)`（统一入口，矩阵分发）、`output_texture(index)`。

`FrameDecoder` 通过 `Arc<Mutex<FrameDecoder>>` 在 UI/采集线程间共享；
解码器选择另经 `Arc<AtomicU8>` 无锁传递，采集线程每帧 `set_kind()` 即时生效。

### GPU 解码路径

**GUI 模式**（零拷贝，readback_enabled=false）：CPU 拆分 YUYV→Y/UV 纹理 →
compute shader → rgba8unorm 纹理 → egui register_native_texture 直接采样。
**Bench/Test 模式**（readback_enabled=true）：同上 + staging buffer 回读 CPU。
GPU 双缓冲输出纹理（texture_index 0/1）支持流水线解码。

## 测试

```bash
cargo test --workspace
```

测试覆盖（crates/decoder/src/lib.rs 底部 `#[cfg(test)]`）：
- YUYV：Scalar/SIMD/Nokhwa/GPU 一致性（含条纹图案多尺寸）+ 性能冒烟
- NV12：scalar==SIMD==nokhwa 精确一致（偶数尺寸）+ 性能冒烟
- RGB/BGR 打包：scalar vs SIMD 精确一致，BGR 另对比 nokhwa
- MJPEG：zune vs mozjpeg 容差比对（|Δ|≤20，均值≤4）+ FrameDecoder 集成
- 格式×实现矩阵不变量（supports/effective_for/preferred/nokhwa 往返）

GPU 测试需要 wgpu 适配器（CI 环境如无 GPU 会失败）。

## 注意事项

- 仅支持 Windows（`windows-sys` 用于性能计数器；nokhwa MSMF 后端）
- nokhwa-bindings-windows 为 vendor 补丁（MF_LOW_LATENCY；RGB24→FrameFormat::RAWBGR）
- YUYV 色度子采样：宏像素 `[Y0, U, Y1, V]`；NV12 = `[Y(w*h) | UV 交错(w*h/2)]` 要求偶数宽高
- BT.601 有限范围：Y∈[16,235]，UV∈[16,240]，与 nokhwa yuyv444_to_rgb 同公式
- AVX2 路径均运行时 `is_x86_feature_detected` 检测，非 AVX2 自动回退 scalar
- `compatible_fourcc` 最多返回 2 项，格式列表必须用 `compatible_camera_formats()`
- `--bench` 模式独立创建 wgpu device，不走 egui 渲染
