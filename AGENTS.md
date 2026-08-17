# AGENT.md — deskhop-mirror

## 项目概述

Windows 桌面摄像头镜像工具。使用 nokhwa 采集摄像头 YUYV 帧，实时解码为 RGB 并通过 egui/wgpu 渲染到窗口。支持全屏、暂停、多解码器切换、HUD 性能监控、CPU/GPU 占用采样，以及 `--bench` 无界面基准模式。

## 构建与运行

```bash
cargo run --release              # 启动 GUI（必须用 release，debug 模式性能不足）
cargo run --release -- --bench   # 无界面基准模式（采集+解码+输出资源占用表）
cargo test                       # 运行全部测试（含 GPU 解码正确性验证）
cargo check                      # 仅编译检查
```

Release 构建启用 LTO + codegen-units=1（见 Cargo.toml `[profile.release]`）。

## 架构

```
src/
├── main.rs              # egui App 实现、UI 工具栏、相机线程管理、HUD
├── camera.rs            # 摄像头采集（CameraCapture）、帧数据（Frame）、双缓冲（SwapBuffer）
├── utilization.rs       # Windows API CPU/GPU 占用采样
└── decoder/
    ├── mod.rs           # Decoder 枚举、DecodeResult、FrameDecoder 统一接口、rgb_to_color32、测试
    ├── scalar.rs        # BT.601 标量 YUYV→Color32 解码
    ├── simd.rs          # AVX2 SIMD YUYV→Color32 解码（无 AVX2 回退 scalar）
    └── gpu.rs           # GpuDecoder：compute shader YUYV→RGB，零拷贝 GPU 纹理输出
```

### 数据流

```
摄像头 → [采集线程] CameraCapture::next_frame() → Frame
       → FrameDecoder::decode_yuyv() → DecodeResult
       → SharedSwapBuffer（TimestampedFrame）
       → [UI 线程] SwapBuffer::read() → 上传纹理 / GPU 纹理直接渲染 → egui
```

- 采集线程在 `main.rs::start_camera()` 中 spawn
- 解码在采集线程完成（通过 `FrameDecoder`），UI 只做纹理上传或 GPU 纹理采样
- `FrameDecoder` 内部复用 `rgb_buf`（Nokhwa 路径），避免每帧分配中间缓冲
- 事件驱动重绘：新帧写入后调用 `egui::request_repaint()`

### FrameDecoder 统一接口

`FrameDecoder`（decoder/mod.rs）封装所有解码后端的分发逻辑和状态：

```rust
pub struct FrameDecoder {
    kind: Decoder,           // 当前解码器选择
    gpu: Option<GpuDecoder>, // GPU 解码器（延迟初始化）
    rgb_buf: Vec<u8>,        // Nokhwa 路径中间缓冲
}

pub enum DecodeResult {
    Pixels(Vec<egui::Color32>),                    // CPU 解码结果
    GpuTexture { texture_index: usize, resized: bool }, // GPU 解码结果（纹理已在 GPU 上）
}
```

关键方法：
- `new(kind)` — 创建解码器，GPU 未初始化
- `init_gpu(device, queue, readback)` — 延迟初始化 GPU 解码器
- `set_kind(kind)` — 切换解码器类型
- `decode_yuyv(yuyv, width, height)` — 统一解码入口，内部分发到 scalar/simd/nokhwa/gpu
- `output_texture(index)` — 获取 GPU 输出纹理引用（零拷贝渲染用）
- `rgb_to_pixels(rgb)` — 静态方法，RGB 直通（非 YUYV 帧）

`FrameDecoder` 通过 `Arc<Mutex<FrameDecoder>>` 在 UI 线程和采集线程间共享。UI 线程负责 GPU 初始化和纹理注册，采集线程负责解码。

### 解码器

四种解码器（`Decoder` 枚举，decoder/mod.rs）：

| 解码器 | 实现 | 说明 |
|--------|------|------|
| Scalar | `decode_yuyv_to_color32_scalar` | BT.601 整数公式参考实现 |
| SIMD | `decode_yuyv_to_color32_simd` | AVX2 8 像素/次，无 AVX2 回退 scalar |
| GPU | `GpuDecoder::decode` | Compute shader YUV→RGB，零拷贝纹理输出 |
| Nokhwa | nokhwa-core `buf_yuyv422_to_rgb` | 对比测试 |

### GPU 解码路径

**GUI 模式**（零拷贝，readback_enabled=false）：
```
CPU 拆分 YUYV→Y/UV 纹理 → compute shader 解码 → texture_storage_2d<rgba8unorm>
→ egui register_native_texture 直接采样（解码结果不经过 CPU）
```

**Bench/Test 模式**（readback_enabled=true）：
```
同上 → copy_buffer_to_buffer → staging buffer → map_async 回读 CPU → Vec<Color32>
```

GPU 使用双缓冲输出纹理（texture_index 0/1），支持流水线解码。

### 解码器切换

通过 `Arc<AtomicU8>` 共享当前解码器选择。UI 线程写入原子值，采集线程每帧读取并调用 `FrameDecoder::set_kind()`，无需重启线程。切换后立即用新解码器重解当前帧。

### 关键线程安全设计

- `Arc<Mutex<FrameDecoder>>`：UI 线程和采集线程共享，UI 负责 GPU 初始化，采集线程负责解码
- `SharedSwapBuffer`：双缓冲 + Mutex，写端在采集线程，读端在 UI 线程，move 语义传递像素所有权
- `CameraFpsCounter`：AtomicU32 帧计数 + Mutex<Instant> 时间窗口
- `Arc<AtomicU8>`：解码器选择，无锁读写

## 测试

```bash
cargo test
```

测试覆盖（decoder/mod.rs 底部 `#[cfg(test)]`）：
- Scalar/SIMD/Nokhwa 三路径一致性
- GPU vs Scalar 输出比对（含条纹图案多尺寸测试）
- GPU 性能冒烟测试

GPU 测试需要 wgpu 适配器（CI 环境如无 GPU 会跳过/失败）。

## 注意事项

- 仅支持 Windows（`windows-sys` 依赖用于性能计数器）
- YUYV 色度子采样：每个宏像素 `[Y0, U, Y1, V]`，U/V 由两像素共享
- BT.601 有限范围：Y∈[16,235]，UV∈[16,240]
- GPU compute shader 的 storage buffer 使用 padded 行布局（256 字节对齐），stride 通过 uniform 传递
- `--bench` 模式独立创建 wgpu device，不走 egui 渲染
