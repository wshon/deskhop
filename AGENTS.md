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
├── main.rs           # egui App 实现、UI 工具栏、相机线程管理、HUD
├── camera.rs         # 摄像头采集（CameraCapture）、YUYV→RGB 四种解码器、GPU 解码器（GpuDecoder）
└── utilization.rs    # Windows API CPU/GPU 占用采样
```

### 数据流

```
摄像头 → [采集线程] YUYV 帧 → CameraCapture::decode() → Vec<Color32> → SharedSwapBuffer → [UI 线程] mem::take → 上传纹理 → egui 渲染
```

- 采集线程在 `main.rs::start_camera()` 中 spawn，通过 `SharedSwapBuffer` 双缓冲传递像素（move 语义，零拷贝）
- 解码在采集线程完成（非 UI 线程），UI 只做纹理上传
- `CameraCapture` 内部复用 `rgb_buf`，避免每帧分配 RGB 中间缓冲
- 事件驱动重绘：新帧写入后调用 `egui::request_repaint()`

### 解码器

四种解码器（`Decoder` 枚举，camera.rs:20）：

| 解码器 | 实现 | 说明 |
|--------|------|------|
| Scalar | `decode_yuyv_to_rgb_scalar` | BT.601 整数公式参考实现 |
| SIMD | `decode_yuyv_to_rgb_simd` | AVX2 8 像素/次，无 AVX2 回退 scalar |
| GPU | `GpuDecoder::decode` | Compute shader YUV→RGB，打包 RGBA8→u32 写入 storage buffer |
| Nokhwa | nokhwa-core `buf_yuyv422_to_rgb` RGBA 输出 | 对比测试 |

GPU 解码路径：CPU 拆分 YUYV→Y/UV 纹理 → compute shader 解码 → storage buffer → copy_buffer_to_buffer → staging buffer → map_async 回读 CPU → ColorImage。

### 解码器切换

通过 `Arc<AtomicU8>` 共享当前解码器选择。UI 线程写入原子值，采集线程每帧读取，无需重启线程。

### 关键线程安全设计

- `SharedSwapBuffer`：双缓冲 + Mutex，写端在采集线程，读端在 UI 线程，move 语义传递像素所有权
- `CameraFpsCounter`：AtomicU32 帧计数 + Mutex<Instant> 时间窗口
- `GpuDecoder`：由 `Arc<Mutex<Option<GpuDecoder>>>` 持有，仅 GPU 解码器时加锁

## 测试

```bash
cargo test
```

测试覆盖（camera.rs 底部 `#[cfg(test)]`）：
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
