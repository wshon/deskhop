# AGENTS.md — deskhop (DeskHop 固件，本地开发笔记)

> 本文件为本地开发笔记，用于避免重复踩坑。**不要提交到上游仓库**（可加进 .gitignore）。
> 项目本体：https://github.com/hrvach/deskhop （Fast Desktop Switching KVM，C / RP2040 Pico / TinyUSB）。

## 仓库布局（重要）

`deskhop-mirror/` 是以 git subtree 方式并入的 Windows 摄像头镜像工具（Rust/egui，
通过 Vendor HID 向本固件下发 mirror mouse 绝对坐标）。其开发笔记见
`deskhop-mirror/AGENTS.md`，构建用 `cargo run --release`（在子目录内执行）。

**日常开发直接在 `deskhop-mirror/` 子目录进行**，提交到本仓库后用 subtree push 同步回服务器：

```bash
# 1) 正常修改 deskhop-mirror/ 子目录，在本仓库提交：
git add deskhop-mirror && git commit -m "..."

# 2) 拆分出子目录相关提交并推送到 git.wshon.com/wshon/deskhop-mirror 的 egui 分支：
git subtree push --prefix=deskhop-mirror mirror egui

# 3) （可选）让原独立副本对齐：
cd C:\Users\wshon\ws\deskhop-mirror; git pull
```

若同时在独立副本（或网页端）产生了新提交，先合入再推送，避免分叉：
```bash
git fetch mirror
git subtree pull --prefix=deskhop-mirror mirror egui   # 解决冲突后正常提交，再执行 subtree push
```

remote `mirror` → https://git.wshon.com/wshon/deskhop-mirror；原始独立副本仍保留在
`C:\Users\wshon\ws\deskhop-mirror`。注意 subtree push 每次会重算拆分，子目录历史大时略慢属正常。


## 这是什么

- 双 RP2040 Pico 通过 UART + 数字隔离器互联的 KVM 切换器固件。
- 一台板当 USB Host（接键鼠），另一台当 USB Device（接电脑），互相转发输入。
- **普通模式 (normal)**：枚举为键盘+鼠标 HID（VID/PID `0x1209/0xc000`）。
- **配置模式 (config mode)**：按 `Left Ctrl + Right Shift + C + O` 重启进入，枚举为
  `0x2e8a/0x107c` + Vendor HID 接口 + MSC 虚拟磁盘（DESKHOP 盘里的 config.htm）。
- 配置通过 **WebHID**（浏览器连 Vendor HID 接口）读写，不是走磁盘文件本身。

## 编译方案（重要，先看这节）

**必须用 WSL 编译，不要尝试 Windows 原生编译。**

- Windows 侧只有 `clang` 作为 host C 编译器，且缺 Windows SDK/msvcrt，导致 host 工具
  `elf2uf2`（把 .elf 转 .uf2）链接失败。CMake 顶层能配置，但 `cmake --build` 会在
  `elf2uf2` 子工程配置阶段挂掉。这是环境限制，与代码无关。
- WSL 里有完整工具链：`arm-none-eabi-gcc`、`gcc`、`cmake`。代码在 Windows FS，
  WSL 通过 `/mnt/c/Users/wshon/ws/deskhop` 访问同一份文件。

标准命令（从 PowerShell 调用 WSL，或用 WSL 终端）：
```bash
# 在 WSL 中：
cd /mnt/c/Users/wshon/ws/deskhop
rm -rf buildwsl
cmake -S . -B buildwsl          # 配置（约 1-2 分钟，首次拉 pico-sdk）
cmake --build buildwsl -j4      # 产物 buildwsl/deskhop.elf
```
- `build/` 与 `buildwsl/` 已在 .gitignore。
- `buildwsl` 已验证可用；Windows 的 `build/` 目录建议删掉，避免带 `/mnt/c` 旧缓存的
  CMakeCache 冲突（删掉重配即可，但反正用 WSL 编译）。
- 烧录：把生成的 `deskhop.uf2`（或 release 里的预编译镜像）拷到 BOOTSEL 出现的 RPI-RP2 盘。

## 目录与关键文件

```
src/
  main.c                 主循环、core1、热键注册
  setup.c                board 探测、config mode 判定(is_config_mode_active)、DMA/UART 初始化
  usb_descriptors.c      ★ USB 描述符：普通/配置/（新增）普通+Vendor 三套配置
  usb.c                  TinyUSB 回调：tud_hid_set_report_cb（WebHID 配置入口 + 安全闸门）
  protocol.c             ★ API 字段表 api_field_map[]（idx->config 偏移），uart 包收发
  handlers.c             热键处理、UART 消息处理（handle_api_msgs 走字段表）
  uart.c                 process_packet / uart_handler[] / validate_packet（白名单包类型）
  utils.c                load_config / save_config / wipe_config / validate_packet
  defaults.c             default_config（所有默认值，加字段要补这里）
  structs.h              ★ device_t / config_t 结构体（加配置字段改这里）
  include/config.h       CURRENT_CONFIG_VERSION（结构变更记得 +1）
  include/constants.h    ITF_NUM_HID / _VENDOR / _REL_M / _MSC 接口号
webconfig/
  form.py                表单字段定义（FormField(idx, ...)，idx 对应 protocol.c 字段表）
  templates/              Jinja2 模板：main.html / form.html / script.js（WebHID 连接逻辑）
  render.py              生成 config.htm（自解压 base64），改模板后必须重跑
  config.htm / config-unpacked.htm   生成产物，需提交
```

## 配置项（config_t）添加流程

1. `src/include/structs.h` 的 `config_t` 增加字段（顺序随意，全部用 offsetof 计算）。
2. `src/defaults.c` 的 `default_config` 给默认值。
3. `src/include/config.h` 的 `CURRENT_CONFIG_VERSION` +1（旧配置会回退默认，需重设）。
4. `src/protocol.c` 的 `api_field_map[]` 增加 `{ idx, false, TYPE, len, offsetof(device_t, config.xxx) }`。
5. 若要在 Web UI 暴露：`webconfig/form.py` 的 `CONFIG_`（或 OUTPUT_/STATUS_）列表加
   `FormField(idx, "显示名", None, {}, "uint8", "checkbox")`，然后 `cd webconfig && python3 render.py`
   重新生成 `config.htm` + `config-unpacked.htm`。
   - 注意：render.py 需要 `jinja2`（`pip install jinja2`）。表单 idx 即字段表 idx。

## 已添加功能：fast_config（普通模式直接 HID 配置）

- 含义：普通模式下也暴露 Vendor HID 接口（用于 WebHID 配置），**但不带虚拟磁盘(MSC)**。
- 开关：`config.fast_config`（默认 1/开启）。对应字段表 `idx 84`。Web UI 复选框 "Fast Config (HID, no disk)"。
- 实现要点：
  - `usb_descriptors.c` 新增描述符 `fast_config[]`（HID0 + 相对鼠标 + Vendor HID，无 MSC），
    非 debug 接口数 3，debug 含 CDC 为 4。选择逻辑：
    `config_mode_active -> desc_configuration_config`（含磁盘）；
    `fast_config -> fast_config[]`（仅 Vendor HID）；
    否则 `desc_configuration`（纯键鼠）。
  - `usb.c` `tud_hid_set_report_cb` 安全闸门放宽为
    `if (!config_mode_active && !config.fast_config) return;`
    （仍受 `validate_packet` 限制，只允许安全配置类包，不含固件升级）。
  - `script.js` 连接过滤器追加 `{ vendorId: 0x1209, productId: 0xc000, usagePage: 0xff00, usage: 0x10 }`
    以匹配普通模式设备。
- 行为注意：修改 `fast_config` 后需**重启**才会重新枚举出 Vendor 接口；关闭后要等重启才移除。
  首次开启建议先进配置模式 Web UI 勾选保存，重启后即常驻普通模式可直连。

## 已添加功能：MIRROR_MOUSE_MSG（跨机绝对鼠标注入 / "mirror mouse"）

- 目的：让一端（如跑 deskhop-mirror 的电脑）通过自定义 HID 下发绝对鼠标坐标，控制**另一端**电脑的鼠标；
  B 收到后复用现有绝对鼠标输出逻辑（queue_mouse_report → tud_mouse_report，ABSOLUTE）。A↔B 对称。
- 新增包类型 `MIRROR_MOUSE_MSG = 26`（`src/include/protocol.h`），handler 在 `handlers.c`
  `handle_mirror_mouse_msg`，并注册进 `uart.c` 的 `uart_handler[]`，且加入 `utils.c`
  `validate_packet` 白名单（因此需 Vendor HID 暴露：配置模式或 `fast_config` 开启）。
- 包数据布局（PACKET_DATA_LENGTH = 8 字节）：
  - `[0]` target 板：`OUTPUT_A=0` / `OUTPUT_B=1`（目标板，即要被控制的电脑那一侧）
  - `[1]` buttons
  - `[2..3]` x（int16 LE，绝对坐标，0..MAX_SCREEN_COORD=32767）
  - `[4..5]` y（int16 LE，绝对坐标）
  - `[6]` wheel
  - `[7]` 保留
- 收包板逻辑：若 `target == 本板 board_role` → 本地应用（设置 pointer_x/y、mouse_buttons，
  queue_mouse_report 输出绝对报告）；否则 `queue_packet(data, MIRROR_MOUSE_MSG, ...)` 原样转发 UART 给另一板，
  另一板收到后 `target` 命中即本地应用。这样不必在包里区分“谁转发”，自动对称。
- **Host（deskhop-mirror）发送格式**（复用 Vendor HID / WebHID 通道，reportId=6，12 字节 raw packet）：
  `[0xAA,0x55, 26, target, buttons, xL,xH, yL,yH, wheel, reserved, checksum]`
  - checksum = 对 data 8 字节做 XOR（见 `utils.c::calc_checksum` / `write_raw_packet`）。
  - 即与 WebHID 配置包同构（参考 `webconfig/templates/script.js` 的 `makeReport`）。
  - 必须在 Vendor HID 接口存在时才能发（配置模式，或普通模式且 `fast_config=1`）。

## 其它提示

- 安全模型（原作者刻意设计）：普通模式下不暴露 Vendor 接口；`fast_config` 是显式授权开关，默认开
  （本地 fork 改动：`defaults.c` 中 `.fast_config = 1`，上游原为 0/关闭，注意与上游合并时保留）。
- `validate_packet` 白名单：`FLASH_LED/GET_VAL/GET_ALL_VALS/SET_VAL/WIPE_CONFIG/SAVE_CONFIG/REBOOT/PROXY`。
- 调试构建 `DH_DEBUG` 会多一个 CDC 接口（接口号 +1，描述符长度要同步加 `TUD_CDC_DESC_LEN`），
  新增描述符时务必同时处理 `#ifdef DH_DEBUG` 分支。
- `DH_DEBUG_CDC_FLASH=ON` 时可用 `echo flash > /dev/ttyACMx` 触发 BOOTSEL。
