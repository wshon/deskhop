# 波特率自适应协商协议需求文档

## 1. 目标

实现两块 DeskHop 板子（A 和 B）之间的串口波特率自动协商机制，从最高波特率开始逐级尝试，找到双方都能稳定通信的最高波特率。

## 2. 设计原则

- **协商通道**：所有协商消息均通过 115200 低速波特率发送，保证可靠通信
- **从高到低**：从最高波特率开始尝试，逐级降低，找到第一个可用的最高波特率
- **双向握手**：低速发送探测消息 → 对方确认 → 双方同时切换到高速 → 高速验证确认
- **超时回退**：每个波特率有独立超时窗口，超时则回退到 115200 尝试下一个
- **重启检测**：通过心跳超时检测对方板子重启，自动回退到 115200 重新协商
- **向后兼容**：旧固件不会响应协商消息，超时后回退到默认高速波特率

## 3. 波特率候选表

从高到低排列，协商时依次尝试：

| 索引 | 波特率      | 说明           |
|------|------------|----------------|
| 0    | 3686400    | 最高速率       |
| 1    | 2304000    | 次高速率       |
| 2    | 1000000    | 常用速率       |
| 3    | 921600     | 常用速率       |
| 4    | 460800     | 中等速率       |
| 5    | 230400     | 较低速率       |

## 4. 协议消息格式

使用 `BAUD_RATE_NEGOTIATE_MSG` (type=26)，数据字段编码如下：

```
data[0]   : 命令类型
data[1-4] : 候选波特率 (uint32_t, little-endian)
data[5-7] : 保留
```

### 命令类型

| 值   | 名称          | 方向             | 说明                                    |
|------|--------------|-----------------|-----------------------------------------|
| 0x01 | PROBE        | A → B (115200)  | 探测消息，携带候选波特率                    |
| 0x02 | PROBE_ACK    | B → A (115200)  | 确认收到探测，准备切换                     |
| 0x03 | CONFIRM      | A → B (candidate) | 高速验证消息，确认切换成功                  |
| 0x04 | CONFIRM_ACK  | B → A (candidate) | 高速验证确认，协商完成                     |
| 0x05 | FALLBACK     | A → B (115200)  | 通知回退到旧固件默认波特率                   |

## 5. 协商状态机

### 5.1 Board A（发起方）状态机

```
INIT → 等待 100ms → SEND_PROBE → WAIT_PROBE_ACK ──(收到)──→ SWITCH → SEND_CONFIRM → WAIT_CONFIRM_ACK ──(收到)──→ DONE
                          ↑              ↑                          ↑                      ↑
                          |         (timeout: 50ms)           (timeout: 50ms)              |
                          |              |                          |                      |
                          |              ↓                          ↓                      ↓
                          |         RESEND_SAME_PROBE    SWITCH_BACK_TO_115200    SWITCH_BACK_TO_115200
                          |              ↑                     + NEXT_RATE              + NEXT_RATE
                          |              |                          |                      |
                          |              └──────────────────────────┘                      |
                          |                                                                |
                          └────────────────────────────────────────────────────────────────┘
                                                                  
                          ALL_RATES_EXHAUSTED → FALLBACK (3686400)
                          TOTAL_TIMEOUT (2s)  → FALLBACK (3686400)
```

**关键设计原则：**

- **PROBE 超时不推进索引**：PROBE 超时只说明对方还没就绪（可能还在启动），不代表当前波特率不行。重发同一个 PROBE，等待总超时。
- **CONFIRM_ACK 超时才推进索引**：高速验证失败说明该波特率确实不行，切换到下一个候选波特率。

**详细步骤：**

1. **INIT**: 初始化状态，设置 `candidate_index = 0`，等待 `INIT_DELAY_MS` (100ms) 让对方板子就绪
2. **SEND_PROBE**: 以 115200 发送 PROBE (candidate_rate = table[index])
3. **WAIT_PROBE_ACK**: 等待 `PROBE_STEP_TIMEOUT_MS` (50ms)
   - 收到 PROBE_ACK → 切换到候选波特率，发送 CONFIRM，进入 WAIT_CONFIRM_ACK
   - 超时 → **重发同一个 PROBE**（不推进索引）
4. **WAIT_CONFIRM_ACK**: 等待 `PROBE_STEP_TIMEOUT_MS` (50ms)
   - 收到 CONFIRM_ACK → DONE（协商完成）
   - 超时 → 回退到 115200，**推进索引** (`candidate_index++`)，回到 SEND_PROBE
5. **TOTAL_TIMEOUT**: 如果 `current_time - negotiation_start_time > 2s`，直接回退到 `SERIAL_BAUDRATE_FALLBACK` (3686400)
6. **DONE**: 协商完成，设置 `baud_negotiation_complete = true`

### 5.2 Board B（响应方）状态机

```
WAIT_PROBE → 收到 PROBE → SEND_PROBE_ACK → SWITCH → WAIT_CONFIRM → 收到 CONFIRM → SEND_CONFIRM_ACK → DONE
                ↑                                          ↑                                        |
                |             (timeout: 50ms)              |                                        |
                |                  |                       |                                        ↓
                |                  ↓                       |                                  SWITCH_BACK_TO_115200
                |         (无需处理，等待下次 PROBE)          |                                        |
                |                                          ↓                                        ↓
                └────────────────────────────────── SWITCH_BACK_TO_115200 ←────────────────────────────┘
```

**详细步骤：**

1. **WAIT_PROBE**: 等待 PROBE 消息（以 115200 接收）
2. **收到 PROBE**: 记录候选波特率，发送 PROBE_ACK（以 115200），切换到候选波特率
3. **WAIT_CONFIRM**: 等待 `PROBE_STEP_TIMEOUT_MS` (50ms)
   - 收到 CONFIRM → 发送 CONFIRM_ACK → DONE
   - 超时 → 回退到 115200，回到 WAIT_PROBE
4. **收到 FALLBACK**: 直接切换到 `SERIAL_BAUDRATE_FALLBACK` (3686400)

## 6. 重启检测与重协商

### 6.1 心跳超时检测

- 每次收到心跳消息时记录 `last_heartbeat_time`
- `baud_rate_negotiate_task` 定期检查心跳超时
- 如果 `current_time - last_heartbeat_time > RECONNECT_TIMEOUT_MS`，认为对方板子重启

### 6.2 重协商流程

1. 检测到心跳超时
2. 回退到 115200 波特率
3. 重置协商状态：`baud_negotiation_complete = false`, `candidate_index = 0`
4. 重新启动协商（Board A 发送 PROBE）

## 7. 时间参数

| 参数                              | 值     | 说明                           |
|----------------------------------|--------|-------------------------------|
| SERIAL_BAUDRATE_INITIAL          | 115200 | 协商通道波特率                    |
| SERIAL_BAUDRATE_FALLBACK         | 3686400| 旧固件兼容默认波特率               |
| BAUD_RATE_INIT_DELAY_MS          | 100    | 协商开始前等待对方就绪              |
| BAUD_RATE_PROBE_STEP_TIMEOUT_MS  | 50     | 每个波特率探测步骤超时              |
| BAUD_RATE_TOTAL_TIMEOUT_MS       | 2000   | 整个协商过程总超时                 |
| SERIAL_HEARTBEAT_TIMEOUT_MS      | 3000   | 心跳超时，触发重协商                |

## 8. 状态字段（device_t）

```c
/* Baud rate negotiation */
bool    baud_negotiation_complete;    // 协商是否完成
uint8_t baud_negotiation_state;       // 状态机: 0=IDLE, 1=PROBE_SENT, 2=WAITING_CONFIRM
uint8_t baud_rate_table_index;        // 当前尝试的波特率索引
uint32_t local_max_baudrate;          // 本板支持的最高波特率
uint32_t negotiated_baudrate;         // 协商后的波特率
uint32_t pending_baudrate;            // Core0 待应用的波特率
uint32_t candidate_baudrate;          // 当前探测的候选波特率
uint64_t negotiation_start_time;      // 协商开始时间
uint64_t last_probe_time;             // 上次探测发送/接收时间（用于步骤超时）
uint64_t last_heartbeat_time;         // 最后收到心跳的时间
```

## 9. 线程安全

- `baud_rate_negotiate_task` 运行在 Core1，处理状态机逻辑
- `apply_baud_rate_task` 运行在 Core0，等待 TX 队列排空后应用波特率切换
- 所有状态字段通过 `pending_baudrate` 在 Core0 和 Core1 之间同步
- 消息处理（handle_baud_rate_negotiate_msg）运行在 Core1，设置 `pending_baudrate`

## 10. 向后兼容

旧固件始终以 3686400 固定波特率运行，不理解 `BAUD_RATE_NEGOTIATE_MSG`。

### 场景分析

**场景 1：新固件板 A 与旧固件板 B**

1. 板 A（新）以 115200 启动，板 B（旧）以 3686400 运行
2. 板 A 在 115200 发送 PROBE，板 B 在 3686400 上无法接收
3. 板 A 每 50ms 重发 PROBE，持续等待（不推进波特率索引）
4. 2 秒总超时后，板 A 回退到 `SERIAL_BAUDRATE_FALLBACK` (3686400)
5. 板 A 切换到 3686400，与板 B 波特率一致，恢复通信

**场景 2：新固件板 A 和板 B，B 启动较慢**

1. 两者都是新固件，板 A 先启动，板 B 延迟上电
2. 板 A 在 115200 发送 PROBE，板 B 还没上电，无法响应
3. 板 A 持续重发 PROBE（不推进索引），等待板 B 就绪
4. 板 B 上电后在 115200 收到 PROBE，发送 PROBE_ACK
5. 双方完成握手，协商到最高可用波特率

**关键点：**
- PROBE 超时不推进索引：区分"对方还没启动"和"波特率不兼容"
- 只有高速验证（CONFIRM_ACK）失败才推进到下一个波特率
- 2 秒总超时保证：新旧固件混合场景不会卡死
- 回退波特率 (3686400) 与旧固件默认值一致
