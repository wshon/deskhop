/*
 * This file is part of DeskHop (https://github.com/hrvach/deskhop).
 * Copyright (c) 2025 Hrvoje Cavrak
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * See the file LICENSE for the full license text.
 */

#include "main.h"

void task_scheduler(device_t *state, task_t *task) {
    uint64_t current_time = time_us_64();

    if (current_time < task->next_run)
        return;

    task->next_run = current_time + task->frequency;
    task->exec(state);
}

/* ================================================== *
 * ==============  Watchdog Functions  ============== *
 * ================================================== */

void kick_watchdog_task(device_t *state) {
    /* Read the timer AFTER duplicating the core1 timestamp,
       so it doesn't get updated in the meantime. */
    uint64_t core1_last_loop_pass = state->core1_last_loop_pass;
    uint64_t current_time         = time_us_64();

    /* If a reboot is requested, we'll stop updating watchdog */
    if (state->reboot_requested)
        return;

    /* If core1 stops updating the timestamp, we'll stop kicking the watchog and reboot */
    if (current_time - core1_last_loop_pass < CORE1_HANG_TIMEOUT_US)
        watchdog_update();
}

/* ================================================== *
 * ===============  USB Device / Host  ============== *
 * ================================================== */

void usb_device_task(device_t *state) {
    tud_task();
}

void usb_host_task(device_t *state) {
    if (tuh_inited())
        tuh_task();
}

mouse_report_t *screensaver_pong(device_t *state) {
    static mouse_report_t report = {0};
    static int dx = 20, dy = 25;

    /* Check if we are bouncing off the walls and reverse direction in that case. */
    if (report.x + dx < MIN_SCREEN_COORD || report.x + dx > MAX_SCREEN_COORD)
        dx = -dx;

    if (report.y + dy < MIN_SCREEN_COORD || report.y + dy > MAX_SCREEN_COORD)
        dy = -dy;

    report.x += dx;
    report.y += dy;

    return &report;
}

mouse_report_t *screensaver_jitter(device_t *state) {
    static mouse_report_t report = {
        .y = JITTER_DISTANCE,
        .mode = RELATIVE,
    };
    report.y = -report.y;

    return &report;
}

/* Have something fun and entertaining when idle. */
void screensaver_task(device_t *state) {
    const uint32_t delays[] = {
        0,        /* DISABLED, unused index 0 */
        5000,     /* PONG, move mouse every 5 ms for a high framerate */
        10000000, /* JITTER, once every 10 sec is more than enough */
    };
    static int last_pointer_move = 0;
    screensaver_t *screensaver = &state->config.output[BOARD_ROLE].screensaver;
    uint64_t inactivity_period = time_us_64() - state->last_activity[BOARD_ROLE];

    /* If we're not enabled, nothing to do here. */
    if (screensaver->mode == DISABLED)
        return;

    /* System is still not idle for long enough to activate or screensaver mode is not supported */
    if (inactivity_period < screensaver->idle_time_us || screensaver->mode > MAX_SS_VAL)
        return;

    /* We exceeded the maximum permitted screensaver runtime */
    if (screensaver->max_time_us
        && inactivity_period > (screensaver->max_time_us + screensaver->idle_time_us))
        return;

    /* If we're the selected output and we can only run on inactive output, nothing to do here. */
    if (screensaver->only_if_inactive && CURRENT_BOARD_IS_ACTIVE_OUTPUT)
        return;

    /* We're active! Now check if it's time to move the cursor yet. */
    if (time_us_32() - last_pointer_move < delays[screensaver->mode])
        return;

    /* Return, if we're not connected or the host is suspended */
    if(!tud_ready()) {
        return;
    }

    mouse_report_t *report;
    switch (screensaver->mode) {
        case PONG:
            report = screensaver_pong(state);
            break;

        case JITTER:
            report = screensaver_jitter(state);
            break;

        default:
            return;
    }

    /* Move mouse pointer */
    queue_mouse_report(report, state);

    /* Update timer of the last pointer move */
    last_pointer_move = time_us_32();
}

/* Periodically emit heartbeat packets */
void heartbeat_output_task(device_t *state) {
    /* If firmware upgrade is in progress, don't touch flash_cs */
    if (state->fw.upgrade_in_progress)
        return;

    /* Wait for baud rate negotiation to complete before sending heartbeats */
    if (!state->baud_negotiation_complete)
        return;

    if (state->config_mode_active) {
        /* Leave config mode if timeout expired and user didn't click exit */
        if (time_us_64() > state->config_mode_timer)
            reboot();

        /* Keep notifying the user we're still in config mode */
        blink_led(state);
    }

#ifdef DH_DEBUG
    /* Holding the button invokes bootsel firmware upgrade */
    if (is_bootsel_pressed())
        reset_usb_boot(1 << PICO_DEFAULT_LED_PIN, 0);
#endif

    uart_packet_t packet = {
        .type = HEARTBEAT_MSG,
        .data16 = {
            [0] = state->_running_fw.version,
            [2] = state->active_output,
        },
    };

    queue_try_add(&global_state.uart_tx_queue, &packet);
}


/* Process other outgoing hid report messages. */
void process_hid_queue_task(device_t *state) {
    hid_generic_pkt_t packet;

    if (!queue_try_peek(&state->hid_queue_out, &packet))
        return;

    if (!tud_hid_n_ready(packet.instance))
        return;

    /* ... try sending it to the host, if it's successful */
    bool succeeded = tud_hid_n_report(packet.instance, packet.report_id, packet.data, packet.len);

    /* ... then we can remove it from the queue. Race conditions shouldn't happen [tm] */
    if (succeeded)
        queue_try_remove(&state->hid_queue_out, &packet);
}

/* Task that handles copying firmware from the other device to ours */
void firmware_upgrade_task(device_t *state) {
    if (!state->fw.upgrade_in_progress || !state->fw.byte_done)
        return;

    if (queue_is_full(&state->uart_tx_queue))
        return;

    /* End condition, when reached the process is completed. */
    if (state->fw.address > STAGING_IMAGE_SIZE) {
        state->fw.upgrade_in_progress = 0;
        state->fw.checksum = ~state->fw.checksum;

        /* Checksum mismatch, we wipe the stage 2 bootloader and rely on ROM recovery */
        if(calculate_firmware_crc32() != state->fw.checksum) {
            flash_range_erase((uint32_t)ADDR_FW_RUNNING - XIP_BASE, FLASH_SECTOR_SIZE);
            reset_usb_boot(1 << PICO_DEFAULT_LED_PIN, 0);
        }

        else {
            state->_running_fw = _firmware_metadata;
            global_state.reboot_requested = true;
        }
    }

    /* If we're on the last element of the current page, page is done - write it. */
    if (TU_U32_BYTE0(state->fw.address) == 0x00) {

        uint32_t page_start_addr = (state->fw.address - 1) & 0xFFFFFF00;
        write_flash_page((uint32_t)ADDR_FW_RUNNING + page_start_addr - XIP_BASE, state->page_buffer);
    }

    request_byte(state, state->fw.address);
}

void packet_receiver_task(device_t *state) {
    uint32_t current_pointer
        = (uint32_t)DMA_RX_BUFFER_SIZE - dma_channel_hw_addr(state->dma_rx_channel)->transfer_count;
    uint32_t delta = get_ptr_delta(current_pointer, state);

    /* If we don't have enough characters for a packet, skip loop and return immediately */
    while (delta >= RAW_PACKET_LENGTH) {
        if (is_start_of_packet(state)) {
            fetch_packet(state);
            process_packet(&state->in_packet, state);
            return;
        }

        /* No packet found, advance to next position and decrement delta */
        state->dma_ptr = NEXT_RING_IDX(state->dma_ptr);
        delta--;
    }
}

/* Handle baud rate negotiation timeout and fallback */
void baud_rate_negotiate_task(device_t *state) {
    uint64_t current_time = time_us_64();

    if (state->baud_negotiation_complete)
        return;

    /* === Total timeout: all rates failed, fall back to old firmware default === */
    if (current_time - state->negotiation_start_time > (BAUD_RATE_TOTAL_TIMEOUT_MS * 1000)) {
        state->pending_baudrate = SERIAL_BAUDRATE_FALLBACK;
        state->negotiated_baudrate = SERIAL_BAUDRATE_FALLBACK;
        state->baud_negotiation_complete = true;
        return;
    }

    if (state->board_role == OUTPUT_A) {
        /* Board A: initiator state machine */
        switch (state->baud_negotiation_state) {
            case 0: /* IDLE — wait for init delay then send first probe */
                if (current_time - state->negotiation_start_time < (BAUD_RATE_INIT_DELAY_MS * 1000))
                    return;
                state->candidate_baudrate = baud_rate_table[state->baud_rate_table_index];
                state->baud_negotiation_state = 1; /* PROBE_SENT */
                state->last_probe_time = current_time;
                send_baud_probe(state);
                break;

            case 1: /* PROBE_SENT — waiting for PROBE_ACK */
                if (current_time - state->last_probe_time < (BAUD_RATE_PROBE_STEP_TIMEOUT_MS * 1000))
                    return;
                /* Timeout: resend same PROBE (don't advance index —
                 * the other board may still be booting) */
                state->last_probe_time = current_time;
                send_baud_probe(state);
                break;

            case 2: /* WAITING_CONFIRM — sent CONFIRM, waiting for CONFIRM_ACK */
                if (current_time - state->last_probe_time < (BAUD_RATE_PROBE_STEP_TIMEOUT_MS * 1000))
                    return;
                /* Timeout: this rate worked at 115200 but not at high speed,
                 * try next rate */
                state->baud_rate_table_index++;
                if (state->baud_rate_table_index >= BAUD_RATE_TABLE_SIZE) {
                    state->pending_baudrate = SERIAL_BAUDRATE_FALLBACK;
                    state->negotiated_baudrate = SERIAL_BAUDRATE_FALLBACK;
                    state->baud_negotiation_complete = true;
                    return;
                }
                state->pending_baudrate = SERIAL_BAUDRATE_INITIAL;
                state->baud_negotiation_state = 0;
                break;
        }
    } else {
        /* Board B: responder state machine */
        if (state->baud_negotiation_state == 2) {
            /* WAITING_CONFIRM — timeout, switch back to 115200 */
            if (current_time - state->last_probe_time < (BAUD_RATE_PROBE_STEP_TIMEOUT_MS * 1000))
                return;
            state->pending_baudrate = SERIAL_BAUDRATE_INITIAL;
            state->baud_negotiation_state = 0;
        }
    }

    /* === Phase 2: Heartbeat timeout — detect board restart === */
    if (state->negotiated_baudrate == SERIAL_BAUDRATE_INITIAL)
        return;

    if (state->baud_negotiation_state != 0)
        return;

    if (current_time - state->last_heartbeat_time < (SERIAL_HEARTBEAT_TIMEOUT_MS * 1000))
        return;

    /* Heartbeat lost — drop back to initial baud rate and re-negotiate */
    state->pending_baudrate = SERIAL_BAUDRATE_INITIAL;
    state->negotiated_baudrate = SERIAL_BAUDRATE_INITIAL;
    state->baud_negotiation_complete = false;
    state->baud_negotiation_state = 0;
    state->baud_rate_table_index = 0;
    state->candidate_baudrate = baud_rate_table[0];
    state->negotiation_start_time = current_time;
    state->last_probe_time = current_time;
    /* Board A will send PROBE from state 0 after baud rate switch is applied */
}

/* Apply pending baud rate on Core0 after TX queue drains.
 * This must run on Core0 because TX DMA is driven by Core0. */
void apply_baud_rate_task(device_t *state) {
    if (state->pending_baudrate == 0)
        return;

    /* Wait for DMA TX to finish */
    if (dma_channel_is_busy(state->dma_tx_channel))
        return;

    /* Wait for TX software queue to drain */
    if (!queue_is_empty(&state->uart_tx_queue))
        return;

    /* All outgoing data sent — safe to switch baud rate */
    uart_set_baudrate(SERIAL_UART, state->pending_baudrate);
    state->pending_baudrate = 0;

    /* Initialize heartbeat timer so timeout doesn't fire immediately */
    state->last_heartbeat_time = time_us_64();

    /* Board A: after switching, send CONFIRM at the new rate */
    if (state->board_role == OUTPUT_A
        && !state->baud_negotiation_complete
        && state->baud_negotiation_state == 1) {
        uart_packet_t confirm = {
            .type = BAUD_RATE_NEGOTIATE_MSG,
        };
        confirm.data[0] = BAUD_RATE_CMD_CONFIRM;
        queue_try_add(&state->uart_tx_queue, &confirm);
        state->baud_negotiation_state = 2; /* WAITING_CONFIRM */
        state->last_probe_time = time_us_64();
    }
}
