//! YUYV 标量解码（BT.601 有限范围），同时是 SIMD 路径的标量回退。

/// 标量 YUYV → Color32 直接解码，跳过中间 RGB 缓冲。
///
/// 数据布局：YUYV 为 4:2:2 采样，每 4 字节组成一个宏像素覆盖 2 个像素，
/// 格式为 `[Y0, U, Y1, V]`：两个 Y 各属于一个像素，U/V 由两个像素共享。
///
/// 转换公式（BT.601 有限范围，整数实现，系数缩放到 /256）：
///   R = ((Y - 16) * 298 + (V - 128) * 409 + 128) >> 8
///   G = ((Y - 16) * 298 - (U - 128) * 100 - (V - 128) * 208 + 128) >> 8
///   B = ((Y - 16) * 298 + (U - 128) * 516 + 128) >> 8
#[inline]
pub fn decode_yuyv_to_color32_scalar(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    let pixel_count = width * height;
    if pixels.len() < pixel_count {
        return;
    }

    let mut src_idx = 0;
    let mut dst_idx = 0;

    while dst_idx + 4 <= pixel_count && src_idx + 8 <= src.len() {
        let y0 = src[src_idx] as i32;
        let u = src[src_idx + 1] as i32;
        let y1 = src[src_idx + 2] as i32;
        let v = src[src_idx + 3] as i32;
        let y2 = src[src_idx + 4] as i32;
        let u2 = src[src_idx + 5] as i32;
        let y3 = src[src_idx + 6] as i32;
        let v2 = src[src_idx + 7] as i32;
        src_idx += 8;

        let c298_0 = (y0 - 16) * 298;
        let d0 = u - 128;
        let e0 = v - 128;
        let c298_1 = (y1 - 16) * 298;
        let c298_2 = (y2 - 16) * 298;
        let d2 = u2 - 128;
        let e2 = v2 - 128;
        let c298_3 = (y3 - 16) * 298;

        let r0 = ((c298_0 + 409 * e0 + 128) >> 8).clamp(0, 255) as u32;
        let g0 = ((c298_0 - 100 * d0 - 208 * e0 + 128) >> 8).clamp(0, 255) as u32;
        let b0 = ((c298_0 + 516 * d0 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgb(r0 as u8, g0 as u8, b0 as u8);
        dst_idx += 1;

        let r1 = ((c298_1 + 409 * e0 + 128) >> 8).clamp(0, 255) as u32;
        let g1 = ((c298_1 - 100 * d0 - 208 * e0 + 128) >> 8).clamp(0, 255) as u32;
        let b1 = ((c298_1 + 516 * d0 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgb(r1 as u8, g1 as u8, b1 as u8);
        dst_idx += 1;

        let r2 = ((c298_2 + 409 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let g2 = ((c298_2 - 100 * d2 - 208 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let b2 = ((c298_2 + 516 * d2 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgb(r2 as u8, g2 as u8, b2 as u8);
        dst_idx += 1;

        let r3 = ((c298_3 + 409 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let g3 = ((c298_3 - 100 * d2 - 208 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let b3 = ((c298_3 + 516 * d2 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgb(r3 as u8, g3 as u8, b3 as u8);
        dst_idx += 1;
    }

    decode_yuyv_tail(src, pixels, &mut src_idx, &mut dst_idx, pixel_count);
}

/// 奇数宽度/剩余字节的标量收尾，scalar 与 SIMD 主循环共用。
pub fn decode_yuyv_tail(
    src: &[u8],
    pixels: &mut [egui::Color32],
    src_idx: &mut usize,
    dst_idx: &mut usize,
    pixel_count: usize,
) {
    while *dst_idx < pixel_count && *src_idx + 4 <= src.len() {
        let y0 = src[*src_idx] as i32;
        let u = src[*src_idx + 1] as i32;
        let y1 = src[*src_idx + 2] as i32;
        let v = src[*src_idx + 3] as i32;
        *src_idx += 4;

        let c298 = (y0 - 16) * 298;
        let d = u - 128;
        let e = v - 128;

        let r = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
        let g = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
        let b = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
        pixels[*dst_idx] = egui::Color32::from_rgb(r as u8, g as u8, b as u8);
        *dst_idx += 1;

        if *dst_idx >= pixel_count {
            break;
        }

        let c2982 = (y1 - 16) * 298;
        let r2 = ((c2982 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
        let g2 = ((c2982 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
        let b2 = ((c2982 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
        pixels[*dst_idx] = egui::Color32::from_rgb(r2 as u8, g2 as u8, b2 as u8);
        *dst_idx += 1;
    }
}
