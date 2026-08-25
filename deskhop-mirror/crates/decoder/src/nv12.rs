//! NV12 → Color32 标量解码（BT.601 有限范围，与 nokhwa `yuyv444_to_rgb` 同公式）。
//!
//! 数据布局（紧密排列）：`[Y 平面 w*h | UV 平面 w*h/2]`。
//! UV 平面每行 w 字节（每宏像素 2 字节 [U, V]），行 r 的宏像素行号 r/2：
//!   U = uv[(r/2) * w + (x & !1)]，V = U + 1。

#[inline]
pub fn decode_nv12_to_color32_scalar(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    let w = width;
    let h = height;
    let pixel_count = w * h;
    if pixels.len() < pixel_count {
        return;
    }
    let y_section = w * h;
    let mut dst_idx = 0;
    for r in 0..h {
        let y_row = r * w;
        let uv_row = y_section + (r / 2) * w;
        for x in 0..w {
            let y = src[y_row + x] as i32;
            let uv = uv_row + (x & !1);
            let u = src[uv] as i32;
            let v = src[uv + 1] as i32;
            pixels[dst_idx] = yuv_pixel(y, u, v);
            dst_idx += 1;
        }
    }
}

/// BT.601 有限范围单像素转换，标量与 SIMD 行尾共用。
#[inline]
pub fn yuv_pixel(y: i32, u: i32, v: i32) -> egui::Color32 {
    let c298 = (y - 16) * 298;
    let d = u - 128;
    let e = v - 128;
    let r = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
    let g = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
    let b = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
    egui::Color32::from_rgb(r as u8, g as u8, b as u8)
}
