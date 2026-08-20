//! NV12 → Color32 解码（BT.601 有限范围，与 nokhwa `yuyv444_to_rgb` 同公式）。
//!
//! 数据布局（紧密排列）：`[Y 平面 w*h | UV 平面 w*h/2]`。
//! UV 平面每行 w 字节（每宏像素 2 字节 [U, V]），行 r 的宏像素行号 r/2：
//!   U = uv[(r/2) * w + (x & !1)]，V = U + 1。

#[inline]
pub fn decode_nv12_to_color32_simd(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    let pixel_count = width * height;
    if pixels.len() < pixel_count {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            decode_nv12_to_color32_avx2(src, pixels, width, height);
            return;
        }
    }
    decode_nv12_to_color32_scalar(src, pixels, width, height);
}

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

#[inline]
fn yuv_pixel(y: i32, u: i32, v: i32) -> egui::Color32 {
    let c298 = (y - 16) * 298;
    let d = u - 128;
    let e = v - 128;
    let r = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
    let g = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
    let b = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
    egui::Color32::from_rgb(r as u8, g as u8, b as u8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_nv12_to_color32_avx2(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    use std::arch::x86_64::*;

    let w = width;
    let h = height;
    let pixel_count = w * h;
    if pixels.len() < pixel_count {
        return;
    }
    let y_section = w * h;

    // Y 平面 1 字节/像素（不同于 YUYV 的 2 字节/像素），取连续 8 字节。
    let y_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        7i8, 6i8, 5i8, 4i8, 3i8, 2i8, 1i8, 0i8,
    );
    let u_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        -128i8, -128i8, -128i8, -128i8, 6i8, 4i8, 2i8, 0i8,
    );
    let v_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        -128i8, -128i8, -128i8, -128i8, 7i8, 5i8, 3i8, 1i8,
    );
    let uv_perm = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    let c16 = _mm256_set1_epi32(16);
    let c128 = _mm256_set1_epi32(128);
    let c298 = _mm256_set1_epi32(298);
    let c409 = _mm256_set1_epi32(409);
    let c100 = _mm256_set1_epi32(100);
    let c208 = _mm256_set1_epi32(208);
    let c516 = _mm256_set1_epi32(516);
    let czero = _mm256_setzero_si256();
    let c255 = _mm256_set1_epi32(255);

    let mut dst_idx = 0;
    for r in 0..h {
        let y_row = r * w;
        let uv_row = y_section + (r / 2) * w;
        let mut x = 0;
        while x + 8 <= w && y_row + x + 16 <= src.len() && uv_row + x + 8 <= src.len() {
            let y_chunk = _mm_loadu_si128(src.as_ptr().add(y_row + x) as *const __m128i);
            let uv_chunk = _mm_loadl_epi64(src.as_ptr().add(uv_row + x) as *const __m128i);

            let y_shufed = _mm_shuffle_epi8(y_chunk, y_shuf);
            let u_shufed = _mm_shuffle_epi8(uv_chunk, u_shuf);
            let v_shufed = _mm_shuffle_epi8(uv_chunk, v_shuf);

            let y32 = _mm256_cvtepu8_epi32(y_shufed);
            let u32 = _mm256_permutevar8x32_epi32(_mm256_cvtepu8_epi32(u_shufed), uv_perm);
            let v32 = _mm256_permutevar8x32_epi32(_mm256_cvtepu8_epi32(v_shufed), uv_perm);

            let y_sub = _mm256_sub_epi32(y32, c16);
            let d = _mm256_sub_epi32(u32, c128);
            let e = _mm256_sub_epi32(v32, c128);

            let c298_v = _mm256_mullo_epi32(y_sub, c298);

            let r_c = _mm256_srai_epi32(
                _mm256_add_epi32(_mm256_add_epi32(c298_v, _mm256_mullo_epi32(e, c409)), c128),
                8,
            );
            let g = _mm256_srai_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_sub_epi32(c298_v, _mm256_mullo_epi32(d, c100)),
                        _mm256_mullo_epi32(e, c208),
                    ),
                    c128,
                ),
                8,
            );
            let b = _mm256_srai_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(d, c516),
                    _mm256_add_epi32(c298_v, c128),
                ),
                8,
            );

            let r_c = _mm256_min_epi32(_mm256_max_epi32(r_c, czero), c255);
            let g_c = _mm256_min_epi32(_mm256_max_epi32(g, czero), c255);
            let b_c = _mm256_min_epi32(_mm256_max_epi32(b, czero), c255);

            let dst_ptr = pixels.as_mut_ptr().add(dst_idx);

            let r_lo = _mm256_castsi256_si128(r_c);
            let g_lo = _mm256_castsi256_si128(g_c);
            let b_lo = _mm256_castsi256_si128(b_c);
            *dst_ptr.add(0) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_lo, 0) as u8, _mm_extract_epi32(g_lo, 0) as u8,
                _mm_extract_epi32(b_lo, 0) as u8);
            *dst_ptr.add(1) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_lo, 1) as u8, _mm_extract_epi32(g_lo, 1) as u8,
                _mm_extract_epi32(b_lo, 1) as u8);
            *dst_ptr.add(2) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_lo, 2) as u8, _mm_extract_epi32(g_lo, 2) as u8,
                _mm_extract_epi32(b_lo, 2) as u8);
            *dst_ptr.add(3) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_lo, 3) as u8, _mm_extract_epi32(g_lo, 3) as u8,
                _mm_extract_epi32(b_lo, 3) as u8);

            let r_hi = _mm256_extracti128_si256(r_c, 1);
            let g_hi = _mm256_extracti128_si256(g_c, 1);
            let b_hi = _mm256_extracti128_si256(b_c, 1);
            *dst_ptr.add(4) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_hi, 0) as u8, _mm_extract_epi32(g_hi, 0) as u8,
                _mm_extract_epi32(b_hi, 0) as u8);
            *dst_ptr.add(5) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_hi, 1) as u8, _mm_extract_epi32(g_hi, 1) as u8,
                _mm_extract_epi32(b_hi, 1) as u8);
            *dst_ptr.add(6) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_hi, 2) as u8, _mm_extract_epi32(g_hi, 2) as u8,
                _mm_extract_epi32(b_hi, 2) as u8);
            *dst_ptr.add(7) = egui::Color32::from_rgb(
                _mm_extract_epi32(r_hi, 3) as u8, _mm_extract_epi32(g_hi, 3) as u8,
                _mm_extract_epi32(b_hi, 3) as u8);

            dst_idx += 8;
            x += 8;
        }
        while x < w {
            let uv = uv_row + (x & !1);
            let y = src[y_row + x] as i32;
            let u = src[uv] as i32;
            let v = src[uv + 1] as i32;
            pixels[dst_idx] = yuv_pixel(y, u, v);
            dst_idx += 1;
            x += 1;
        }
    }
    debug_assert_eq!(dst_idx, pixel_count);
}
