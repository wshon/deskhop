#[cfg(not(target_arch = "x86_64"))]
use super::scalar::decode_yuyv_to_color32_scalar;

#[inline]
pub fn decode_yuyv_to_color32_simd(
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
        decode_yuyv_to_color32_avx2(src, pixels, width, height);
    }

    #[cfg(not(target_arch = "x86_64"))]
    decode_yuyv_to_color32_scalar(src, pixels, width, height);
}

/// AVX2 解码：每迭代 16 字节 YUYV（4 个宏像素 = 8 个像素），直接输出 8 个 Color32。
/// 使用 256-bit AVX2 做 YUV→RGB 算术（8 像素并行），然后拆成两个 128-bit 半区，
/// 每个半区 4 像素用标量方式打包 RGBA 写入。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_yuyv_to_color32_avx2(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    use std::arch::x86_64::*;

    let pixel_count = width * height;
    let mut src_idx = 0;
    let mut dst_idx = 0;

    let y_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        14i8, 12i8, 10i8, 8i8, 6i8, 4i8, 2i8, 0i8,
    );
    let u_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        -128i8, -128i8, -128i8, -128i8, 13i8, 9i8, 5i8, 1i8,
    );
    let v_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        -128i8, -128i8, -128i8, -128i8, 15i8, 11i8, 7i8, 3i8,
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

    while dst_idx + 8 <= pixel_count && src_idx + 16 <= src.len() {
        let chunk = _mm_loadu_si128(src.as_ptr().add(src_idx) as *const __m128i);
        src_idx += 16;

        let y_shufed = _mm_shuffle_epi8(chunk, y_shuf);
        let u_shufed = _mm_shuffle_epi8(chunk, u_shuf);
        let v_shufed = _mm_shuffle_epi8(chunk, v_shuf);

        let y32 = _mm256_cvtepu8_epi32(y_shufed);
        let u32 = _mm256_permutevar8x32_epi32(_mm256_cvtepu8_epi32(u_shufed), uv_perm);
        let v32 = _mm256_permutevar8x32_epi32(_mm256_cvtepu8_epi32(v_shufed), uv_perm);

        let y_sub = _mm256_sub_epi32(y32, c16);
        let d = _mm256_sub_epi32(u32, c128);
        let e = _mm256_sub_epi32(v32, c128);

        let c298_v = _mm256_mullo_epi32(y_sub, c298);

        let r = _mm256_srai_epi32(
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

        let r_c = _mm256_min_epi32(_mm256_max_epi32(r, czero), c255);
        let g_c = _mm256_min_epi32(_mm256_max_epi32(g, czero), c255);
        let b_c = _mm256_min_epi32(_mm256_max_epi32(b, czero), c255);

        let dst_ptr = pixels.as_mut_ptr().add(dst_idx);

        let r_lo = _mm256_castsi256_si128(r_c);
        let g_lo = _mm256_castsi256_si128(g_c);
        let b_lo = _mm256_castsi256_si128(b_c);
        *dst_ptr.add(0) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_lo, 0) as u8, _mm_extract_epi32(g_lo, 0) as u8,
            _mm_extract_epi32(b_lo, 0) as u8, 255);
        *dst_ptr.add(1) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_lo, 1) as u8, _mm_extract_epi32(g_lo, 1) as u8,
            _mm_extract_epi32(b_lo, 1) as u8, 255);
        *dst_ptr.add(2) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_lo, 2) as u8, _mm_extract_epi32(g_lo, 2) as u8,
            _mm_extract_epi32(b_lo, 2) as u8, 255);
        *dst_ptr.add(3) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_lo, 3) as u8, _mm_extract_epi32(g_lo, 3) as u8,
            _mm_extract_epi32(b_lo, 3) as u8, 255);

        let r_hi = _mm256_extracti128_si256(r_c, 1);
        let g_hi = _mm256_extracti128_si256(g_c, 1);
        let b_hi = _mm256_extracti128_si256(b_c, 1);
        *dst_ptr.add(4) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_hi, 0) as u8, _mm_extract_epi32(g_hi, 0) as u8,
            _mm_extract_epi32(b_hi, 0) as u8, 255);
        *dst_ptr.add(5) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_hi, 1) as u8, _mm_extract_epi32(g_hi, 1) as u8,
            _mm_extract_epi32(b_hi, 1) as u8, 255);
        *dst_ptr.add(6) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_hi, 2) as u8, _mm_extract_epi32(g_hi, 2) as u8,
            _mm_extract_epi32(b_hi, 2) as u8, 255);
        *dst_ptr.add(7) = egui::Color32::from_rgba_premultiplied(
            _mm_extract_epi32(r_hi, 3) as u8, _mm_extract_epi32(g_hi, 3) as u8,
            _mm_extract_epi32(b_hi, 3) as u8, 255);

        dst_idx += 8;
    }

    while dst_idx < pixel_count && src_idx + 4 <= src.len() {
        let y0 = src[src_idx] as i32;
        let u = src[src_idx + 1] as i32;
        let y1 = src[src_idx + 2] as i32;
        let v = src[src_idx + 3] as i32;
        src_idx += 4;

        let c298 = (y0 - 16) * 298;
        let d = u - 128;
        let e = v - 128;

        let r = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
        let g = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
        let b = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgba_premultiplied(r as u8, g as u8, b as u8, 255);
        dst_idx += 1;

        if dst_idx >= pixel_count {
            break;
        }

        let c2982 = (y1 - 16) * 298;
        let r2 = ((c2982 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
        let g2 = ((c2982 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
        let b2 = ((c2982 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgba_premultiplied(r2 as u8, g2 as u8, b2 as u8, 255);
        dst_idx += 1;
    }

    if dst_idx < pixel_count {
        panic!(
            "YUYV decode incomplete: expected {} pixels, got {}",
            pixel_count, dst_idx
        );
    }
}
