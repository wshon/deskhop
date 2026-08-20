//! RGB/BGR → Color32 打包：AVX2 快速路径（128 位 shuffle 每 4 像素 + alpha 常数），
//! 无 AVX2 时回退标量（lib.rs::rgb_to_color32 / bgr_to_color32）。

use super::{bgr_to_color32, rgb_to_color32};

#[inline]
pub fn rgb_to_color32_simd(rgb: &[u8], dst: &mut [egui::Color32]) {
    let n = dst.len();
    if rgb.len() < n * 3 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            rgb_to_color32_avx2(rgb, dst, false);
            return;
        }
    }
    rgb_to_color32(rgb, dst);
}

#[inline]
pub fn bgr_to_color32_simd(bgr: &[u8], dst: &mut [egui::Color32]) {
    let n = dst.len();
    if bgr.len() < n * 3 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            bgr_to_color32_avx2(bgr, dst);
            return;
        }
    }
    bgr_to_color32(bgr, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgb_to_color32_avx2(src: &[u8], dst: &mut [egui::Color32], swap_rb: bool) {
    use std::arch::x86_64::*;

    let n = dst.len();
    let dst_bytes = bytemuck::cast_slice_mut::<egui::Color32, u8>(dst);

    // RGB→RGBA：dst 字节 i*4..i*4+3 ← src i*3..i*3+2，alpha 由 alpha_mask OR 补 0xFF。
    let rgb_shuf = _mm_set_epi8(
        -1i8, 11i8, 10i8, 9i8, -1i8, 8i8, 7i8, 6i8, -1i8, 5i8, 4i8, 3i8, -1i8, 2i8, 1i8, 0i8,
    );
    // BGR→RGBA：R/B 交换。
    let bgr_shuf = _mm_set_epi8(
        -1i8, 9i8, 10i8, 11i8, -1i8, 6i8, 7i8, 8i8, -1i8, 3i8, 4i8, 5i8, -1i8, 0i8, 1i8, 2i8,
    );
    let alpha_mask = _mm_set_epi8(
        -1i8, 0, 0, 0, -1i8, 0, 0, 0, -1i8, 0, 0, 0, -1i8, 0, 0, 0,
    );
    let shuf = if swap_rb { bgr_shuf } else { rgb_shuf };

    let mut src_idx = 0;
    let mut dst_idx = 0;
    // 每轮 8 像素：24 字节数据 + 8 字节前瞻，128 位 shuffle 展开两组。
    while src_idx + 32 <= src.len() && dst_idx + 8 <= n {
        let chunk = _mm_loadu_si128(src.as_ptr().add(src_idx) as *const __m128i);
        let out0 = _mm_or_si128(_mm_shuffle_epi8(chunk, shuf), alpha_mask);
        _mm_storeu_si128(dst_bytes.as_mut_ptr().add(dst_idx * 4) as *mut __m128i, out0);

        let chunk = _mm_loadu_si128(src.as_ptr().add(src_idx + 12) as *const __m128i);
        let out1 = _mm_or_si128(_mm_shuffle_epi8(chunk, shuf), alpha_mask);
        _mm_storeu_si128(
            dst_bytes.as_mut_ptr().add(dst_idx * 4 + 16) as *mut __m128i,
            out1,
        );

        src_idx += 24;
        dst_idx += 8;
    }

    for i in dst_idx..n {
        let s = i * 3;
        if swap_rb {
            dst_bytes[i * 4] = src[s + 2];
            dst_bytes[i * 4 + 1] = src[s + 1];
            dst_bytes[i * 4 + 2] = src[s];
        } else {
            dst_bytes[i * 4] = src[s];
            dst_bytes[i * 4 + 1] = src[s + 1];
            dst_bytes[i * 4 + 2] = src[s + 2];
        }
        dst_bytes[i * 4 + 3] = 255;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bgr_to_color32_avx2(src: &[u8], dst: &mut [egui::Color32]) {
    rgb_to_color32_avx2(src, dst, true)
}
