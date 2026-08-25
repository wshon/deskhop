//! SIMD（AVX2）解码入口：运行时 `is_x86_feature_detected` 检测，
//! 无 AVX2 / 非 x86_64 自动回退对应格式的标量实现。

mod nv12;
mod pack;
mod yuyv;

#[inline]
pub fn decode_yuyv_to_color32_simd(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    if pixels.len() < width * height {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            yuyv::decode_yuyv_to_color32_avx2(src, pixels, width, height);
            return;
        }
    }
    crate::yuyv::decode_yuyv_to_color32_scalar(src, pixels, width, height);
}

#[inline]
pub fn decode_nv12_to_color32_simd(
    src: &[u8],
    pixels: &mut [egui::Color32],
    width: usize,
    height: usize,
) {
    if pixels.len() < width * height {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            nv12::decode_nv12_to_color32_avx2(src, pixels, width, height);
            return;
        }
    }
    crate::nv12::decode_nv12_to_color32_scalar(src, pixels, width, height);
}

#[inline]
pub fn rgb_to_color32_simd(rgb: &[u8], dst: &mut [egui::Color32]) {
    let n = dst.len();
    if rgb.len() < n * 3 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            pack::pack_to_color32_avx2(rgb, dst, false);
            return;
        }
    }
    crate::rgb::rgb_to_color32(rgb, dst);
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
            pack::pack_to_color32_avx2(bgr, dst, true);
            return;
        }
    }
    crate::bgr::bgr_to_color32(bgr, dst);
}
