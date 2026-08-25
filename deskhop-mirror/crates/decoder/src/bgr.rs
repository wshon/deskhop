//! RAWBGR → Color32 标量打包（3 字节 BGR → 4 字节 RGBA，R/B 交换，alpha=255）。

pub fn bgr_to_color32(bgr: &[u8], dst: &mut [egui::Color32]) {
    let n = dst.len();
    debug_assert!(bgr.len() >= n * 3);
    let dst_bytes = bytemuck::cast_slice_mut::<egui::Color32, u8>(dst);
    for i in 0..n {
        dst_bytes[i * 4] = bgr[i * 3 + 2];
        dst_bytes[i * 4 + 1] = bgr[i * 3 + 1];
        dst_bytes[i * 4 + 2] = bgr[i * 3];
        dst_bytes[i * 4 + 3] = 255;
    }
}
