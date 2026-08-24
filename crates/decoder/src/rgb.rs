//! RAWRGB → Color32 标量打包（3 字节 RGB → 4 字节 RGBA，alpha=255）。

pub fn rgb_to_color32(rgb: &[u8], dst: &mut [egui::Color32]) {
    let n = dst.len();
    debug_assert!(rgb.len() >= n * 3);
    let dst_bytes = bytemuck::cast_slice_mut::<egui::Color32, u8>(dst);
    for i in 0..n {
        dst_bytes[i * 4] = rgb[i * 3];
        dst_bytes[i * 4 + 1] = rgb[i * 3 + 1];
        dst_bytes[i * 4 + 2] = rgb[i * 3 + 2];
        dst_bytes[i * 4 + 3] = 255;
    }
}
