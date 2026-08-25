//! MJPEG → RGB 解码：默认 zune-jpeg（SIMD 友好、零额外拷贝），
//! Nokhwa 实现（mozjpeg）仅作对照。异常流用 catch_unwind 兜底。

pub fn decode_jpeg_to_rgb(
    jpeg: &[u8],
    width: u32,
    height: u32,
    use_nokhwa: bool,
) -> Result<Vec<u8>, String> {
    if use_nokhwa {
        nokhwa::Buffer::new(
            nokhwa::utils::Resolution::new(width, height),
            jpeg,
            nokhwa::utils::FrameFormat::MJPEG,
        )
        .decode_image::<nokhwa::pixel_format::RgbFormat>()
        .map(|img| img.to_vec())
        .map_err(|e| e.to_string())
    } else {
        std::panic::catch_unwind(|| {
            let mut dec = zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(jpeg));
            dec.decode()
        })
        .unwrap_or_else(|_| Err(zune_jpeg::errors::DecodeErrors::FormatStatic("decoder panicked")))
        .map_err(|e| e.to_string())
    }
}
