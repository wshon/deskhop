use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use thiserror::Error;

use nokhwa::utils::{CameraIndex, RequestedFormat};
use nokhwa::Camera;

#[derive(Debug, Error)]
pub enum CameraError {
    #[error("Camera initialization failed: {0}")]
    InitError(String),

    #[error("Frame capture failed: {0}")]
    FrameError(String),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Decoder {
    Nokhwa,
    Scalar,
    Simd,
    Gpu,
}

impl Decoder {
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Nokhwa => 0,
            Self::Scalar => 1,
            Self::Simd => 2,
            Self::Gpu => 3,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Nokhwa,
            1 => Self::Scalar,
            2 => Self::Simd,
            _ => Self::Gpu,
        }
    }
}

impl std::fmt::Display for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Decoder::Nokhwa => write!(f, "Nokhwa"),
            Decoder::Scalar => write!(f, "Scalar"),
            Decoder::Simd => write!(f, "SIMD"),
            Decoder::Gpu => write!(f, "GPU"),
        }
    }
}

/// 标量 YUYV → RGB 解码（BT.601 有限范围），作为其它实现的参考基准。
///
/// 数据布局：YUYV 为 4:2:2 采样，每 4 字节组成一个宏像素覆盖 2 个像素，
/// 格式为 `[Y0, U, Y1, V]`：两个 Y 各属于一个像素，U/V 由两个像素共享
/// （色度取自宏像素内同一位置）。
///
/// 转换公式（BT.601 有限范围，整数实现，系数缩放到 /256）：
///   R = ((Y - 16) * 298 + (V - 128) * 409 + 128) >> 8
///   G = ((Y - 16) * 298 - (U - 128) * 100 - (V - 128) * 208 + 128) >> 8
///   B = ((Y - 16) * 298 + (U - 128) * 516 + 128) >> 8
/// 其中 `(Y-16)*298` 记作 c298，`(U-128)` 记作 d，`(V-128)` 记作 e；
/// 结果右移 8 位等价于 /256 后截断，最后 clamp 到 [0,255]。
#[inline]
pub fn decode_yuyv_to_rgb_scalar(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    let pixel_count = width * height;
    if dst.len() < pixel_count * 3 {
        return;
    }

    let mut src_idx = 0;
    let mut dst_idx = 0;
    let total_bytes = pixel_count * 3;

    // 主循环：每 8 字节（2 个宏像素 = 4 个像素）解出 12 字节 RGB。
    // 4 像素完全展开，且 d/e 依赖像素对共用的 U/V，只算一次即可复用，
    // 每对只需 2 次 c298 乘法（Y0/Y1）+ 4 次 d/e 乘法。
    while dst_idx + 12 <= total_bytes && src_idx + 8 <= src.len() {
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

        dst[dst_idx] = ((c298_0 + 409 * e0 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c298_0 - 100 * d0 - 208 * e0 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c298_0 + 516 * d0 + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;

        dst[dst_idx] = ((c298_1 + 409 * e0 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c298_1 - 100 * d0 - 208 * e0 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c298_1 + 516 * d0 + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;

        dst[dst_idx] = ((c298_2 + 409 * e2 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c298_2 - 100 * d2 - 208 * e2 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c298_2 + 516 * d2 + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;

        dst[dst_idx] = ((c298_3 + 409 * e2 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c298_3 - 100 * d2 - 208 * e2 + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c298_3 + 516 * d2 + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;
    }

    // 尾部循环：处理剩余不足 4 个像素（如宽度非 4 倍数）。每 4 字节解 2 像素，
    // 若只剩 1 像素（奇数宽度）则写出第一个像素后提前退出。
    while dst_idx < total_bytes && src_idx + 4 <= src.len() {
        let y0 = src[src_idx] as i32;
        let u = src[src_idx + 1] as i32;
        let y1 = src[src_idx + 2] as i32;
        let v = src[src_idx + 3] as i32;
        src_idx += 4;

        let c298 = (y0 - 16) * 298;
        let d = u - 128;
        let e = v - 128;

        dst[dst_idx] = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;

        if dst_idx >= total_bytes {
            break;
        }

        let c2982 = (y1 - 16) * 298;

        dst[dst_idx] = ((c2982 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c2982 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c2982 + 516 * d + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;
    }
}

#[inline]
pub fn decode_yuyv_to_rgb_simd(src: &[u8], dst: &mut [u8], width: usize, height: usize, avx2: bool) {
    let pixel_count = width * height;
    if dst.len() < pixel_count * 3 {
        return;
    }

    if avx2 {
        unsafe { decode_yuyv_to_rgb_avx2(src, dst, width, height) };
        return;
    }

    decode_yuyv_to_rgb_scalar(src, dst, width, height);
}

/// AVX2 解码：每迭代 16 字节 YUYV（4 个宏像素 = 8 个像素），输出 24 字节 RGB。
///
/// 思路（与 scalar 公式逐位一致，只是并行化）：
/// 1. 一次 `_mm_loadu_si128` 读入 16 字节；
/// 2. 用 `_mm_shuffle_epi8` 抽出 8 个 Y（字节 0,2,4,6,8,10,12,14）、
///    4 个 U（1,5,9,13）和 4 个 V（3,7,11,15）。注意 `_mm_set_epi8` 的实参
///    顺序是 byte15..byte0，因此掩码要反向书写；
/// 3. `_mm256_cvtepu8_epi32` 把 8 个 Y 零扩展为 8 个 32 位 lane；
///    U/V 只有 4 个值，先扩展成 4 个 dword，再用
///    `_mm256_permutevar8x32_epi32`（索引 0,0,1,1,2,2,3,3）广播成
///    [U0,U0,U2,U2,U4,U4,U6,U6]，使相邻像素共享同一色度；
/// 4. 全部用 32 位算术（`_mm256_mullo_epi32`/`_mm256_srai_epi32`）——与
///    scalar 的 i32 一致，避免 (Y-16)*298 等中间量在 16 位下溢出；
/// 5. `_mm256_max/min_epi32` 裁剪到 [0,255]；
/// 6. 拆成两个 128 位半区，`_mm_shuffle_epi8` 取每个 dword 的低字节，
///    经 `store_rgb4` 交错写回 R,G,B。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_yuyv_to_rgb_avx2(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    use std::arch::x86_64::*;

    let pixel_count = width * height;
    let total_rgb_bytes = pixel_count * 3;
    let mut src_idx = 0;
    let mut dst_idx = 0;

    // 抽出 Y/U/V 的字节选择掩码（见函数上方说明）。-128(0x80) 表示该字节置 0。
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
    // 取 4 个 dword（字节 0,4,8,12）的低字节，得到连续的 R0..R3。
    let pack_shuf = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        -128i8, -128i8, -128i8, -128i8, 12i8, 8i8, 4i8, 0i8,
    );
    // 把 [U0,U2,U4,U6] 广播成 [U0,U0,U2,U2,U4,U4,U6,U6]。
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

    while dst_idx + 24 <= total_rgb_bytes && src_idx + 16 <= src.len() {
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

        let r_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(r_c), pack_shuf);
        let g_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(g_c), pack_shuf);
        let b_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(b_c), pack_shuf);
        let r_hi = _mm_shuffle_epi8(_mm256_extracti128_si256(r_c, 1), pack_shuf);
        let g_hi = _mm_shuffle_epi8(_mm256_extracti128_si256(g_c, 1), pack_shuf);
        let b_hi = _mm_shuffle_epi8(_mm256_extracti128_si256(b_c, 1), pack_shuf);

        store_rgb4_simd(dst.as_mut_ptr().add(dst_idx), r_lo, g_lo, b_lo);
        store_rgb4_simd(dst.as_mut_ptr().add(dst_idx + 12), r_hi, g_hi, b_hi);
        dst_idx += 24;
    }

    while dst_idx < total_rgb_bytes && src_idx + 4 <= src.len() {
        let y0 = src[src_idx] as i32;
        let u = src[src_idx + 1] as i32;
        let y1 = src[src_idx + 2] as i32;
        let v = src[src_idx + 3] as i32;
        src_idx += 4;

        let c298 = (y0 - 16) * 298;
        let d = u - 128;
        let e = v - 128;

        dst[dst_idx] = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;

        if dst_idx >= total_rgb_bytes {
            break;
        }

        let c2982 = (y1 - 16) * 298;

        dst[dst_idx] = ((c2982 + 409 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 1] = ((c2982 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
        dst[dst_idx + 2] = ((c2982 + 516 * d + 128) >> 8).clamp(0, 255) as u8;
        dst_idx += 3;
    }

    if dst_idx < total_rgb_bytes {
        panic!("YUYV decode incomplete: expected {} bytes, got {}", total_rgb_bytes, dst_idx);
    }
}

/// 向量化交错写回 4 个像素的 RGB24（12 字节）。
/// r/g/b 各含 4 个像素的通道值（字节 0-3）。
///
/// 流程：先 `unpacklo(r,g)` 得到 [R0,G0,R1,G1,R2,G2,R3,G3]，再用两个 shuffle
/// 把 R/G 保留在 0,1,3,4,6,7,9,10 并把 B0..B3 放到 2,5,8,11，OR 后得到
/// [R0,G0,B0,R1,G1,B1,R2,G2,B2,R3,G3,B3]。最后用 `_mm_maskmoveu_si128` 按掩码
/// 只写前 12 字节，避免 RGB24（3 字节/像素）与 128 位存储不对齐导致的越界。
#[inline]
#[cfg(target_arch = "x86_64")]
unsafe fn store_rgb4_simd(
    dst: *mut u8,
    r: std::arch::x86_64::__m128i,
    g: std::arch::x86_64::__m128i,
    b: std::arch::x86_64::__m128i,
) {
    use std::arch::x86_64::*;

    let rg = _mm_unpacklo_epi8(r, g);
    let rg_keep = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, -128i8, 7i8, 6i8, -128i8, 5i8, 4i8, -128i8,
        3i8, 2i8, -128i8, 1i8, 0i8,
    );
    let b_place = _mm_set_epi8(
        -128i8, -128i8, -128i8, -128i8, 3i8, -128i8, -128i8, 2i8, -128i8, -128i8,
        1i8, -128i8, -128i8, 0i8, -128i8, -128i8,
    );
    let mask12 = _mm_set_epi8(
        0i8, 0i8, 0i8, 0i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
        -128i8, -128i8, -128i8, -128i8, -128i8,
    );
    let merged = _mm_or_si128(_mm_shuffle_epi8(rg, rg_keep), _mm_shuffle_epi8(b, b_place));
    _mm_maskmoveu_si128(merged, mask12, dst as *mut i8);
}

pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
    avx2_available: bool,
    rgb_buf: Vec<u8>,
}

impl CameraCapture {
    pub fn new(
        index: CameraIndex,
        requested_format: RequestedFormat,
        decoder: Decoder,
    ) -> Result<Self, CameraError> {
        let mut camera = Camera::new(index, requested_format)
            .map_err(|e| CameraError::InitError(e.to_string()))?;

        camera
            .open_stream()
            .map_err(|e| CameraError::InitError(e.to_string()))?;

        let format = camera.camera_format();
        let (width, height) = (format.width(), format.height());

        let supported = camera.compatible_fourcc();
        eprintln!(
            "Camera format: {:?} {}x{} @{}fps decoder={:?}",
            format.format(),
            width,
            height,
            format.frame_rate(),
            decoder
        );
        if let Ok(formats) = &supported {
            eprintln!("Supported formats: {:?}", formats);
        }

        Ok(Self {
            camera,
            width,
            height,
            avx2_available: is_x86_feature_detected!("avx2"),
            rgb_buf: Vec::new(),
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        // 以实际交付帧的分辨率为准，而非请求格式（高分辨率下相机常压缩交付）。
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let res = buffer.resolution();
        let width = res.width_x;
        let height = res.height_y;
        self.width = width;
        self.height = height;

        // 相机实际帧格式不一定是 YUYV（如 1080p 常见 MJPEG 压缩帧，体积远小于
        // width*height*2）。YUYV 帧走自定义解码器；其它格式直接由 nokhwa
        // 解码为 RGB（RGB 直通最快），此时不适用所选 YUYV 解码器，上层走
        // Frame::to_vec() 的 RGB 路径。
        if buffer.source_frame_format() == nokhwa::utils::FrameFormat::YUYV {
            let expected_len = width as usize * height as usize * 2;
            let raw = buffer.buffer();
            if raw.len() < expected_len {
                return Err(CameraError::FrameError(format!(
                    "YUYV buffer too small: {} < {} ({}x{})",
                    raw.len(),
                    expected_len,
                    width,
                    height
                )));
            }
            Ok(Frame {
                data: Vec::new(),
                width,
                height,
                raw_yuyv: Some(raw[..expected_len].to_vec()),
            })
        } else {
            let img = buffer
                .decode_image::<nokhwa::pixel_format::RgbFormat>()
                .map_err(|e| CameraError::FrameError(e.to_string()))?;
            Ok(Frame {
                data: img.to_vec(),
                width: img.width(),
                height: img.height(),
                raw_yuyv: None,
            })
        }
    }

    pub fn decode(
        &mut self,
        frame: &Frame,
        decoder: Decoder,
        gpu_decoder: &mut Option<GpuDecoder>,
    ) -> Vec<egui::Color32> {
        let w = frame.width() as usize;
        let h = frame.height() as usize;
        let n = w * h;
        let mut pixels = vec![egui::Color32::BLACK; n];

        if let Some(yuyv) = frame.raw_yuyv() {
            match decoder {
                Decoder::Gpu => {
                    if let Some(dec) = gpu_decoder.as_mut() {
                        if let Ok(img) = dec.decode(yuyv, w as u32, h as u32) {
                            return img.pixels;
                        }
                        eprintln!("GPU decode failed, falling back to scalar");
                    }
                    self.rgb_buf.resize(n * 3, 0);
                    decode_yuyv_to_rgb_scalar(yuyv, &mut self.rgb_buf, w, h);
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
                Decoder::Scalar => {
                    self.rgb_buf.resize(n * 3, 0);
                    decode_yuyv_to_rgb_scalar(yuyv, &mut self.rgb_buf, w, h);
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
                Decoder::Simd => {
                    self.rgb_buf.resize(n * 3, 0);
                    decode_yuyv_to_rgb_simd(yuyv, &mut self.rgb_buf, w, h, self.avx2_available);
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
                Decoder::Nokhwa => {
                    self.rgb_buf.resize(n * 3, 0);
                    let _ = nokhwa::utils::buf_yuyv422_to_rgb(yuyv, &mut self.rgb_buf, false);
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
            }
        } else {
            rgb_to_color32(frame.data(), &mut pixels);
        }
        pixels
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        let _ = self.camera.stop_stream();
    }
}

pub struct Frame {
    data: Vec<u8>,
    width: u32,
    height: u32,
    pub raw_yuyv: Option<Vec<u8>>,
}

impl Frame {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn raw_yuyv(&self) -> Option<&[u8]> {
        self.raw_yuyv.as_deref()
    }
}

pub struct InterFrameInterval {
    last_time: Mutex<Option<Instant>>,
    interval_ms: AtomicU32,
}

impl InterFrameInterval {
    pub fn new() -> Self {
        Self {
            last_time: Mutex::new(None),
            interval_ms: AtomicU32::new(0),
        }
    }

    pub fn tick(&self) {
        let now = Instant::now();
        let mut last = self.last_time.lock().unwrap();
        if let Some(prev) = *last {
            let interval = now.duration_since(prev).as_secs_f32() * 1000.0;
            self.interval_ms.store(interval as u32, Ordering::Relaxed);
        }
        *last = Some(now);
    }

    pub fn interval_ms(&self) -> u32 {
        self.interval_ms.load(Ordering::Relaxed)
    }
}

pub struct SharedInterFrameInterval {
    inner: Mutex<InterFrameInterval>,
}

impl SharedInterFrameInterval {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(InterFrameInterval::new()),
        }
    }

    pub fn tick(&self) {
        self.inner.lock().unwrap().tick();
    }

    pub fn interval_ms(&self) -> u32 {
        self.inner.lock().unwrap().interval_ms()
    }
}

pub struct SwapBuffer {
    buffers: [Option<TimestampedFrame>; 2],
    write_index: usize,
}

impl SwapBuffer {
    pub fn new() -> Self {
        Self {
            buffers: [None, None],
            write_index: 0,
        }
    }

    pub fn write(&mut self, frame: TimestampedFrame) {
        self.buffers[self.write_index] = Some(frame);
        self.write_index ^= 1;
    }

    pub fn read(&mut self) -> Option<TimestampedFrame> {
        let read_idx = self.write_index ^ 1;
        self.buffers[read_idx].take()
    }
}

pub struct SharedSwapBuffer {
    inner: Mutex<SwapBuffer>,
}

impl SharedSwapBuffer {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(SwapBuffer::new()),
        }
    }

    pub fn write(&self, frame: TimestampedFrame) {
        self.inner.lock().unwrap().write(frame);
    }

    pub fn read(&self) -> Option<TimestampedFrame> {
        self.inner.lock().unwrap().read()
    }
}

pub struct TimestampedFrame {
    pub pixels: Vec<egui::Color32>,
    pub width: u32,
    pub height: u32,
    pub capture_time: Instant,
}

fn rgb_to_color32(rgb: &[u8], dst: &mut [egui::Color32]) {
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

pub struct GpuDecoder {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    compute_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    y_texture: wgpu::Texture,
    uv_texture: wgpu::Texture,
    compute_output: [wgpu::Buffer; 2],
    params_buffer: wgpu::Buffer,
    /// 双缓冲 staging：本帧提交到 `pending` 后立即返回，下一帧再映射 `ready`
    /// （上一帧已提交的缓冲），从而把 GPU→CPU 的同步等待从关键路径移除。
    staging_buffers: Vec<wgpu::Buffer>,
    pending: usize,
    ready: usize,
    initialized: bool,
    bind_groups: [wgpu::BindGroup; 2],
    width: u32,
    height: u32,
    bytes_per_row: u64,
    y_data: Vec<u8>,
    uv_data: Vec<u8>,
    y_padded: Vec<u8>,
    uv_padded: Vec<u8>,
}

const CS_SOURCE: &str = r#"
struct Params {
    stride: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var uv_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(y_tex);
    if (id.x >= dims.x || id.y >= dims.y) {
        return;
    }

    let coord = vec2<i32>(i32(id.x), i32(id.y));
    let y = textureLoad(y_tex, coord, 0).r * 255.0;
    let uv = textureLoad(uv_tex, coord, 0).rg * 255.0;
    let u = uv.x;
    let v = uv.y;

    let r = u32(clamp(floor(((y - 16.0) * 298.0 + (v - 128.0) * 409.0 + 128.0) / 256.0), 0.0, 255.0));
    let g = u32(clamp(floor(((y - 16.0) * 298.0 - (u - 128.0) * 100.0 - (v - 128.0) * 208.0 + 128.0) / 256.0), 0.0, 255.0));
    let b = u32(clamp(floor(((y - 16.0) * 298.0 + (u - 128.0) * 516.0 + 128.0) / 256.0), 0.0, 255.0));

    let pixel_idx = id.y * params.stride + id.x;
    output[pixel_idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
"#;

impl GpuDecoder {
    pub fn new(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
    ) -> Self {
        let cs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YUV CS"),
            source: wgpu::ShaderSource::Wgsl(CS_SOURCE.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("YUV bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("YUV pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("YUV compute pipeline"),
            layout: Some(&pipeline_layout),
            module: &cs_module,
            entry_point: "cs_main",
            compilation_options: Default::default(),
            cache: None,
        });

        let y_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Y texture"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let uv_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("UV texture"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let dummy_output = [
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV compute output A"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV compute output B"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        ];

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("YUV params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV bind group 0"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&y_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&uv_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: dummy_output[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: params_buffer.as_entire_binding() },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV bind group 1"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&y_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&uv_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: dummy_output[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: params_buffer.as_entire_binding() },
                ],
            }),
        ];

        let staging_buffers = vec![
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback staging buffer A"),
                size: 0,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback staging buffer B"),
                size: 0,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ];

        Self {
            device,
            queue,
            compute_pipeline,
            bind_group_layout,
            y_texture,
            uv_texture,
            compute_output: dummy_output,
            params_buffer,
            staging_buffers,
            pending: 0,
            ready: 1,
            initialized: false,
            bind_groups,
            width: 0,
            height: 0,
            bytes_per_row: 0,
            y_data: Vec::new(),
            uv_data: Vec::new(),
            y_padded: Vec::new(),
            uv_padded: Vec::new(),
        }
    }

    pub fn decode(
        &mut self,
        yuyv: &[u8],
        width: u32,
        height: u32,
    ) -> Result<egui::ColorImage, String> {
        if self.width != width || self.height != height {
            self.resize(width, height)?;
        }

        let pixel_count = (width * height) as usize;
        let y_bytes = pixel_count;

        // Y 平面：YUYV 中 Y 位于偶数索引（0,2,4,...），逐像素抽取。
        for i in 0..y_bytes {
            self.y_data[i] = yuyv[i * 2];
        }
        // UV 平面：GPU shader 按逐像素的 (U,V) 对采样，因此把每个宏像素的
        // (U,V) 复制成两份（uv_data 是 width*2 字节/行），奇数宽度时把最后一对
        // 复制给末尾像素。注意 src 必须按行偏移 `row * width * 2` 取，否则
        // 后续行会错误复用第一行的色度。
        let pairs = (width as usize / 2).min(yuyv.len() / 4);
        for row in 0..height as usize {
            let row_offset = row * width as usize * 2;
            for i in 0..pairs {
                let src_base = row_offset + i * 4;
                let u = yuyv[src_base + 1];
                let v = yuyv[src_base + 3];
                let dst_base = row * width as usize * 2 + i * 4;
                self.uv_data[dst_base] = u;
                self.uv_data[dst_base + 1] = v;
                self.uv_data[dst_base + 2] = u;
                self.uv_data[dst_base + 3] = v;
            }
            if width % 2 == 1 && pairs > 0 {
                let base = row * width as usize * 2;
                let last_u = self.uv_data[base + (pairs - 1) * 4 + 2];
                let last_v = self.uv_data[base + (pairs - 1) * 4 + 3];
                self.uv_data[base + width as usize * 2 - 2] = last_u;
                self.uv_data[base + width as usize * 2 - 1] = last_v;
            }
        }

        // wgpu 的 write_texture 要求 bytes_per_row 是 256 的倍数
        // （COPY_BYTES_PER_ROW_ALIGNMENT），因此把每行数据复制到按 256 对齐的
        // 行步长 padded 缓冲区中；行间剩余的 padding 补零。
        let y_row_stride = (width.div_ceil(256) * 256) as usize;
        let uv_row_stride = ((width * 2).div_ceil(256) * 256) as usize;
        let uv_w = width as usize;
        for row in 0..height as usize {
            let y_src_start = row * width as usize;
            let y_dst_start = row * y_row_stride;
            let y_row_len = width as usize;
            if y_src_start + y_row_len <= self.y_data.len() {
                self.y_padded[y_dst_start..y_dst_start + y_row_len]
                    .copy_from_slice(&self.y_data[y_src_start..y_src_start + y_row_len]);
            }
            let uv_src_start = row * uv_w * 2;
            let uv_dst_start = row * uv_row_stride;
            let uv_row_len = uv_w * 2;
            if uv_src_start + uv_row_len <= self.uv_data.len() {
                self.uv_padded[uv_dst_start..uv_dst_start + uv_row_len]
                    .copy_from_slice(&self.uv_data[uv_src_start..uv_src_start + uv_row_len]);
            }
        }

        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.y_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.y_padded,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(y_row_stride as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.uv_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.uv_padded,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(uv_row_stride as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width: uv_w as u32,
                height,
                depth_or_array_layers: 1,
            },
        );

        let bytes_per_row = self.bytes_per_row;

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("YUV decode encoder"),
        });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("YUV compute pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &self.bind_groups[self.pending], &[]);
            compute_pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.compute_output[self.pending],
            0,
            &self.staging_buffers[self.pending],
            0,
            bytes_per_row * height as u64,
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        // 双缓冲回读：本帧的渲染结果提交到 pending，下一帧才需要读取。
        // 因此这里映射的是上一帧提交的 ready 缓冲，GPU 通常已有一整帧时间
        // 完成，poll 会立即返回，不再阻塞 UI 线程等待 GPU→CPU 往返。
        let prev = self.ready;
        if self.initialized {
            let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let done_clone = done.clone();
            self.staging_buffers[prev]
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |_| {
                    done_clone.store(true, Ordering::Relaxed);
                });

            loop {
                self.device.poll(wgpu::Maintain::Poll);
                if done.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::yield_now();
            }

            let rgba = self.staging_buffers[prev].slice(..).get_mapped_range().to_vec();
            self.staging_buffers[prev].unmap();

            // staging buffer 的行步长是 256 对齐后的 bytes_per_row，每行只有前
            // width*4 字节是真实 RGBA，其余是 padding。必须按行偏移（row * row_pitch）
            // 定位，每行只取 width 个像素，否则会把 padding 垃圾当像素读出来。
            let row_pitch = bytes_per_row as usize;
            let mut pixels = vec![egui::Color32::BLACK; pixel_count];
            let dst = bytemuck::cast_slice_mut::<egui::Color32, u8>(&mut pixels);
            for row in 0..height as usize {
                let row_start = row * row_pitch;
                let dst_row = row * width as usize * 4;
                for col in 0..width as usize {
                    let si = row_start + col * 4;
                    let di = dst_row + col * 4;
                    dst[di] = rgba[si];
                    dst[di + 1] = rgba[si + 1];
                    dst[di + 2] = rgba[si + 2];
                    dst[di + 3] = 255;
                }
            }

            self.ready = self.pending;
            self.pending = prev;
            self.initialized = true;
            return Ok(egui::ColorImage {
                size: [width as usize, height as usize],
                pixels,
            });
        }

        // 首帧：上一帧尚无数据，返回一帧黑色占位，同时记录 pending 为已提交。
        self.ready = self.pending;
        self.pending = prev;
        self.initialized = true;
        Ok(egui::ColorImage {
            size: [width as usize, height as usize],
            pixels: vec![egui::Color32::BLACK; pixel_count],
        })
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.width = width;
        self.height = height;

        self.y_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Y texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.uv_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("UV texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let y_row_stride = (width.div_ceil(256) * 256) as usize;
        let uv_row_stride = ((width * 2).div_ceil(256) * 256) as usize;
        self.bytes_per_row = ((width * 4).div_ceil(256) * 256) as u64;
        let staging_size = self.bytes_per_row * height as u64;
        let stride_pixels = (self.bytes_per_row / 4) as u32;

        self.compute_output = [
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV compute output A"),
                size: staging_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV compute output B"),
                size: staging_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        ];

        let y_len = width as usize * height as usize;
        let uv_len = width as usize * height as usize * 2;
        let y_padded_len = y_row_stride * height as usize;
        let uv_padded_len = uv_row_stride * height as usize;
        self.y_data.resize(y_len, 0);
        self.uv_data.resize(uv_len, 0);
        self.y_padded.resize(y_padded_len, 0);
        self.uv_padded.resize(uv_padded_len, 0);

        self.staging_buffers = vec![
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback staging buffer A"),
                size: staging_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback staging buffer B"),
                size: staging_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ];
        self.pending = 0;
        self.ready = 1;
        self.initialized = false;

        let stride_bytes = stride_pixels.to_le_bytes();
        let mut padded = [0u8; 16];
        padded[..4].copy_from_slice(&stride_bytes);
        self.queue.write_buffer(&self.params_buffer, 0, &padded);

        let y_view = self.y_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uv_view = self.uv_texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.bind_groups = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV bind group 0"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&y_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&uv_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.compute_output[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.params_buffer.as_entire_binding() },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV bind group 1"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&y_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&uv_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.compute_output[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.params_buffer.as_entire_binding() },
                ],
            }),
        ];

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb_to_yuv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
        let r = r as f32;
        let g = g as f32;
        let b = b as f32;
        let y = (0.299 * r + 0.587 * g + 0.114 * b).round().clamp(0.0, 255.0) as u8;
        let u = (-0.169 * r - 0.331 * g + 0.5 * b + 128.0).round().clamp(0.0, 255.0) as u8;
        let v = (0.5 * r - 0.419 * g - 0.081 * b + 128.0).round().clamp(0.0, 255.0) as u8;
        (y, u, v)
    }

    fn make_test_yuyv(width: usize, height: usize) -> Vec<u8> {
        let mut yuyv = Vec::with_capacity(width * height * 2);
        for y in 0..height {
            for x in (0..width).step_by(2) {
                let (r0, g0, b0) = match (x, y) {
                    (0, 0) => (255, 0, 0),
                    (1, 0) => (0, 255, 0),
                    (2, 0) => (0, 0, 255),
                    (3, 0) => (255, 255, 255),
                    (0, 1) => (0, 255, 255),
                    (1, 1) => (255, 0, 255),
                    (2, 1) => (255, 255, 0),
                    _ => (0, 0, 0),
                };
                let (y0, u, _) = rgb_to_yuv(r0, g0, b0);
                let (r1, g1, b1) = match (x + 1, y) {
                    (1, 0) => (0, 255, 0),
                    (2, 0) => (0, 0, 255),
                    (3, 0) => (255, 255, 255),
                    (4, 0) => (0, 0, 0),
                    (1, 1) => (255, 0, 255),
                    (2, 1) => (255, 255, 0),
                    (3, 1) => (0, 0, 0),
                    _ => (0, 0, 0),
                };
                let (y1, _, v) = rgb_to_yuv(r1, g1, b1);
                yuyv.push(y0);
                yuyv.push(u);
                yuyv.push(y1);
                yuyv.push(v);
            }
        }
        yuyv
    }

    /// 生成红、绿、蓝、白、黑五色纵向纯色条纹的 YUYV 数据。
    /// 每根条纹宽 `stripe_width` 像素（U/V 取自像素对的第一个/第二个颜色，与
    /// make_test_yuyv 保持一致，也与所有解码器共享色度的约定一致）。
    fn make_stripe_yuyv(width: usize, height: usize, stripe_width: usize) -> Vec<u8> {
        const COLORS: [(u8, u8, u8); 5] = [
            (255, 0, 0),     // 红
            (0, 255, 0),     // 绿
            (0, 0, 255),     // 蓝
            (255, 255, 255), // 白
            (0, 0, 0),       // 黑
        ];
        let stripe_width = stripe_width.max(1);
        let mut yuyv = Vec::with_capacity(width * height * 2);
        for _y in 0..height {
            for x in (0..width).step_by(2) {
                let (r0, g0, b0) = COLORS[(x / stripe_width) % COLORS.len()];
                let (r1, g1, b1) = COLORS[((x + 1) / stripe_width) % COLORS.len()];
                let (y0, u, _) = rgb_to_yuv(r0, g0, b0);
                let (y1, _, v) = rgb_to_yuv(r1, g1, b1);
                yuyv.push(y0);
                yuyv.push(u);
                yuyv.push(y1);
                yuyv.push(v);
            }
        }
        yuyv
    }

    /// 用传入的 GpuDecoder 解码并返回扁平 RGB 字节（复用同一个 wgpu 设备）。
    /// 双缓冲回读下首帧返回黑色占位，因此先做一次预热解码再取真实结果。
    fn gpu_decode_with(
        decoder: &mut GpuDecoder,
        yuyv: &[u8],
        width: u32,
        height: u32,
    ) -> Vec<u8> {
        decoder
            .decode(yuyv, width, height)
            .expect("GPU decode warmup failed");
        let img = decoder.decode(yuyv, width, height).expect("GPU decode failed");
        img.pixels
            .iter()
            .flat_map(|c| [c.r(), c.g(), c.b()])
            .collect()
    }

    /// 校验 Scalar / SIMD / Nokhwa 三个 CPU 路径输出一致。
    fn check_stripe_cpu(width: usize, height: usize, stripe_width: usize) {
        let yuyv = make_stripe_yuyv(width, height, stripe_width);

        let mut scalar_out = vec![0u8; width * height * 3];
        decode_yuyv_to_rgb_scalar(&yuyv, &mut scalar_out, width, height);

        let mut simd_out = vec![0u8; width * height * 3];
        decode_yuyv_to_rgb_simd(&yuyv, &mut simd_out, width, height, true);
        assert_eq!(
            scalar_out, simd_out,
            "SIMD mismatch @ {}x{} stripe={}",
            width, height, stripe_width
        );

        let buffer = nokhwa::Buffer::new(
            nokhwa::utils::Resolution::new(width as u32, height as u32),
            &yuyv,
            nokhwa::utils::FrameFormat::YUYV,
        );
        let nokhwa_out = buffer
            .decode_image::<nokhwa::pixel_format::RgbFormat>()
            .unwrap()
            .to_vec();
        assert_eq!(
            scalar_out, nokhwa_out,
            "Nokhwa mismatch @ {}x{} stripe={}",
            width, height, stripe_width
        );
    }

    #[test]
    fn test_scalar_vs_simd() {
        let width = 4usize;
        let height = 2usize;
        let yuyv = make_test_yuyv(width, height);

        let mut scalar_out = vec![0u8; width * height * 3];
        decode_yuyv_to_rgb_scalar(&yuyv, &mut scalar_out, width, height);

        let mut simd_out = vec![0u8; width * height * 3];
        decode_yuyv_to_rgb_simd(&yuyv, &mut simd_out, width, height, true);

        assert_eq!(scalar_out, simd_out, "Scalar and SIMD outputs must match");
    }

    #[test]
    fn test_nokhwa_vs_scalar() {
        let width = 4usize;
        let height = 2usize;
        let yuyv = make_test_yuyv(width, height);

        let mut scalar_out = vec![0u8; width * height * 3];
        decode_yuyv_to_rgb_scalar(&yuyv, &mut scalar_out, width, height);

        let buffer = nokhwa::Buffer::new(
            nokhwa::utils::Resolution::new(width as u32, height as u32),
            &yuyv,
            nokhwa::utils::FrameFormat::YUYV,
        );
        let nokhwa_img = buffer.decode_image::<nokhwa::pixel_format::RgbFormat>().unwrap();
        let nokhwa_out = nokhwa_img.to_vec();

        assert_eq!(scalar_out, nokhwa_out, "Scalar and Nokhwa outputs must match");
    }

    #[test]
    fn test_gpu_vs_scalar() {
        let width = 4u32;
        let height = 2u32;
        let yuyv = make_test_yuyv(width as usize, height as usize);

        let mut scalar_out = vec![0u8; width as usize * height as usize * 3];
        decode_yuyv_to_rgb_scalar(&yuyv, &mut scalar_out, width as usize, height as usize);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to get adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("Failed to get device");

        let mut gpu_decoder = GpuDecoder::new(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
        );
        let gpu_out = gpu_decode_with(&mut gpu_decoder, &yuyv, width, height);

        assert_eq!(scalar_out, gpu_out, "Scalar and GPU outputs must match");
    }

    /// 纯色条纹图（红绿蓝白黑）的 CPU 三路径一致性测试，覆盖多种尺寸，
    /// 其中宽度非 4 的倍数用于触发 SIMD 的尾部标量路径。
    #[test]
    fn test_stripe_cpu_consistency() {
        check_stripe_cpu(32, 8, 4);
        check_stripe_cpu(32, 8, 2);
        check_stripe_cpu(32, 8, 1);
        check_stripe_cpu(18, 6, 4);
        check_stripe_cpu(16, 32, 4);
        check_stripe_cpu(8, 8, 5);
    }

    /// 纯色条纹图（红绿蓝白黑）的 GPU 与 Scalar 一致性测试，复用同一个
    /// wgpu 设备实例，覆盖多种尺寸。
    #[test]
    fn test_stripe_gpu_vs_scalar() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to get adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("Failed to get device");
        let mut gpu_decoder = GpuDecoder::new(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
        );

        for (width, height, stripe_width) in [
            (32u32, 8u32, 4usize),
            (32, 8, 1),
            (18, 6, 4),
            (16, 16, 2),
        ] {
            let yuyv = make_stripe_yuyv(width as usize, height as usize, stripe_width);
            let mut scalar_out = vec![0u8; width as usize * height as usize * 3];
            decode_yuyv_to_rgb_scalar(
                &yuyv,
                &mut scalar_out,
                width as usize,
                height as usize,
            );

            let gpu_out = gpu_decode_with(&mut gpu_decoder, &yuyv, width, height);
            assert_eq!(
                scalar_out, gpu_out,
                "GPU mismatch @ {}x{} stripe={}",
                width, height, stripe_width
            );
        }
    }

    /// 性能基准：比较 Scalar 与 SIMD（AVX2）在 1280x720 条纹图上的耗时。
    /// debug 构建仅验证正确性并打印耗时（256 位寄存器压力在未优化构建下
    /// 会导致栈溢出，不代表真实性能）；release 构建才断言 SIMD 更快。
    #[test]
    fn test_decode_perf_smoke() {
        let width = 1280usize;
        let height = 720usize;
        let yuyv = make_stripe_yuyv(width, height, 8);
        let mut scalar_out = vec![0u8; width * height * 3];
        let mut simd_out = vec![0u8; width * height * 3];

        decode_yuyv_to_rgb_scalar(&yuyv, &mut scalar_out, width, height);
        decode_yuyv_to_rgb_simd(&yuyv, &mut simd_out, width, height, true);
        assert_eq!(scalar_out, simd_out, "1280x720 SIMD mismatch");

        let iters: u32 = if cfg!(debug_assertions) { 10 } else { 50 };

        let start = std::time::Instant::now();
        for _ in 0..iters {
            decode_yuyv_to_rgb_scalar(&yuyv, &mut scalar_out, width, height);
        }
        let scalar_time = start.elapsed().as_secs_f64() / iters as f64;

        let start = std::time::Instant::now();
        for _ in 0..iters {
            decode_yuyv_to_rgb_simd(&yuyv, &mut simd_out, width, height, true);
        }
        let simd_time = start.elapsed().as_secs_f64() / iters as f64;

        eprintln!(
            "1280x720 scalar: {:.3} ms, simd: {:.3} ms, speedup: {:.2}x",
            scalar_time * 1000.0,
            simd_time * 1000.0,
            scalar_time / simd_time
        );
        #[cfg(not(debug_assertions))]
        assert!(
            simd_time < scalar_time,
            "SIMD should be faster than scalar: scalar={:.3}ms simd={:.3}ms",
            scalar_time * 1000.0,
            simd_time * 1000.0
        );
    }

    /// GPU 解码性能基准：复用缓存后的 GpuDecoder，测量 640x480 每帧耗时。
    /// GPU 回读含同步等待，计时受驱动/后台影响，仅打印数据不做断言。
    #[test]
    fn test_gpu_perf_smoke() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to get adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("Failed to get device");
        let mut gpu_decoder = GpuDecoder::new(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
        );

        let width = 640u32;
        let height = 480u32;
        let yuyv = make_stripe_yuyv(width as usize, height as usize, 8);

        // 预热：双缓冲首帧返回占位，先提交一帧再开始计时。
        gpu_decode_with(&mut gpu_decoder, &yuyv, width, height);

        let iters: u32 = if cfg!(debug_assertions) { 10 } else { 100 };
        let start = std::time::Instant::now();
        for _ in 0..iters {
            let img = gpu_decoder.decode(&yuyv, width, height).expect("GPU decode failed");
            std::hint::black_box(&img);
        }
        let elapsed = start.elapsed().as_secs_f64() / iters as f64;
        eprintln!("GPU decode 640x480: {:.3} ms/frame", elapsed * 1000.0);
    }
}
