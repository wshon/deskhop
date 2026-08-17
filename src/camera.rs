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

/// 标量 YUYV → Color32 直接解码（BT.601 有限范围），跳过中间 RGB 缓冲。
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
        pixels[dst_idx] = egui::Color32::from_rgba_premultiplied(r0 as u8, g0 as u8, b0 as u8, 255);
        dst_idx += 1;

        let r1 = ((c298_1 + 409 * e0 + 128) >> 8).clamp(0, 255) as u32;
        let g1 = ((c298_1 - 100 * d0 - 208 * e0 + 128) >> 8).clamp(0, 255) as u32;
        let b1 = ((c298_1 + 516 * d0 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgba_premultiplied(r1 as u8, g1 as u8, b1 as u8, 255);
        dst_idx += 1;

        let r2 = ((c298_2 + 409 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let g2 = ((c298_2 - 100 * d2 - 208 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let b2 = ((c298_2 + 516 * d2 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgba_premultiplied(r2 as u8, g2 as u8, b2 as u8, 255);
        dst_idx += 1;

        let r3 = ((c298_3 + 409 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let g3 = ((c298_3 - 100 * d2 - 208 * e2 + 128) >> 8).clamp(0, 255) as u32;
        let b3 = ((c298_3 + 516 * d2 + 128) >> 8).clamp(0, 255) as u32;
        pixels[dst_idx] = egui::Color32::from_rgba_premultiplied(r3 as u8, g3 as u8, b3 as u8, 255);
        dst_idx += 1;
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
}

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

    unsafe { decode_yuyv_to_color32_avx2(src, pixels, width, height) };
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

        // 拆成两个 128-bit 半区，每个半区 4 像素用标量方式打包 RGBA
        let dst_ptr = pixels.as_mut_ptr().add(dst_idx);

        // 低 4 像素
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

        // 高 4 像素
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

    // 尾部标量处理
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

pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
    avx2_available: bool,
    raw_yuyv_buf: Vec<u8>,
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
            raw_yuyv_buf: Vec::new(),
            rgb_buf: Vec::new(),
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let res = buffer.resolution();
        let width = res.width_x;
        let height = res.height_y;
        self.width = width;
        self.height = height;

        let is_yuyv = buffer.source_frame_format() == nokhwa::utils::FrameFormat::YUYV;

        if is_yuyv {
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
            // 复用 YUYV 缓冲：resize 不会重新分配（容量足够时），copy_from_slice 用 SIMD 拷贝
            self.raw_yuyv_buf.resize(expected_len, 0);
            self.raw_yuyv_buf[..expected_len].copy_from_slice(&raw[..expected_len]);
            Ok(Frame {
                raw_yuyv: std::mem::take(&mut self.raw_yuyv_buf),
                rgb_data: Vec::new(),
                width,
                height,
            })
        } else {
            let img = buffer
                .decode_image::<nokhwa::pixel_format::RgbFormat>()
                .map_err(|e| CameraError::FrameError(e.to_string()))?;
            Ok(Frame {
                raw_yuyv: Vec::new(),
                width: img.width(),
                height: img.height(),
                rgb_data: img.to_vec(),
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

        if !frame.raw_yuyv.is_empty() {
            let yuyv = &frame.raw_yuyv;
            match decoder {
                Decoder::Gpu => {
                    let ok = gpu_decoder.as_mut()
                        .and_then(|dec| dec.decode(yuyv, w as u32, h as u32).ok());
                    match ok {
                        Some(result) => {
                            if let Some(px) = result.pixels {
                                return px;
                            }
                            decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h)
                        }
                        None => decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h),
                    }
                }
                Decoder::Scalar => {
                    decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h);
                }
                Decoder::Simd => {
                    if self.avx2_available {
                        decode_yuyv_to_color32_simd(yuyv, &mut pixels, w, h);
                    } else {
                        decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h);
                    }
                }
                Decoder::Nokhwa => {
                    self.rgb_buf.resize(n * 3, 0);
                    let _ = nokhwa::utils::buf_yuyv422_to_rgb(yuyv, &mut self.rgb_buf, false);
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
            }
        } else {
            rgb_to_color32(&frame.rgb_data, &mut pixels);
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
    raw_yuyv: Vec<u8>,
    rgb_data: Vec<u8>,
    width: u32,
    height: u32,
}

impl Frame {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn raw_yuyv(&self) -> &[u8] {
        &self.raw_yuyv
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
    pub gpu_texture_index: Option<usize>,
    pub gpu_textures_resized: bool,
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

pub struct GpuDecodeResult {
    pub texture_index: Option<usize>,
    pub pixels: Option<Vec<egui::Color32>>,
    pub resized: bool,
}

pub struct GpuDecoder {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    compute_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    yuyv_input: wgpu::Texture,
    output_textures: [wgpu::Texture; 2],
    params_buffer: wgpu::Buffer,
    staging_buffers: [wgpu::Buffer; 2],
    pending: usize,
    ready: usize,
    initialized: bool,
    bind_groups: [wgpu::BindGroup; 2],
    width: u32,
    height: u32,
    yuyv_padded: Vec<u8>,
    readback_bytes_per_row: u64,
    readback_enabled: bool,
}

const CS_SOURCE: &str = r#"
struct Params {
    width: u32,
    height: u32,
}
@group(0) @binding(0) var yuyv_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var output: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(16, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let macro_x = id.x;
    let y = id.y;
    if (macro_x * 2u >= params.width || y >= params.height) {
        return;
    }

    let mp = textureLoad(yuyv_tex, vec2<i32>(i32(macro_x), i32(y)), 0);
    let y0 = mp.r * 255.0;
    let u  = mp.g * 255.0;
    let y1 = mp.b * 255.0;
    let v  = mp.a * 255.0;

    let d = u - 128.0;
    let e = v - 128.0;
    let c0 = (y0 - 16.0) * 298.0;
    let c1 = (y1 - 16.0) * 298.0;

    let r0 = clamp(floor((c0 + 409.0 * e + 128.0) / 256.0), 0.0, 255.0) / 255.0;
    let g0 = clamp(floor((c0 - 100.0 * d - 208.0 * e + 128.0) / 256.0), 0.0, 255.0) / 255.0;
    let b0 = clamp(floor((c0 + 516.0 * d + 128.0) / 256.0), 0.0, 255.0) / 255.0;

    let r1 = clamp(floor((c1 + 409.0 * e + 128.0) / 256.0), 0.0, 255.0) / 255.0;
    let g1 = clamp(floor((c1 - 100.0 * d - 208.0 * e + 128.0) / 256.0), 0.0, 255.0) / 255.0;
    let b1 = clamp(floor((c1 + 516.0 * d + 128.0) / 256.0), 0.0, 255.0) / 255.0;

    let ox = i32(macro_x * 2u);
    textureStore(output, vec2<i32>(ox, i32(y)),   vec4<f32>(r0, g0, b0, 1.0));
    textureStore(output, vec2<i32>(ox + 1, i32(y)), vec4<f32>(r1, g1, b1, 1.0));
}
"#;

impl GpuDecoder {
    pub fn new(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        readback_enabled: bool,
    ) -> Self {
        let cs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YUV→RGB CS"),
            source: wgpu::ShaderSource::Wgsl(CS_SOURCE.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("YUV decode bind group layout"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("YUV decode pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("YUV→RGB compute pipeline"),
            layout: Some(&pipeline_layout),
            module: &cs_module,
            entry_point: "cs_main",
            compilation_options: Default::default(),
            cache: None,
        });

        let yuyv_input = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("YUYV input texture"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let output_textures = [
            Self::create_output_texture(&device, "YUV output A", 1, 1),
            Self::create_output_texture(&device, "YUV output B", 1, 1),
        ];

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("YUV decode params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let staging_buffers = [
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback A"),
                size: 0,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback B"),
                size: 0,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ];

        let yuyv_view = yuyv_input.create_view(&wgpu::TextureViewDescriptor::default());
        let out_view_0 = output_textures[0].create_view(&wgpu::TextureViewDescriptor::default());
        let out_view_1 = output_textures[1].create_view(&wgpu::TextureViewDescriptor::default());

        let bind_groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV decode bind group 0"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&yuyv_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&out_view_0) },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV decode bind group 1"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&yuyv_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&out_view_1) },
                ],
            }),
        ];

        Self {
            device,
            queue,
            compute_pipeline,
            bind_group_layout,
            yuyv_input,
            output_textures,
            params_buffer,
            staging_buffers,
            pending: 0,
            ready: 1,
            initialized: false,
            bind_groups,
            width: 0,
            height: 0,
            yuyv_padded: Vec::new(),
            readback_bytes_per_row: 0,
            readback_enabled,
        }
    }

    fn create_output_texture(device: &wgpu::Device, label: &str, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        })
    }

    pub fn decode(
        &mut self,
        yuyv: &[u8],
        width: u32,
        height: u32,
    ) -> Result<GpuDecodeResult, String> {
        let did_resize = self.width != width || self.height != height;
        if did_resize {
            self.resize(width, height)?;
        }

        let yuyv_row_bytes = (width * 2) as usize;
        let yuyv_row_stride = (yuyv_row_bytes.div_ceil(256) * 256) as usize;

        for row in 0..height as usize {
            let src_start = row * yuyv_row_bytes;
            let dst_start = row * yuyv_row_stride;
            self.yuyv_padded[dst_start..dst_start + yuyv_row_bytes]
                .copy_from_slice(&yuyv[src_start..src_start + yuyv_row_bytes]);
        }

        let macro_width = width / 2;
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.yuyv_input,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.yuyv_padded,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(yuyv_row_stride as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width: macro_width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("YUV decode encoder"),
        });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("YUV→RGB compute pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &self.bind_groups[self.pending], &[]);
            compute_pass.dispatch_workgroups(macro_width.div_ceil(16), height.div_ceil(8), 1);
        }

        if self.readback_enabled {
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.output_textures[self.pending],
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &self.staging_buffers[self.pending],
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(self.readback_bytes_per_row as u32),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        let prev = self.ready;
        self.ready = self.pending;
        self.pending = prev;

        if self.readback_enabled && self.initialized {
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

            let pixel_count = (width * height) as usize;
            let row_pitch = self.readback_bytes_per_row as usize;
            let mut pixels = vec![egui::Color32::BLACK; pixel_count];
            let dst = bytemuck::cast_slice_mut::<egui::Color32, u8>(&mut pixels);
            let row_bytes = width as usize * 4;
            for row in 0..height as usize {
                let src_start = row * row_pitch;
                let dst_start = row * row_bytes;
                dst[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&rgba[src_start..src_start + row_bytes]);
            }

            self.initialized = true;
            return Ok(GpuDecodeResult {
                texture_index: None,
                pixels: Some(pixels),
                resized: did_resize,
            });
        }

        if !self.initialized {
            self.initialized = true;
            if self.readback_enabled {
                let pixel_count = (width * height) as usize;
                return Ok(GpuDecodeResult {
                    texture_index: None,
                    pixels: Some(vec![egui::Color32::BLACK; pixel_count]),
                    resized: did_resize,
                });
            }
        }

        Ok(GpuDecodeResult {
            texture_index: if self.readback_enabled { None } else { Some(self.ready) },
            pixels: None,
            resized: did_resize,
        })
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.width = width;
        self.height = height;

        let macro_width = width / 2;
        let yuyv_row_bytes = (width * 2) as usize;
        let yuyv_row_stride = (yuyv_row_bytes.div_ceil(256) * 256) as usize;

        self.yuyv_input = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("YUYV input texture"),
            size: wgpu::Extent3d {
                width: macro_width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.output_textures = [
            Self::create_output_texture(&self.device, "YUV output A", width, height),
            Self::create_output_texture(&self.device, "YUV output B", width, height),
        ];
        for tex in &self.output_textures {
            assert!(tex.usage().contains(wgpu::TextureUsages::STORAGE_BINDING));
        }

        self.readback_bytes_per_row = ((width * 4).div_ceil(256) * 256) as u64;
        let staging_size = self.readback_bytes_per_row * height as u64;

        self.staging_buffers = [
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback A"),
                size: staging_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("YUV readback B"),
                size: staging_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        ];

        let yuyv_padded_len = yuyv_row_stride * height as usize;
        self.yuyv_padded.resize(yuyv_padded_len, 0);

        self.pending = 0;
        self.ready = 1;
        self.initialized = false;

        let mut params_data = [0u8; 16];
        params_data[..4].copy_from_slice(&width.to_le_bytes());
        params_data[4..8].copy_from_slice(&height.to_le_bytes());
        self.queue.write_buffer(&self.params_buffer, 0, &params_data);

        let yuyv_view = self.yuyv_input.create_view(&wgpu::TextureViewDescriptor::default());
        let out_view_0 = self.output_textures[0].create_view(&wgpu::TextureViewDescriptor::default());
        let out_view_1 = self.output_textures[1].create_view(&wgpu::TextureViewDescriptor::default());

        self.bind_groups = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV decode bind group 0"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&yuyv_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&out_view_0) },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("YUV decode bind group 1"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&yuyv_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.params_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&out_view_1) },
                ],
            }),
        ];

        Ok(())
    }

    pub fn output_texture(&self, index: usize) -> &wgpu::Texture {
        &self.output_textures[index]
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

    /// 校验 Scalar / SIMD / Nokhwa 三个 CPU 路径输出一致。
    fn check_stripe_cpu(width: usize, height: usize, stripe_width: usize) {
        let yuyv = make_stripe_yuyv(width, height, stripe_width);
        let n = width * height;

        let mut scalar_out = vec![egui::Color32::BLACK; n];
        decode_yuyv_to_color32_scalar(&yuyv, &mut scalar_out, width, height);

        let mut simd_out = vec![egui::Color32::BLACK; n];
        decode_yuyv_to_color32_simd(&yuyv, &mut simd_out, width, height);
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
        let nokhwa_rgb = buffer
            .decode_image::<nokhwa::pixel_format::RgbFormat>()
            .unwrap()
            .to_vec();
        let mut nokhwa_out = vec![egui::Color32::BLACK; n];
        rgb_to_color32(&nokhwa_rgb, &mut nokhwa_out);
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
        let n = width * height;

        let mut scalar_out = vec![egui::Color32::BLACK; n];
        decode_yuyv_to_color32_scalar(&yuyv, &mut scalar_out, width, height);

        let mut simd_out = vec![egui::Color32::BLACK; n];
        decode_yuyv_to_color32_simd(&yuyv, &mut simd_out, width, height);

        assert_eq!(scalar_out, simd_out, "Scalar and SIMD outputs must match");
    }

    #[test]
    fn test_nokhwa_vs_scalar() {
        let width = 4usize;
        let height = 2usize;
        let yuyv = make_test_yuyv(width, height);
        let n = width * height;

        let mut scalar_out = vec![egui::Color32::BLACK; n];
        decode_yuyv_to_color32_scalar(&yuyv, &mut scalar_out, width, height);

        let buffer = nokhwa::Buffer::new(
            nokhwa::utils::Resolution::new(width as u32, height as u32),
            &yuyv,
            nokhwa::utils::FrameFormat::YUYV,
        );
        let nokhwa_rgb = buffer.decode_image::<nokhwa::pixel_format::RgbFormat>().unwrap().to_vec();
        let mut nokhwa_out = vec![egui::Color32::BLACK; n];
        rgb_to_color32(&nokhwa_rgb, &mut nokhwa_out);

        assert_eq!(scalar_out, nokhwa_out, "Scalar and Nokhwa outputs must match");
    }

    #[test]
    fn test_gpu_vs_scalar() {
        let width = 4u32;
        let height = 2u32;
        let yuyv = make_test_yuyv(width as usize, height as usize);
        let n = (width * height) as usize;

        let mut scalar_out = vec![egui::Color32::BLACK; n];
        decode_yuyv_to_color32_scalar(&yuyv, &mut scalar_out, width as usize, height as usize);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to get adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .expect("Failed to get device");

        let mut gpu_decoder = GpuDecoder::new(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
            true,
        );
        let _ = gpu_decoder.decode(&yuyv, width, height).expect("GPU warmup");
        let gpu_img2 = gpu_decoder.decode(&yuyv, width, height).expect("GPU decode");

        assert_eq!(scalar_out, gpu_img2.pixels.unwrap(), "Scalar and GPU outputs must match");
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
            true,
        );

        for (width, height, stripe_width) in [
            (32u32, 8u32, 4usize),
            (32, 8, 1),
            (18, 6, 4),
            (16, 16, 2),
        ] {
            let yuyv = make_stripe_yuyv(width as usize, height as usize, stripe_width);
            let n = (width * height) as usize;
            let mut scalar_out = vec![egui::Color32::BLACK; n];
            decode_yuyv_to_color32_scalar(
                &yuyv,
                &mut scalar_out,
                width as usize,
                height as usize,
            );

            let _ = gpu_decoder.decode(&yuyv, width, height).expect("warmup");
            let gpu_img = gpu_decoder.decode(&yuyv, width, height).expect("GPU decode");
            assert_eq!(
                scalar_out, gpu_img.pixels.unwrap(),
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
        let n = width * height;
        let mut scalar_out = vec![egui::Color32::BLACK; n];
        let mut simd_out = vec![egui::Color32::BLACK; n];

        decode_yuyv_to_color32_scalar(&yuyv, &mut scalar_out, width, height);
        decode_yuyv_to_color32_simd(&yuyv, &mut simd_out, width, height);
        assert_eq!(scalar_out, simd_out, "1280x720 SIMD mismatch");

        let iters: u32 = if cfg!(debug_assertions) { 10 } else { 50 };

        let start = std::time::Instant::now();
        for _ in 0..iters {
            decode_yuyv_to_color32_scalar(&yuyv, &mut scalar_out, width, height);
        }
        let scalar_time = start.elapsed().as_secs_f64() / iters as f64;

        let start = std::time::Instant::now();
        for _ in 0..iters {
            decode_yuyv_to_color32_simd(&yuyv, &mut simd_out, width, height);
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
            true,
        );

        let width = 640u32;
        let height = 480u32;
        let yuyv = make_stripe_yuyv(width as usize, height as usize, 8);

        // 预热：双缓冲首帧返回占位，先提交一帧再开始计时。
        let _ = gpu_decoder.decode(&yuyv, width, height).expect("GPU warmup");

        let iters: u32 = if cfg!(debug_assertions) { 10 } else { 100 };
        let start = std::time::Instant::now();
        for _ in 0..iters {
            let result = gpu_decoder.decode(&yuyv, width, height).expect("GPU decode failed");
            std::hint::black_box(&result);
        }
        let elapsed = start.elapsed().as_secs_f64() / iters as f64;
        eprintln!("GPU decode 640x480: {:.3} ms/frame", elapsed * 1000.0);
    }
}
