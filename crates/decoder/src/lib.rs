pub mod scalar;
pub mod simd;
pub mod gpu;
pub mod nv12;
pub mod pack;

pub use scalar::decode_yuyv_to_color32_scalar;
pub use simd::decode_yuyv_to_color32_simd;
pub use gpu::GpuDecoder;
pub use nv12::{decode_nv12_to_color32_scalar, decode_nv12_to_color32_simd};
pub use pack::{bgr_to_color32_simd, rgb_to_color32_simd};

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Decoder {
    Nokhwa,
    Scalar,
    Simd,
    Gpu,
}

impl Decoder {
    pub fn to_u8(self) -> u8 {
        self as u8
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

/// 摄像头交付的像素格式（格式×实现矩阵的"格式"轴）。
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelFormat {
    Yuyv,
    Nv12,
    Jpeg,
    Rgb,
    Bgr,
}

impl PixelFormat {
    pub const ALL: [PixelFormat; 5] = [
        PixelFormat::Yuyv,
        PixelFormat::Nv12,
        PixelFormat::Jpeg,
        PixelFormat::Rgb,
        PixelFormat::Bgr,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::Yuyv => "YUYV",
            PixelFormat::Nv12 => "NV12",
            PixelFormat::Jpeg => "MJPEG",
            PixelFormat::Rgb => "RAWRGB",
            PixelFormat::Bgr => "RAWBGR",
        }
    }

    /// 自动选择优先级（小者优先）：零拷贝 YUV 最快，打包 RGB 次之，MJPEG 解码最重。
    pub fn priority(self) -> u8 {
        match self {
            PixelFormat::Yuyv => 0,
            PixelFormat::Nv12 => 1,
            PixelFormat::Bgr => 2,
            PixelFormat::Rgb => 3,
            PixelFormat::Jpeg => 4,
        }
    }

    /// 从支持列表中按优先级挑最快格式。
    pub fn preferred(list: &[PixelFormat]) -> Option<PixelFormat> {
        list.iter().copied().min_by_key(|f| f.priority())
    }

    pub fn from_name(name: &str) -> Option<PixelFormat> {
        match name.to_ascii_lowercase().as_str() {
            "yuyv" => Some(PixelFormat::Yuyv),
            "nv12" => Some(PixelFormat::Nv12),
            "mjpeg" | "jpeg" => Some(PixelFormat::Jpeg),
            "rgb" | "rawrgb" => Some(PixelFormat::Rgb),
            "bgr" | "rawbgr" => Some(PixelFormat::Bgr),
            _ => None,
        }
    }

    pub fn from_nokhwa(ff: nokhwa::utils::FrameFormat) -> Option<PixelFormat> {
        use nokhwa::utils::FrameFormat::*;
        match ff {
            YUYV => Some(PixelFormat::Yuyv),
            NV12 => Some(PixelFormat::Nv12),
            MJPEG => Some(PixelFormat::Jpeg),
            RAWBGR => Some(PixelFormat::Bgr),
            _ => None,
        }
    }

    pub fn to_nokhwa(self) -> Option<nokhwa::utils::FrameFormat> {
        use nokhwa::utils::FrameFormat::*;
        match self {
            PixelFormat::Yuyv => Some(YUYV),
            PixelFormat::Nv12 => Some(NV12),
            PixelFormat::Jpeg => Some(MJPEG),
            PixelFormat::Bgr => Some(RAWBGR),
            PixelFormat::Rgb => None,
        }
    }

    /// 该格式可用的解码实现（矩阵的"格式→实现"边）。
    pub fn supported_decoders(self) -> &'static [Decoder] {
        match self {
            PixelFormat::Yuyv => &[Decoder::Simd, Decoder::Gpu, Decoder::Scalar, Decoder::Nokhwa],
            PixelFormat::Nv12 => &[Decoder::Simd, Decoder::Scalar, Decoder::Nokhwa],
            PixelFormat::Jpeg => &[Decoder::Simd, Decoder::Scalar, Decoder::Nokhwa],
            PixelFormat::Rgb | PixelFormat::Bgr => {
                &[Decoder::Simd, Decoder::Scalar, Decoder::Nokhwa, Decoder::Gpu]
            }
        }
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

impl Decoder {
    /// 该实现是否支持给定格式。
    pub fn supports(self, format: PixelFormat) -> bool {
        format.supported_decoders().contains(&self)
    }

    /// 该实现在给定格式上实际生效的实现：不支持时按支持列表首位回退
    /// （如 GPU 遇 NV12/MJPEG 回退 SIMD）。
    pub fn effective_for(self, format: PixelFormat) -> Decoder {
        if self.supports(format) {
            self
        } else {
            format.supported_decoders()[0]
        }
    }
}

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

pub fn decode_yuyv_tail(
    src: &[u8],
    pixels: &mut [egui::Color32],
    src_idx: &mut usize,
    dst_idx: &mut usize,
    pixel_count: usize,
) {
    while *dst_idx < pixel_count && *src_idx + 4 <= src.len() {
        let y0 = src[*src_idx] as i32;
        let u = src[*src_idx + 1] as i32;
        let y1 = src[*src_idx + 2] as i32;
        let v = src[*src_idx + 3] as i32;
        *src_idx += 4;

        let c298 = (y0 - 16) * 298;
        let d = u - 128;
        let e = v - 128;

        let r = ((c298 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
        let g = ((c298 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
        let b = ((c298 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
        pixels[*dst_idx] = egui::Color32::from_rgb(r as u8, g as u8, b as u8);
        *dst_idx += 1;

        if *dst_idx >= pixel_count {
            break;
        }

        let c2982 = (y1 - 16) * 298;
        let r2 = ((c2982 + 409 * e + 128) >> 8).clamp(0, 255) as u32;
        let g2 = ((c2982 - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u32;
        let b2 = ((c2982 + 516 * d + 128) >> 8).clamp(0, 255) as u32;
        pixels[*dst_idx] = egui::Color32::from_rgb(r2 as u8, g2 as u8, b2 as u8);
        *dst_idx += 1;
    }
}

pub enum DecodeResult {
    Pixels(Vec<egui::Color32>),
    GpuTexture { texture_index: usize, resized: bool },
}

/// 相机帧原始负载，按摄像头实际交付格式区分。
pub enum FramePayload {
    Yuyv(Vec<u8>),
    Nv12(Vec<u8>),
    Jpeg(Vec<u8>),
    Rgb(Vec<u8>),
    Bgr(Vec<u8>),
}

impl FramePayload {
    pub fn format(&self) -> PixelFormat {
        match self {
            FramePayload::Yuyv(_) => PixelFormat::Yuyv,
            FramePayload::Nv12(_) => PixelFormat::Nv12,
            FramePayload::Jpeg(_) => PixelFormat::Jpeg,
            FramePayload::Rgb(_) => PixelFormat::Rgb,
            FramePayload::Bgr(_) => PixelFormat::Bgr,
        }
    }

    pub fn name(&self) -> &'static str {
        self.format().name()
    }

    pub fn bytes(&self) -> &[u8] {
        match self {
            FramePayload::Yuyv(b)
            | FramePayload::Nv12(b)
            | FramePayload::Jpeg(b)
            | FramePayload::Rgb(b)
            | FramePayload::Bgr(b) => b,
        }
    }
}

pub struct FrameDecoder {
    kind: Decoder,
    gpu: Option<GpuDecoder>,
    rgb_buf: Vec<u8>,
}

impl FrameDecoder {
    pub fn new(kind: Decoder) -> Self {
        Self {
            kind,
            gpu: None,
            rgb_buf: Vec::new(),
        }
    }

    pub fn set_kind(&mut self, kind: Decoder) {
        self.kind = kind;
    }

    pub fn init_gpu(
        &mut self,
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        readback: bool,
    ) {
        self.gpu = Some(GpuDecoder::new(device, queue, readback));
    }

    pub fn has_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn output_texture(&self, index: usize) -> Option<&wgpu::Texture> {
        self.gpu.as_ref().map(|g| g.output_texture(index))
    }

    pub fn decode_yuyv(&mut self, yuyv: &[u8], width: u32, height: u32) -> DecodeResult {
        let kind = self.kind.effective_for(PixelFormat::Yuyv);
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if kind == Decoder::Gpu {
            let gpu_dec = self.gpu.as_mut().expect("GPU decoder未初始化，请先调用 init_gpu()");
            return match gpu_dec.decode(yuyv, width, height) {
                Ok(result) => {
                    if let Some(px) = result.pixels {
                        DecodeResult::Pixels(px)
                    } else if let Some(idx) = result.texture_index {
                        DecodeResult::GpuTexture {
                            texture_index: idx,
                            resized: result.resized,
                        }
                    } else {
                        DecodeResult::Pixels(vec![egui::Color32::BLACK; n])
                    }
                }
                Err(_) => DecodeResult::Pixels(vec![egui::Color32::BLACK; n]),
            };
        }
        let mut pixels = vec![egui::Color32::BLACK; n];
        match kind {
            Decoder::Scalar => decode_yuyv_to_color32_scalar(yuyv, &mut pixels, w, h),
            Decoder::Simd => decode_yuyv_to_color32_simd(yuyv, &mut pixels, w, h),
            Decoder::Nokhwa => {
                self.rgb_buf.resize(n * 3, 0);
                let _ = nokhwa::utils::buf_yuyv422_to_rgb(yuyv, &mut self.rgb_buf, false);
                rgb_to_color32(&self.rgb_buf, &mut pixels);
            }
            _ => unreachable!(),
        }
        DecodeResult::Pixels(pixels)
    }

    /// 按帧负载格式统一分发解码：格式×实现矩阵查表（见
    /// `PixelFormat::supported_decoders`），所选实现不支持该格式时自动回退
    /// （如 GPU 遇 NV12/MJPEG 回退 SIMD）。
    pub fn decode_frame(&mut self, payload: &FramePayload, width: u32, height: u32) -> DecodeResult {
        match payload {
            FramePayload::Yuyv(bytes) => self.decode_yuyv(bytes, width, height),
            FramePayload::Nv12(bytes) => self.decode_nv12(bytes, width, height),
            FramePayload::Jpeg(bytes) => self.decode_jpeg(bytes, width, height),
            FramePayload::Rgb(bytes) => self.decode_rgb(bytes),
            FramePayload::Bgr(bytes) => self.decode_bgr(bytes),
        }
    }

    fn decode_nv12(&mut self, nv12: &[u8], width: u32, height: u32) -> DecodeResult {
        let kind = self.kind.effective_for(PixelFormat::Nv12);
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        let mut pixels = vec![egui::Color32::BLACK; n];
        match kind {
            Decoder::Scalar => decode_nv12_to_color32_scalar(nv12, &mut pixels, w, h),
            Decoder::Simd => decode_nv12_to_color32_simd(nv12, &mut pixels, w, h),
            Decoder::Nokhwa => {
                self.rgb_buf.resize(n * 3, 0);
                if nokhwa::utils::buf_nv12_to_rgb(
                    nokhwa::utils::Resolution::new(width, height),
                    nv12,
                    &mut self.rgb_buf,
                    false,
                )
                .is_ok()
                {
                    rgb_to_color32(&self.rgb_buf, &mut pixels);
                }
            }
            _ => unreachable!(),
        }
        DecodeResult::Pixels(pixels)
    }

    fn decode_jpeg(&mut self, jpeg: &[u8], width: u32, height: u32) -> DecodeResult {
        let kind = self.kind.effective_for(PixelFormat::Jpeg);
        let n = (width as usize) * (height as usize);
        let mut pixels = vec![egui::Color32::BLACK; n];
        let rgb: Result<Vec<u8>, String> = match kind {
            Decoder::Nokhwa => nokhwa::Buffer::new(
                nokhwa::utils::Resolution::new(width, height),
                jpeg,
                nokhwa::utils::FrameFormat::MJPEG,
            )
            .decode_image::<nokhwa::pixel_format::RgbFormat>()
            .map(|img| img.to_vec())
            .map_err(|e| e.to_string()),
            _ => std::panic::catch_unwind(|| {
                let mut dec = zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(jpeg));
                dec.decode()
            })
            .unwrap_or_else(|_| Err(zune_jpeg::errors::DecodeErrors::FormatStatic("decoder panicked")))
            .map_err(|e| e.to_string()),
        };
        match rgb {
            Ok(rgb) => {
                self.rgb_buf.clear();
                self.rgb_buf.extend_from_slice(&rgb);
                rgb_to_color32_simd(&self.rgb_buf, &mut pixels);
            }
            Err(e) => eprintln!("MJPEG decode failed: {e}"),
        }
        DecodeResult::Pixels(pixels)
    }

    fn decode_rgb(&mut self, rgb: &[u8]) -> DecodeResult {
        let kind = self.kind.effective_for(PixelFormat::Rgb);
        let n = rgb.len() / 3;
        let mut pixels = vec![egui::Color32::BLACK; n];
        if kind == Decoder::Scalar {
            rgb_to_color32(rgb, &mut pixels);
        } else {
            rgb_to_color32_simd(rgb, &mut pixels);
        }
        DecodeResult::Pixels(pixels)
    }

    fn decode_bgr(&mut self, bgr: &[u8]) -> DecodeResult {
        let kind = self.kind.effective_for(PixelFormat::Bgr);
        let n = bgr.len() / 3;
        let mut pixels = vec![egui::Color32::BLACK; n];
        if kind == Decoder::Scalar {
            bgr_to_color32(bgr, &mut pixels);
        } else {
            bgr_to_color32_simd(bgr, &mut pixels);
        }
        DecodeResult::Pixels(pixels)
    }

    pub fn rgb_to_pixels(rgb: &[u8]) -> Vec<egui::Color32> {
        let n = rgb.len() / 3;
        let mut pixels = vec![egui::Color32::BLACK; n];
        rgb_to_color32_simd(rgb, &mut pixels);
        pixels
    }

    pub fn bgr_to_pixels(bgr: &[u8]) -> Vec<egui::Color32> {
        let n = bgr.len() / 3;
        let mut pixels = vec![egui::Color32::BLACK; n];
        bgr_to_color32_simd(bgr, &mut pixels);
        pixels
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

    fn make_stripe_yuyv(width: usize, height: usize, stripe_width: usize) -> Vec<u8> {
        const COLORS: [(u8, u8, u8); 5] = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
            (0, 0, 0),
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

    #[test]
    fn test_stripe_cpu_consistency() {
        check_stripe_cpu(32, 8, 4);
        check_stripe_cpu(32, 8, 2);
        check_stripe_cpu(32, 8, 1);
        check_stripe_cpu(18, 6, 4);
        check_stripe_cpu(16, 32, 4);
        check_stripe_cpu(8, 8, 5);
    }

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

    const PACK_COLORS: [(u8, u8, u8); 5] = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 255),
        (0, 0, 0),
    ];

    fn make_stripe_nv12(width: usize, height: usize, stripe_width: usize) -> Vec<u8> {
        assert!(width % 2 == 0 && height % 2 == 0, "NV12 requires even dims");
        let stripe_width = stripe_width.max(1);
        let mut data = vec![0u8; width * height * 3 / 2];
        let y_section = width * height;
        for r in 0..height {
            for c in 0..width {
                let (rr, gg, bb) = PACK_COLORS[(c / stripe_width) % PACK_COLORS.len()];
                let (y, _, _) = rgb_to_yuv(rr, gg, bb);
                data[r * width + c] = y;
            }
        }
        for r in (0..height).step_by(2) {
            for c in (0..width).step_by(2) {
                let (r0, g0, b0) = PACK_COLORS[(c / stripe_width) % PACK_COLORS.len()];
                let (r1, g1, b1) = PACK_COLORS[((c + 1) / stripe_width) % PACK_COLORS.len()];
                let (r2, g2, b2) = PACK_COLORS[(c / stripe_width) % PACK_COLORS.len()];
                let (r3, g3, b3) = PACK_COLORS[((c + 1) / stripe_width) % PACK_COLORS.len()];
                let avg = (
                    ((r0 as u32 + r1 as u32 + r2 as u32 + r3 as u32) / 4) as u8,
                    ((g0 as u32 + g1 as u32 + g2 as u32 + g3 as u32) / 4) as u8,
                    ((b0 as u32 + b1 as u32 + b2 as u32 + b3 as u32) / 4) as u8,
                );
                let (_, u, v) = rgb_to_yuv(avg.0, avg.1, avg.2);
                let uv = y_section + (r / 2) * width + c;
                data[uv] = u;
                data[uv + 1] = v;
            }
        }
        data
    }

    fn check_nv12_cpu(width: usize, height: usize, stripe_width: usize) {
        let nv12 = make_stripe_nv12(width, height, stripe_width);
        let n = width * height;
        let mut scalar_out = vec![egui::Color32::BLACK; n];
        decode_nv12_to_color32_scalar(&nv12, &mut scalar_out, width, height);
        let mut simd_out = vec![egui::Color32::BLACK; n];
        decode_nv12_to_color32_simd(&nv12, &mut simd_out, width, height);
        assert_eq!(
            scalar_out, simd_out,
            "NV12 SIMD mismatch @ {}x{} stripe={}",
            width, height, stripe_width
        );

        let mut nokhwa_rgb = vec![0u8; n * 3];
        nokhwa::utils::buf_nv12_to_rgb(
            nokhwa::utils::Resolution::new(width as u32, height as u32),
            &nv12,
            &mut nokhwa_rgb,
            false,
        )
        .unwrap();
        let mut nokhwa_out = vec![egui::Color32::BLACK; n];
        rgb_to_color32(&nokhwa_rgb, &mut nokhwa_out);
        assert_eq!(
            scalar_out, nokhwa_out,
            "NV12 nokhwa mismatch @ {}x{} stripe={}",
            width, height, stripe_width
        );
    }

    #[test]
    fn test_nv12_consistency() {
        check_nv12_cpu(32, 8, 4);
        check_nv12_cpu(18, 6, 4);
        check_nv12_cpu(16, 32, 2);
        check_nv12_cpu(8, 8, 5);
        check_nv12_cpu(30, 10, 3);
    }

    fn make_rgb_pattern(width: usize, height: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; width * height * 3];
        for i in 0..width * height {
            rgb[i * 3] = (i * 7) as u8;
            rgb[i * 3 + 1] = (i * 13) as u8;
            rgb[i * 3 + 2] = (i * 29) as u8;
        }
        rgb
    }

    #[test]
    fn test_rgb_pack_consistency() {
        for (w, h) in [(37usize, 13usize), (8, 4), (33, 9), (40, 20)] {
            let rgb = make_rgb_pattern(w, h);
            let n = w * h;
            let mut scalar_out = vec![egui::Color32::BLACK; n];
            rgb_to_color32(&rgb, &mut scalar_out);
            let mut simd_out = vec![egui::Color32::BLACK; n];
            rgb_to_color32_simd(&rgb, &mut simd_out);
            assert_eq!(scalar_out, simd_out, "RGB pack mismatch @ {}x{}", w, h);
            assert!(simd_out.iter().all(|p| p.a() == 255));
        }
    }

    #[test]
    fn test_bgr_pack_consistency() {
        for (w, h) in [(37usize, 13usize), (8, 4), (40, 20)] {
            let rgb = make_rgb_pattern(w, h);
            let bgr: Vec<u8> = rgb.chunks(3).flat_map(|p| [p[2], p[1], p[0]]).collect();
            let n = w * h;
            let mut scalar_out = vec![egui::Color32::BLACK; n];
            bgr_to_color32(&bgr, &mut scalar_out);
            let mut simd_out = vec![egui::Color32::BLACK; n];
            bgr_to_color32_simd(&bgr, &mut simd_out);
            assert_eq!(scalar_out, simd_out, "BGR pack mismatch @ {}x{}", w, h);
        }
    }

    #[test]
    fn test_bgr_vs_nokhwa() {
        let (w, h) = (32usize, 16usize);
        let rgb = make_rgb_pattern(w, h);
        let bgr: Vec<u8> = rgb.chunks(3).flat_map(|p| [p[2], p[1], p[0]]).collect();
        let mut nokhwa_rgb = vec![0u8; w * h * 3];
        nokhwa::utils::buf_bgr_to_rgb(
            nokhwa::utils::Resolution::new(w as u32, h as u32),
            &bgr,
            &mut nokhwa_rgb,
        )
        .unwrap();
        let n = w * h;
        let mut nokhwa_out = vec![egui::Color32::BLACK; n];
        rgb_to_color32(&nokhwa_rgb, &mut nokhwa_out);
        let mut mine = vec![egui::Color32::BLACK; n];
        bgr_to_color32_simd(&bgr, &mut mine);
        assert_eq!(mine, nokhwa_out, "BGR vs nokhwa mismatch");
    }

    fn make_jpeg_fixture(width: u32, height: u32) -> Vec<u8> {
        let mut rgb = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let (r, g, b) = PACK_COLORS[(x / 16) as usize % PACK_COLORS.len()];
                let i = ((y * width + x) * 3) as usize;
                rgb[i] = r;
                rgb[i + 1] = g;
                rgb[i + 2] = b;
            }
        }
        let mut out = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
        encoder
            .encode(&rgb, width, height, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    fn assert_rgb_close(a: &[u8], b: &[u8], max_diff: i32, max_mean: f64) {
        assert_eq!(a.len(), b.len());
        let mut total: i64 = 0;
        for (x, y) in a.iter().zip(b.iter()) {
            let d = (*x as i32 - *y as i32).abs();
            assert!(d <= max_diff, "channel diff {d} > {max_diff}");
            total += d as i64;
        }
        let mean = total as f64 / a.len() as f64;
        assert!(mean <= max_mean, "mean diff {mean} > {max_mean}");
    }

    #[test]
    fn test_jpeg_decode_consistency() {
        let (w, h) = (64u32, 48u32);
        let jpeg = make_jpeg_fixture(w, h);
        let n = (w * h) as usize;

        let mut zune_dec =
            zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(&jpeg));
        let zune_rgb = zune_dec.decode().unwrap();
        assert_eq!(zune_rgb.len(), n * 3);
        assert_eq!(zune_dec.info().unwrap().width as u32, w);
        assert_eq!(zune_dec.info().unwrap().height as u32, h);

        let moz_rgb = nokhwa::Buffer::new(
            nokhwa::utils::Resolution::new(w, h),
            &jpeg,
            nokhwa::utils::FrameFormat::MJPEG,
        )
        .decode_image::<nokhwa::pixel_format::RgbFormat>()
        .unwrap()
        .to_vec();
        assert_rgb_close(&zune_rgb, &moz_rgb, 20, 4.0);

        let mut scalar_px = vec![egui::Color32::BLACK; n];
        rgb_to_color32(&zune_rgb, &mut scalar_px);
        let mut simd_px = vec![egui::Color32::BLACK; n];
        rgb_to_color32_simd(&zune_rgb, &mut simd_px);
        assert_eq!(scalar_px, simd_px, "JPEG pack mismatch");

        let mut fd = FrameDecoder::new(Decoder::Simd);
        match fd.decode_frame(&FramePayload::Jpeg(jpeg.clone()), w, h) {
            DecodeResult::Pixels(px) => {
                assert_eq!(px.len(), n);
                assert_ne!(px, vec![egui::Color32::BLACK; n]);
            }
            _ => panic!("jpeg decode should produce Pixels"),
        }
    }

    #[test]
    fn test_format_decoder_matrix() {
        use PixelFormat::*;
        for d in [Decoder::Scalar, Decoder::Simd, Decoder::Gpu, Decoder::Nokhwa] {
            assert!(d.supports(Yuyv), "YUYV should support {d}");
            assert_eq!(d.effective_for(Yuyv), d);
        }
        assert!(!Decoder::Gpu.supports(Nv12));
        assert_eq!(Decoder::Gpu.effective_for(Nv12), Decoder::Simd);
        assert_eq!(Decoder::Gpu.effective_for(Jpeg), Decoder::Simd);
        assert_eq!(PixelFormat::preferred(&[Jpeg, Nv12, Bgr]), Some(Nv12));
        assert_eq!(PixelFormat::preferred(&[Jpeg, Rgb]), Some(Rgb));
        assert_eq!(PixelFormat::preferred(&[]), None);
        for f in PixelFormat::ALL {
            if let Some(ff) = f.to_nokhwa() {
                assert_eq!(PixelFormat::from_nokhwa(ff), Some(f));
            }
        }
    }

    #[test]
    fn test_nv12_perf_smoke() {
        let width = 1280usize;
        let height = 720usize;
        let nv12 = make_stripe_nv12(width, height, 8);
        let n = width * height;
        let mut scalar_out = vec![egui::Color32::BLACK; n];
        let mut simd_out = vec![egui::Color32::BLACK; n];

        decode_nv12_to_color32_scalar(&nv12, &mut scalar_out, width, height);
        decode_nv12_to_color32_simd(&nv12, &mut simd_out, width, height);
        assert_eq!(scalar_out, simd_out, "1280x720 NV12 SIMD mismatch");

        let iters: u32 = if cfg!(debug_assertions) { 10 } else { 50 };

        let start = std::time::Instant::now();
        for _ in 0..iters {
            decode_nv12_to_color32_scalar(&nv12, &mut scalar_out, width, height);
        }
        let scalar_time = start.elapsed().as_secs_f64() / iters as f64;

        let start = std::time::Instant::now();
        for _ in 0..iters {
            decode_nv12_to_color32_simd(&nv12, &mut simd_out, width, height);
        }
        let simd_time = start.elapsed().as_secs_f64() / iters as f64;

        eprintln!(
            "NV12 1280x720 scalar: {:.3} ms, simd: {:.3} ms, speedup: {:.2}x",
            scalar_time * 1000.0,
            simd_time * 1000.0,
            scalar_time / simd_time
        );
        #[cfg(not(debug_assertions))]
        assert!(
            simd_time < scalar_time,
            "NV12 SIMD should be faster than scalar: scalar={:.3}ms simd={:.3}ms",
            scalar_time * 1000.0,
            simd_time * 1000.0
        );
    }
}
