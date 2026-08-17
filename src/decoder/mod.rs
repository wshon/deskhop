pub mod scalar;
pub mod simd;
pub mod gpu;

pub use scalar::decode_yuyv_to_color32_scalar;
pub use simd::decode_yuyv_to_color32_simd;
pub use gpu::GpuDecoder;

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

/// 尾部宏像素解码：处理不足 4 个宏像素的剩余部分，scalar 和 SIMD 共用。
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
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if self.kind == Decoder::Gpu {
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
        match self.kind {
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

    pub fn rgb_to_pixels(rgb: &[u8]) -> Vec<egui::Color32> {
        let n = rgb.len() / 3;
        let mut pixels = vec![egui::Color32::BLACK; n];
        rgb_to_color32(rgb, &mut pixels);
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
}
