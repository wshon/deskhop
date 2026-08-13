use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use thiserror::Error;

use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat};
use nokhwa::Camera;
use wgpu::*;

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

#[inline]
pub fn decode_yuyv_to_rgb_scalar(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    let pixel_count = width * height;
    if dst.len() < pixel_count * 3 {
        return;
    }

    let mut src_idx = 0;
    let mut dst_idx = 0;
    let total_bytes = pixel_count * 3;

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_yuyv_to_rgb_avx2(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    use std::arch::x86_64::*;

    let pixel_count = width * height;
    let total_rgb_bytes = pixel_count * 3;
    let mut src_idx = 0;
    let mut dst_idx = 0;

    while dst_idx + 24 <= total_rgb_bytes && src_idx + 16 <= src.len() {
        let chunk = _mm_loadu_si128(src.as_ptr().add(src_idx) as *const __m128i);
        src_idx += 16;

        let y_shuf = _mm_set_epi8(
            -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
            0i8, 2i8, 4i8, 6i8, 8i8, 10i8, 12i8, 14i8
        );
        let u_shuf = _mm_set_epi8(
            -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
            1i8, 5i8, 9i8, 13i8, -128i8, -128i8, -128i8, -128i8
        );
        let v_shuf = _mm_set_epi8(
            -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
            3i8, 7i8, 11i8, 15i8, -128i8, -128i8, -128i8, -128i8
        );

        let y_shuffled = _mm_shuffle_epi8(chunk, y_shuf);
        let u_shuffled = _mm_shuffle_epi8(chunk, u_shuf);
        let v_shuffled = _mm_shuffle_epi8(chunk, v_shuf);

        let y = _mm_unpacklo_epi8(y_shuffled, _mm_setzero_si128());
        let u = _mm_unpacklo_epi8(u_shuffled, _mm_setzero_si128());
        let v = _mm_unpacklo_epi8(v_shuffled, _mm_setzero_si128());

        let u_pack = _mm_packus_epi16(u, u);
        let v_pack = _mm_packus_epi16(v, v);

        let u_bcast_shuf = _mm_set_epi8(
            -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
            3i8, 3i8, 2i8, 2i8, 1i8, 1i8, 0i8, 0i8
        );
        let v_bcast_shuf = _mm_set_epi8(
            -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8, -128i8,
            3i8, 3i8, 2i8, 2i8, 1i8, 1i8, 0i8, 0i8
        );

        let u_bcast = _mm_shuffle_epi8(u_pack, u_bcast_shuf);
        let v_bcast = _mm_shuffle_epi8(v_pack, v_bcast_shuf);

        let u_vec = _mm_unpacklo_epi8(u_bcast, _mm_setzero_si128());
        let v_vec = _mm_unpacklo_epi8(v_bcast, _mm_setzero_si128());

        let y_sub = _mm_sub_epi16(y, _mm_set1_epi16(16));
        let d = _mm_sub_epi16(u_vec, _mm_set1_epi16(128));
        let e = _mm_sub_epi16(v_vec, _mm_set1_epi16(128));

        let c298 = _mm_mullo_epi16(y_sub, _mm_set1_epi16(298));

        let r = _mm_add_epi16(_mm_add_epi16(c298, _mm_mullo_epi16(e, _mm_set1_epi16(409))), _mm_set1_epi16(128));
        let g = _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(c298, _mm_mullo_epi16(d, _mm_set1_epi16(100))), _mm_mullo_epi16(e, _mm_set1_epi16(208))), _mm_set1_epi16(128));
        let b = _mm_add_epi16(_mm_mullo_epi16(d, _mm_set1_epi16(516)), _mm_add_epi16(c298, _mm_set1_epi16(128)));

        let r_pack = _mm_packus_epi16(r, r);
        let g_pack = _mm_packus_epi16(g, g);
        let b_pack = _mm_packus_epi16(b, b);

        let r_lo = _mm_castsi128_ps(r_pack);
        let g_lo = _mm_castsi128_ps(g_pack);
        let b_lo = _mm_castsi128_ps(b_pack);

        let r0 = _mm_extract_epi8(_mm_castps_si128(r_lo), 0) as u8;
        let g0 = _mm_extract_epi8(_mm_castps_si128(g_lo), 0) as u8;
        let b0 = _mm_extract_epi8(_mm_castps_si128(b_lo), 0) as u8;
        dst[dst_idx] = r0;
        dst[dst_idx + 1] = g0;
        dst[dst_idx + 2] = b0;
        dst_idx += 3;

        let r1 = _mm_extract_epi8(_mm_castps_si128(r_lo), 1) as u8;
        let g1 = _mm_extract_epi8(_mm_castps_si128(g_lo), 1) as u8;
        let b1 = _mm_extract_epi8(_mm_castps_si128(b_lo), 1) as u8;
        dst[dst_idx] = r1;
        dst[dst_idx + 1] = g1;
        dst[dst_idx + 2] = b1;
        dst_idx += 3;

        let r2 = _mm_extract_epi8(_mm_castps_si128(r_lo), 2) as u8;
        let g2 = _mm_extract_epi8(_mm_castps_si128(g_lo), 2) as u8;
        let b2 = _mm_extract_epi8(_mm_castps_si128(b_lo), 2) as u8;
        dst[dst_idx] = r2;
        dst[dst_idx + 1] = g2;
        dst[dst_idx + 2] = b2;
        dst_idx += 3;

        let r3 = _mm_extract_epi8(_mm_castps_si128(r_lo), 3) as u8;
        let g3 = _mm_extract_epi8(_mm_castps_si128(g_lo), 3) as u8;
        let b3 = _mm_extract_epi8(_mm_castps_si128(b_lo), 3) as u8;
        dst[dst_idx] = r3;
        dst[dst_idx + 1] = g3;
        dst[dst_idx + 2] = b3;
        dst_idx += 3;

        let r4 = _mm_extract_epi8(_mm_castps_si128(r_lo), 4) as u8;
        let g4 = _mm_extract_epi8(_mm_castps_si128(g_lo), 4) as u8;
        let b4 = _mm_extract_epi8(_mm_castps_si128(b_lo), 4) as u8;
        dst[dst_idx] = r4;
        dst[dst_idx + 1] = g4;
        dst[dst_idx + 2] = b4;
        dst_idx += 3;

        let r5 = _mm_extract_epi8(_mm_castps_si128(r_lo), 5) as u8;
        let g5 = _mm_extract_epi8(_mm_castps_si128(g_lo), 5) as u8;
        let b5 = _mm_extract_epi8(_mm_castps_si128(b_lo), 5) as u8;
        dst[dst_idx] = r5;
        dst[dst_idx + 1] = g5;
        dst[dst_idx + 2] = b5;
        dst_idx += 3;

        let r6 = _mm_extract_epi8(_mm_castps_si128(r_lo), 6) as u8;
        let g6 = _mm_extract_epi8(_mm_castps_si128(g_lo), 6) as u8;
        let b6 = _mm_extract_epi8(_mm_castps_si128(b_lo), 6) as u8;
        dst[dst_idx] = r6;
        dst[dst_idx + 1] = g6;
        dst[dst_idx + 2] = b6;
        dst_idx += 3;

        let r7 = _mm_extract_epi8(_mm_castps_si128(r_lo), 7) as u8;
        let g7 = _mm_extract_epi8(_mm_castps_si128(g_lo), 7) as u8;
        let b7 = _mm_extract_epi8(_mm_castps_si128(b_lo), 7) as u8;
        dst[dst_idx] = r7;
        dst[dst_idx + 1] = g7;
        dst[dst_idx + 2] = b7;
        dst_idx += 3;
    }

    if dst_idx < total_rgb_bytes {
        decode_yuyv_to_rgb_scalar(&src[src_idx..], &mut dst[dst_idx..], width, height);
    }
}

pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
    decoder: Decoder,
    avx2_available: bool,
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
        eprintln!("Camera format: {:?} {}x{} decoder={:?}", format.format(), width, height, decoder);
        if let Ok(formats) = &supported {
            eprintln!("Supported formats: {:?}", formats);
        }

        Ok(Self {
            camera,
            width,
            height,
            decoder,
            avx2_available: is_x86_feature_detected!("avx2"),
        })
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn decoder(&self) -> Decoder {
        self.decoder
    }

    pub fn next_frame(&mut self) -> Result<Frame, CameraError> {
        let t0 = Instant::now();
        let buffer = self
            .camera
            .frame()
            .map_err(|e| CameraError::FrameError(e.to_string()))?;
        let frame_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let _t1 = Instant::now();

        let width = self.width as usize;
        let height = self.height as usize;
        let expected_len = width * height * 2;
        let raw = buffer.buffer();

        if raw.len() < expected_len {
            return Err(CameraError::FrameError(format!(
                "buffer too small: {} < {}",
                raw.len(),
                expected_len
            )));
        }

        let mut rgb = vec![0u8; width * height * 3];
        let mut raw_yuyv = None;

        let decode_t0 = Instant::now();
        match self.decoder {
            Decoder::Nokhwa => {
                let decoded = buffer
                    .decode_image::<RgbFormat>()
                    .map_err(|e| CameraError::FrameError(e.to_string()))?;
                rgb = decoded.to_vec();
            }
            Decoder::Scalar => {
                decode_yuyv_to_rgb_scalar(raw, &mut rgb, width, height);
            }
            Decoder::Simd => {
                decode_yuyv_to_rgb_simd(raw, &mut rgb, width, height, self.avx2_available);
            }
            Decoder::Gpu => {
                raw_yuyv = Some(raw.to_vec());
                rgb.clear();
            }
        }
        let decode_ms = decode_t0.elapsed().as_secs_f32() * 1000.0;

        let t2 = Instant::now();
        let data = rgb;
        let copy_ms = t2.elapsed().as_secs_f32() * 1000.0;

        eprintln!("camera timing: decoder={} frame={:.1}ms decode={:.1}ms copy={:.1}ms total={:.1}ms",
            self.decoder, frame_ms, decode_ms, copy_ms,
            frame_ms + decode_ms + copy_ms
        );

        Ok(Frame {
            data,
            width: self.width,
            height: self.height,
            raw_yuyv,
        })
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

    pub fn to_vec(&self) -> Vec<u8> {
        self.data.clone()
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
    buffers: [Option<Arc<TimestampedFrame>>; 2],
    write_index: usize,
}

impl SwapBuffer {
    pub fn new() -> Self {
        Self {
            buffers: [None, None],
            write_index: 0,
        }
    }

    pub fn write(&mut self, frame: Arc<TimestampedFrame>) {
        self.buffers[self.write_index] = Some(frame);
        self.write_index ^= 1;
    }

    pub fn read(&self) -> Option<Arc<TimestampedFrame>> {
        let read_idx = self.write_index ^ 1;
        self.buffers[read_idx].clone()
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

    pub fn write(&self, frame: Arc<TimestampedFrame>) {
        self.inner.lock().unwrap().write(frame);
    }

    pub fn read(&self) -> Option<Arc<TimestampedFrame>> {
        self.inner.lock().unwrap().read()
    }
}

pub struct TimestampedFrame {
    pub frame: Arc<egui::ColorImage>,
    pub raw_yuyv: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub capture_time: Instant,
}

pub struct GpuDecoder {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    y_texture: wgpu::Texture,
    uv_texture: wgpu::Texture,
    sampler: wgpu::Sampler,
    width: u32,
    height: u32,
    output_format: wgpu::TextureFormat,
}

const VS_SOURCE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(1.0, 0.0),
    );
    var output: VertexOutput;
    output.position = vec4<f32>(pos[vertex_index], 0.0, 1.0);
    output.uv = uvs[vertex_index];
    return output;
}
"#;

const FS_SOURCE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var uv_tex: texture_2d<f32>;
@group(0) @binding(2) var y_samp: sampler;
@group(0) @binding(3) var uv_samp: sampler;

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let y = textureSample(y_tex, y_samp, input.uv).r;
    let uv = textureSample(uv_tex, uv_samp, input.uv).rg;
    let u = uv.x - 0.5;
    let v = uv.y - 0.5;
    let r = y + 1.402 * v;
    let g = y - 0.344136 * u - 0.714136 * v;
    let b = y + 1.772 * u;
    return vec4<f32>(r, g, b, 1.0);
}
"#;

impl GpuDecoder {
    pub fn new(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YUV VS"),
            source: wgpu::ShaderSource::Wgsl(VS_SOURCE.into()),
        });

        let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YUV FS"),
            source: wgpu::ShaderSource::Wgsl(FS_SOURCE.into()),
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("YUV bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("YUV pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("YUV render pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vs_module,
                entry_point: "vs_main",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &fs_module,
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
                unclipped_depth: false,
            },
            multisample: wgpu::MultisampleState::default(),
            depth_stencil: None,
            multiview: None,
            cache: None,
        });

        let y_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Y texture"),
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let uv_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("UV texture"),
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            y_texture,
            uv_texture,
            sampler,
            width: 0,
            height: 0,
            output_format,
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
        let uv_w = ((width + 1) / 2).max(1) as usize;
        let uv_bytes = uv_w * height as usize * 2;

        let y_data = &yuyv[0..y_bytes.min(yuyv.len())];
        let mut uv_data = vec![0u8; uv_bytes];
        let pairs = (width as usize / 2).min(yuyv.len() / 4);
        for i in 0..pairs {
            let src_base = i * 4;
            let dst_base = i * 2;
            uv_data[dst_base] = yuyv[src_base + 1];
            uv_data[dst_base + 1] = yuyv[src_base + 3];
        }
        if width % 2 != 0 && pairs > 0 {
            let last = (pairs - 1) * 2;
            uv_data[last] = uv_data[last];
            uv_data[last + 1] = uv_data[last + 1];
        }

        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.y_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            y_data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width),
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
            &uv_data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some((uv_w * 2) as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width: uv_w as u32,
                height,
                depth_or_array_layers: 1,
            },
        );

        let output_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("YUV output texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let buffer_size = (width * height * 4) as u64;
        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("YUV readback staging buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("YUV bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &self.y_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &self.uv_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("YUV decode encoder"),
        });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("YUV render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, &bind_group, &[]);
            render_pass.draw(0..6, 0..1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging_buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        let ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready_clone = ready.clone();
        staging_buffer.slice(..).map_async(wgpu::MapMode::Read, move |_| {
            ready_clone.store(true, Ordering::Relaxed);
        });

        loop {
            self.device.poll(wgpu::Maintain::Poll);
            if ready.load(Ordering::Relaxed) {
                break;
            }
            std::thread::yield_now();
        }

        let rgba = staging_buffer.slice(..).get_mapped_range().to_vec();
        staging_buffer.unmap();

        let mut pixels = Vec::with_capacity(pixel_count);
        for chunk in rgba.chunks_exact(4) {
            pixels.push(egui::Color32::from_rgb(chunk[0], chunk[1], chunk[2]));
        }
        Ok(egui::ColorImage {
            size: [width as usize, height as usize],
            pixels,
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

        let uv_w = ((width + 1) / 2).max(1);
        self.uv_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("UV texture"),
            size: wgpu::Extent3d {
                width: uv_w,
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

        Ok(())
    }
}
