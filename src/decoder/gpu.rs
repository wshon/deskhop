use std::sync::atomic::{AtomicBool, Ordering};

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
            let done = std::sync::Arc::new(AtomicBool::new(false));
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
