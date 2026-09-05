use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgba};
use std::borrow::Cow;
use std::sync::mpsc;
use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::Quad;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadInstance {
    points: [[f32; 2]; 4],
    color: [f32; 3],
}

pub struct QuadChunk {
    pub quads: Vec<Quad>,
    /// Colors of corners 1–3 in forward painter order; corner 0 is in Quad.
    pub corner_colors: Vec<[[f32; 3]; 3]>,
}

const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

const SHADER_SOURCE: &str = r#"
    struct VertexInput {
        @location(0) p0: vec2<f32>,
        @location(1) p1: vec2<f32>,
        @location(2) p2: vec2<f32>,
        @location(3) p3: vec2<f32>,
        @location(4) color: vec3<f32>,
    };

    struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) color: vec3<f32>,
    };

    @vertex
    fn vs_main(in: VertexInput, @builtin(vertex_index) index: u32) -> VertexOutput {
        var out: VertexOutput;
        let corners = array<vec2<f32>, 4>(in.p0, in.p1, in.p2, in.p3);
        let indices = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
        out.position = vec4<f32>(corners[indices[index]], 0.0, 1.0);
        out.color = in.color;
        return out;
    }

    @vertex
    fn vs_smooth(in: VertexInput, @builtin(vertex_index) index: u32,
                 @location(5) c1: vec3<f32>, @location(6) c2: vec3<f32>,
                 @location(7) c3: vec3<f32>) -> VertexOutput {
        var out: VertexOutput;
        let corners = array<vec2<f32>, 4>(in.p0, in.p1, in.p2, in.p3);
        let colors = array<vec3<f32>, 4>(in.color, c1, c2, c3);
        let indices = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
        out.position = vec4<f32>(corners[indices[index]], 0.0, 1.0);
        out.color = colors[indices[index]];
        return out;
    }

    @fragment
    fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
        // The render target is sRGB, so convert encoded sRGB input to linear
        // before the target converts it back to encoded bytes.
        let linear = select(
            pow((in.color + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)),
            in.color / 12.92,
            in.color <= vec3<f32>(0.04045),
        );
        return vec4<f32>(linear, 1.0);
    }
"#;

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    texture_format: wgpu::TextureFormat,
    smooth: bool,
}

impl GpuRenderer {
    pub async fn with_smoothing(smooth: bool) -> Result<Self, String> {
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance_descriptor);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .map_err(|err| format!("failed to find a GPU adapter: {err}"))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("diamond-square device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|err| format!("failed to create GPU device: {err}"))?;

        let texture_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diamond-square shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER_SOURCE)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("diamond-square pipeline layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let flat_attributes = wgpu::vertex_attr_array![
            0 => Float32x2, 1 => Float32x2, 2 => Float32x2, 3 => Float32x2, 4 => Float32x3
        ];
        let smooth_attributes =
            wgpu::vertex_attr_array![5 => Float32x3, 6 => Float32x3, 7 => Float32x3];
        let mut buffers = vec![wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<QuadInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &flat_attributes,
        }];
        if smooth {
            buffers.push(wgpu::VertexBufferLayout {
                array_stride: 36,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &smooth_attributes,
            });
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("diamond-square render pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some(if smooth { "vs_smooth" } else { "vs_main" }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            // Draw last-painted polygons first. Once a pixel is covered, equal
            // depth fails so hidden fragments can be rejected before shading.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            texture_format,
            smooth,
        })
    }

    /// Chunks must arrive in reverse painter order, with each chunk in forward order.
    pub fn render_chunks(
        &self,
        chunks: impl IntoIterator<Item = QuadChunk>,
        width: u32,
        height: u32,
    ) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>, String> {
        let start_time = Instant::now();
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("diamond-square output texture"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.texture_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("diamond-square coverage depth"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("diamond-square command encoder"),
            });

        self.clear_output(&mut encoder, &texture_view, &depth_view);

        self.queue.submit(std::iter::once(encoder.finish()));
        let mut quad_count = 0;
        for chunk in chunks {
            quad_count += chunk.quads.len();
            if self.smooth && chunk.corner_colors.len() != chunk.quads.len() {
                return Err("Smooth shading requires colors for all four corners".to_string());
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("diamond-square chunk encoder"),
                });
            self.draw_chunk(
                &mut encoder,
                &texture_view,
                &depth_view,
                &chunk,
                width,
                height,
            );
            self.queue.submit(std::iter::once(encoder.finish()));
            // Complete each upload before preparing the next. This bounds live
            // geometry buffers instead of retaining every chunk until readback.
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|err| format!("failed to finish GPU chunk: {err}"))?;
        }
        println!("Rendered {quad_count} visible quads in bounded GPU chunks");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("diamond-square readback encoder"),
            });
        let output_buffer = self.copy_texture_to_buffer(&mut encoder, &texture, texture_size);
        self.queue.submit(std::iter::once(encoder.finish()));

        let image = self.read_output_buffer(output_buffer, width, height)?;
        println!(
            "GPU draw and readback complete in {:.2} seconds",
            start_time.elapsed().as_secs_f32()
        );

        Ok(image)
    }

    fn clear_output(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
    ) {
        let _render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("diamond-square clear pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: texture_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    fn draw_chunk(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        chunk: &QuadChunk,
        width: u32,
        height: u32,
    ) {
        let quads = &chunk.quads;
        if quads.is_empty() {
            return;
        }

        let instances = prepare_quads(quads, width, height);
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("diamond-square vertex buffer"),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let color_buffer = if self.smooth {
            let colors = chunk
                .corner_colors
                .iter()
                .rev()
                .copied()
                .collect::<Vec<_>>();
            Some(
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("diamond-square corner colors"),
                        contents: bytemuck::cast_slice(&colors),
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
            )
        } else {
            None
        };
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("diamond-square render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: texture_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        if let Some(buffer) = &color_buffer {
            render_pass.set_vertex_buffer(1, buffer.slice(..));
        }
        render_pass.draw(0..6, 0..instances.len() as u32);
    }

    fn copy_texture_to_buffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        texture_size: wgpu::Extent3d,
    ) -> wgpu::Buffer {
        let aligned_bytes_per_row = aligned_bytes_per_row(texture_size.width);
        let buffer_size = u64::from(aligned_bytes_per_row) * u64::from(texture_size.height);
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("diamond-square output buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &output_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(aligned_bytes_per_row),
                    rows_per_image: Some(texture_size.height),
                },
            },
            texture_size,
        );

        output_buffer
    }

    fn read_output_buffer(
        &self,
        output_buffer: wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>, String> {
        let bytes_per_row = bytes_per_row(width);
        let aligned_bytes_per_row = aligned_bytes_per_row(width);
        let buffer_slice = output_buffer.slice(..);
        let (tx, rx) = mpsc::channel();

        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| format!("failed to poll GPU device: {err}"))?;
        rx.recv()
            .map_err(|err| format!("failed to receive GPU readback result: {err}"))?
            .map_err(|err| format!("failed to map GPU output buffer: {err}"))?;

        let data = buffer_slice.get_mapped_range();
        let image_data = if bytes_per_row == aligned_bytes_per_row {
            data.to_vec()
        } else {
            let mut image_data =
                Vec::with_capacity((u64::from(bytes_per_row) * u64::from(height)) as usize);
            for y in 0..height {
                let row_start = (y * aligned_bytes_per_row) as usize;
                let row_end = row_start + bytes_per_row as usize;
                image_data.extend_from_slice(&data[row_start..row_end]);
            }
            image_data
        };
        drop(data);
        output_buffer.unmap();

        ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, image_data)
            .ok_or("failed to create image from GPU output".to_string())
    }

    pub fn quads_per_chunk(&self) -> usize {
        let bytes_per_quad = std::mem::size_of::<QuadInstance>() + if self.smooth { 36 } else { 0 };
        (MAX_UPLOAD_BYTES / bytes_per_quad).max(1)
    }
}

fn prepare_quads(quads: &[Quad], width: u32, height: u32) -> Vec<QuadInstance> {
    quads
        .iter()
        .rev()
        .map(|quad| QuadInstance {
            points: quad
                .points
                .map(|point| normalize_point(point, width, height)),
            color: quad.color,
        })
        .collect()
}

fn normalize_point(point: [f64; 2], width: u32, height: u32) -> [f32; 2] {
    [
        ((2.0 * point[0] / f64::from(width)) - 1.0) as f32,
        (1.0 - (2.0 * point[1] / f64::from(height))) as f32,
    ]
}

fn bytes_per_row(width: u32) -> u32 {
    4 * width
}

fn aligned_bytes_per_row(width: u32) -> u32 {
    const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;
    bytes_per_row(width).div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT
}
