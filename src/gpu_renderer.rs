use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgba};
use std::borrow::Cow;
use std::sync::mpsc;
use std::time::Instant;
use wgpu::util::DeviceExt;

use crate::Quad;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 2],
    color: [f32; 3],
}

const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

const SHADER_SOURCE: &str = r#"
    struct VertexInput {
        @location(0) position: vec2<f32>,
        @location(1) color: vec3<f32>,
    };

    struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) color: vec3<f32>,
    };

    @vertex
    fn vs_main(in: VertexInput) -> VertexOutput {
        var out: VertexOutput;
        out.position = vec4<f32>(in.position, 0.0, 1.0);
        out.color = in.color;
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
}

impl GpuRenderer {
    pub async fn new() -> Result<Self, String> {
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
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("diamond-square render pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                }],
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
        })
    }

    pub fn render_quads(
        &self,
        quads: &[Quad],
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

        let quads_per_chunk = self.quads_per_chunk();
        let chunk_count = quads.len().div_ceil(quads_per_chunk);
        if chunk_count > 1 {
            println!(
                "Rendering {} quads in {} GPU chunks (up to {} quads each)",
                quads.len(),
                chunk_count,
                quads_per_chunk
            );
        }

        for chunk in quads.rchunks(quads_per_chunk) {
            self.draw_chunk(
                &mut encoder,
                &texture_view,
                &depth_view,
                chunk,
                width,
                height,
            );
        }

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
        quads: &[Quad],
        width: u32,
        height: u32,
    ) {
        if quads.is_empty() {
            return;
        }

        let (vertices, indices) = prepare_quads(quads, width, height);
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("diamond-square vertex buffer"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("diamond-square index buffer"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });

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
        render_pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        render_pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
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

    fn quads_per_chunk(&self) -> usize {
        let bytes_per_quad = 4 * std::mem::size_of::<Vertex>() + 6 * std::mem::size_of::<u32>();
        (MAX_UPLOAD_BYTES / bytes_per_quad).max(1)
    }
}

fn prepare_quads(quads: &[Quad], width: u32, height: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(quads.len() * 4);
    let mut indices = Vec::with_capacity(quads.len() * 6);

    for quad in quads.iter().rev() {
        let base_index = vertices.len() as u32;

        for point in quad.points {
            vertices.push(Vertex {
                position: normalize_point(point, width, height),
                color: quad.color,
            });
        }

        indices.extend_from_slice(&[
            base_index,
            base_index + 1,
            base_index + 2,
            base_index,
            base_index + 2,
            base_index + 3,
        ]);
    }

    (vertices, indices)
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
