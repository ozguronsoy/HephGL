use std::{
    collections::HashMap,
    fs::File,
    path::Path,
    time::{Duration, Instant},
};

use ddsfile::{Dds, DxgiFormat};
use heph_gl::{
    Camera, Font, FontOptions,
    GraphicsDeviceFeature::{
        AnisotropicFiltering, AsyncTransfer, BcTextures, GeometryShaders, MeshShaders,
        SampleRateShading,
    },
    Lighting, MaterialProperties, Mesh, MeshVertexAttribute, Projection, Shader, TextType,
    TextVertex, Transform,
    math::{Mat4, Quat, Vec3},
    renderers::{
        BufferUsage, CanvasOptions, ColorBlending, CullingMode, DISPLAY_CANVAS,
        DISPLAY_TEXTURE_FORMAT, FeatureRequest, FrontFace, GraphicsCommandArgs,
        GraphicsPipelineOptions, PrimitiveTopology, Renderer, ResourceBinding, SamplerAddressMode,
        SamplerOptions, Settings, TextureFormat, TextureOptions,
    },
};

use crate::{heph_expect_success, renderer::RendererTests, utils::SHADERS_DIR};

type SphereVertex = [f32; 8];
type HeightMap = image::ImageBuffer<image::Luma<u16>, Vec<u16>>;

const ANIMATION_DURATION: Duration = Duration::from_secs(5);
const BROKEN_BRICK_WALL_IMAGE_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_diff_1k.jpg";
const BROKEN_BRICK_WALL_DISPLACEMENT_PATH: &str =
    "assets/broken_brick_wall/broken_brick_wall_disp_1k.png";
const BROKEN_BRICK_WALL_ARM_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_arm_1k.exr";
const BROKEN_BRICK_WALL_NORMAL_PATH: &str =
    "assets/broken_brick_wall/broken_brick_wall_nor_gl_1k.exr";
const BROKEN_BRICK_WALL_LATITUDE_SEGMENTS: usize = 512;
const BROKEN_BRICK_WALL_LONGITUDE_SEGMENTS: usize = 1024;
const BROKEN_BRICK_WALL_TEXTURE_REPEATS_U: f32 = 2.0;

impl<TestRenderer: Renderer> RendererTests<TestRenderer> {
    pub(crate) fn test_render_static_shapes(&self) {
        let mut renderer = self.create_renderer_with_any_device(&[]);

        {
            let msaa = renderer
                .get_device()
                .and_then(|device| device.supported_msaa_levels().last());
            assert!(msaa.is_some());
            heph_expect_success!(renderer.renderer.set_settings(Settings {
                msaa: *heph_expect_success!(
                    msaa.ok_or("Failed to get a supported MSAA sample count.")
                ),
                ..Default::default()
            }));
        }

        let shader_infos = [
            ("dot", "shape", PrimitiveTopology::PointList, 1),
            ("line", "shape", PrimitiveTopology::LineList, 2),
            ("ellipse", "shape", PrimitiveTopology::LineStrip, 257),
            ("pentagon", "shape", PrimitiveTopology::TriangleStrip, 5),
            (
                "basic_triangle",
                "basic_triangle",
                PrimitiveTopology::TriangleList,
                3,
            ),
        ];
        let mut pipelines = Vec::with_capacity(shader_infos.len());
        {
            for (vertex_shader_name, frag_shader_name, topology, draw_count) in shader_infos {
                let vertex_shader = heph_expect_success!(Shader::from_file(format!(
                    "{SHADERS_DIR}/shapes/{vertex_shader_name}_vert.spv"
                )));
                let frag_shader = heph_expect_success!(Shader::from_file(format!(
                    "{SHADERS_DIR}/shapes/{frag_shader_name}_frag.spv"
                )));
                pipelines.push((
                    heph_expect_success!(renderer.create_graphics_pipeline(
                        &[&vertex_shader, &frag_shader],
                        &GraphicsPipelineOptions {
                            topology,
                            ..Default::default()
                        },
                    )),
                    draw_count,
                ));
            }
        }

        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        for (pipeline, draw_count) in pipelines.iter_mut() {
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &[],
                    draw_count: *draw_count,
                    instance_count: 1
                },
                &[],
                &[]
            ));
        }
        heph_expect_success!(renderer.end_frame());

        heph_expect_success!(renderer.wait_idle());
        for (ref mut pipeline, _) in pipelines {
            heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
        }
    }

    pub(crate) fn test_render_dynamic_cubes(&self) {
        type Vertex = [f32; 10];
        const POSITIONS: [[f32; 3]; 8] = [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        const INDICES: [u32; 36] = [
            0, 1, 2, 2, 3, 0, 4, 6, 5, 6, 4, 7, 0, 3, 7, 7, 4, 0, 1, 5, 6, 6, 2, 1, 0, 4, 5, 5, 1,
            0, 3, 2, 6, 6, 7, 3,
        ];

        let mut renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(SampleRateShading, false)]);
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        heph_expect_success!(renderer.set_settings(Settings {
            msaa,
            ..Default::default()
        }));

        let vert_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/shapes/{}",
            SHADERS_DIR, "cube_vert.spv"
        )));
        let frag_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/shapes/{}",
            SHADERS_DIR, "cube_frag.spv"
        )));
        let mut pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions {
                blending: ColorBlending::Alpha,
                culling: CullingMode::Back,
                front_face: FrontFace::Clockwise,
                min_sample_shading: renderer.get_device().and_then(|d| {
                    d.supported_features()
                        .contains(&SampleRateShading)
                        .then_some(1.0)
                }),
                ..Default::default()
            }
        ));
        drop(vert_shader);
        drop(frag_shader);

        let vertex_buffer_size = std::mem::size_of::<[Vertex; 8]>();
        let index_buffer_size = std::mem::size_of_val(&INDICES);
        let mut cube_a_buffer =
            heph_expect_success!(renderer.create_buffer(vertex_buffer_size, BufferUsage::Vertex));
        let mut cube_b_buffer =
            heph_expect_success!(renderer.create_buffer(vertex_buffer_size, BufferUsage::Vertex));
        let mut index_buffer =
            heph_expect_success!(renderer.create_buffer(index_buffer_size, BufferUsage::Index));

        heph_expect_success!(renderer.write_buffer(
            index_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&INDICES)
        ));

        let cube_vertices = |offset: [f32; 3], color: [f32; 4]| -> [Vertex; 8] {
            std::array::from_fn(|i| {
                let position = POSITIONS[i];

                [
                    position[0],
                    position[1],
                    position[2],
                    color[0],
                    color[1],
                    color[2],
                    color[3],
                    offset[0],
                    offset[1],
                    offset[2],
                ]
            })
        };

        let start = Instant::now();
        while start.elapsed() < ANIMATION_DURATION {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let time = start.elapsed().as_secs_f32();
            let movement = (time * 2.0).sin() * 0.2;

            let cube_a = cube_vertices([-0.1 + movement, -0.125, 0.5], [1.0, 0.0, 0.0, 1.0]);
            let cube_b = cube_vertices([0.1 - movement, 0.125, 0.2], [0.0, 0.0, 1.0, 0.6]);
            heph_expect_success!(renderer.write_buffer(
                cube_a_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&cube_a)
            ));
            heph_expect_success!(renderer.write_buffer(
                cube_b_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&cube_b)
            ));

            let cube_a_vertex_bindings = [ResourceBinding::buffer(
                0,
                cube_a_buffer.as_ref(),
                0,
                cube_a_buffer.size(),
            )];
            let cube_b_vertex_bindings = [ResourceBinding::buffer(
                0,
                cube_b_buffer.as_ref(),
                0,
                cube_b_buffer.size(),
            )];
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: Some(index_buffer.as_ref()),
                    vertex_bindings: &cube_a_vertex_bindings,
                    draw_count: INDICES.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: Some(index_buffer.as_ref()),
                    vertex_bindings: &cube_b_vertex_bindings,
                    draw_count: INDICES.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            heph_expect_success!(renderer.end_frame());
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_buffer(cube_a_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(cube_b_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
    }

    pub(crate) fn test_render_texture(&self) {
        let renderer = self.create_renderer_with_any_device(&[
            FeatureRequest::new(AnisotropicFiltering, false),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
        let max_anisotropy = if let Some(device) = renderer.get_device() {
            match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            }
        } else {
            None
        };

        let vert_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "broken_brick_wall_displaced_vert.spv"
        )));
        let frag_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "broken_brick_wall_frag.spv"
        )));
        let mut pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions {
                culling: CullingMode::Back,
                ..Default::default()
            },
        ));
        drop(vert_shader);
        drop(frag_shader);

        let image = heph_expect_success!(image::open(BROKEN_BRICK_WALL_IMAGE_PATH)).to_rgba8();
        let displacement =
            heph_expect_success!(image::open(BROKEN_BRICK_WALL_DISPLACEMENT_PATH)).to_luma16();
        let arm = self.load_exr(BROKEN_BRICK_WALL_ARM_PATH, ["R", "G", "B"]);
        let normal = self.load_exr(BROKEN_BRICK_WALL_NORMAL_PATH, ["R", "G", "B"]);
        let material = MaterialProperties {
            displacement_scale: 0.1,
            ..Default::default()
        };
        let lighting = Lighting {
            direction: Vec3::new(0.3, 0.4, 1.0),
            intensity: 2.0,
            ambient: [0.45, 0.15, 0.15],
            ..Default::default()
        };

        let uniforms = [
            [
                material.base_color[0],
                material.base_color[1],
                material.base_color[2],
                material.base_color[3],
            ],
            [
                material.roughness,
                material.metallicness,
                material.normal_scale,
                0.0,
            ],
            [
                lighting.direction.x,
                lighting.direction.y,
                lighting.direction.z,
                0.0,
            ],
            [
                lighting.color[0],
                lighting.color[1],
                lighting.color[2],
                lighting.intensity,
            ],
            [
                lighting.ambient[0],
                lighting.ambient[1],
                lighting.ambient[2],
                0.0,
            ],
            [0.0, 0.0, -1.0, 0.0],
            [
                material.displacement_scale,
                material.displacement_bias,
                0.0,
                0.0,
            ],
        ];
        let mut uniform_buffer = heph_expect_success!(
            renderer.create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
        );
        heph_expect_success!(renderer.write_buffer(
            uniform_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&uniforms)
        ));

        let mut sphere = self.sphere_vertices(1.0, 0.0);
        self.displace_vertices(&mut sphere, &displacement, &material);
        let vertex_count: usize =
            BROKEN_BRICK_WALL_LATITUDE_SEGMENTS * BROKEN_BRICK_WALL_LONGITUDE_SEGMENTS * 6 * 3;
        let mut vertices = Vec::with_capacity(vertex_count);
        for (radius, x_offset) in [(0.1, -1.2), (0.25, -0.4), (0.5, 0.8)] {
            vertices.extend(sphere.iter().map(|vertex| {
                [
                    vertex[0] * radius + x_offset,
                    vertex[1] * radius,
                    vertex[2] * radius,
                    vertex[3],
                    vertex[4],
                    vertex[5],
                    vertex[6],
                    vertex[7],
                ]
            }));
        }
        drop(sphere);
        let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
            vertices.len() * std::mem::size_of::<SphereVertex>(),
            BufferUsage::Vertex,
        ));
        heph_expect_success!(renderer.write_buffer(
            vertex_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&vertices)
        ));
        drop(vertices);

        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
            address_mode_u: SamplerAddressMode::Repeat,
            max_anisotropy,
            ..Default::default()
        }));

        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        let mut texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: image.width(),
                height: image.height(),
                format: TextureFormat::Rgba8Srgb,
                mip_level_count: TextureOptions::max_mip_level_count(image.width(), image.height()),
            },
            image.as_raw(),
            &[],
            &[]
        ));
        let mut arm_texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: arm.width(),
                height: arm.height(),
                format: TextureFormat::Rgba8Unorm,
                mip_level_count: TextureOptions::max_mip_level_count(arm.width(), arm.height()),
            },
            arm.as_raw(),
            &[],
            &[]
        ));
        let mut normal_texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: image.width(),
                height: image.height(),
                format: TextureFormat::Rgba8Unorm,
                mip_level_count: TextureOptions::max_mip_level_count(image.width(), image.height()),
            },
            normal.as_raw(),
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        let vertex_bindings = [ResourceBinding::buffer(
            0,
            vertex_buffer.as_ref(),
            0,
            vertex_buffer.size(),
        )];
        let resource_bindings = [
            ResourceBinding::texture(0, texture.as_ref()),
            ResourceBinding::sampler(1, sampler.as_ref()),
            ResourceBinding::texture(2, arm_texture.as_ref()),
            ResourceBinding::texture(3, normal_texture.as_ref()),
            ResourceBinding::buffer(4, uniform_buffer.as_ref(), 0, uniform_buffer.size()),
        ];
        heph_expect_success!(renderer.record_graphics_command(
            DISPLAY_CANVAS,
            pipeline.as_mut(),
            &[&resource_bindings],
            &GraphicsCommandArgs::VertexArgs {
                index_buffer: None,
                vertex_bindings: &vertex_bindings,
                draw_count: vertex_count as u32,
                instance_count: 1
            },
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        heph_expect_success!(renderer.destroy_texture(arm_texture.as_mut()));
        heph_expect_success!(renderer.destroy_texture(normal_texture.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(uniform_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
    }

    pub(crate) fn test_render_canvas(&self) {
        type Vertex = [f32; 4];

        let create_pipeline = |renderer: &mut TestRenderer,
                               vertex_shader: &str,
                               fragment_shader: &str| {
            let vert_shader =
                heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/{vertex_shader}")));
            let frag_shader = heph_expect_success!(Shader::from_file(format!(
                "{SHADERS_DIR}/{fragment_shader}"
            )));
            heph_expect_success!(renderer.create_graphics_pipeline(
                &[&vert_shader, &frag_shader],
                &GraphicsPipelineOptions::default(),
            ))
        };
        let quad_vertices =
            |min: [f32; 2], max: [f32; 2], mirror_x: bool, mirror_y: bool| -> [Vertex; 6] {
                let (left_u, right_u) = if mirror_x { (1.0, 0.0) } else { (0.0, 1.0) };
                let (top_v, bottom_v) = if mirror_y { (1.0, 0.0) } else { (0.0, 1.0) };
                let top_left = [min[0], min[1], left_u, top_v];
                let top_right = [max[0], min[1], right_u, top_v];
                let bottom_right = [max[0], max[1], right_u, bottom_v];
                let bottom_left = [min[0], max[1], left_u, bottom_v];
                [
                    top_left,
                    top_right,
                    bottom_right,
                    top_left,
                    bottom_right,
                    bottom_left,
                ]
            };

        let mut renderer = self.create_renderer_with_any_device(&[]);
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        heph_expect_success!(renderer.set_settings(Settings {
            msaa,
            max_fps: Some(60),
            ..Default::default()
        }));

        let mut triangle_pipeline = create_pipeline(
            &mut renderer,
            "shapes/basic_triangle_vert.spv",
            "shapes/basic_triangle_frag.spv",
        );
        let mut canvas_pipeline =
            create_pipeline(&mut renderer, "canvas_vert.spv", "canvas_frag.spv");

        heph_expect_success!(renderer.begin_frame());
        let mut canvas = heph_expect_success!(renderer.create_canvas(&CanvasOptions {
            width: 640,
            height: 360,
            ..Default::default()
        }));
        heph_expect_success!(renderer.end_frame());
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));

        let mut vertices = Vec::with_capacity(4 * 6);
        vertices.extend(quad_vertices([-0.95, -0.95], [-0.05, -0.05], false, false));
        vertices.extend(quad_vertices([0.05, -0.95], [0.95, -0.05], true, false));
        vertices.extend(quad_vertices([-0.95, 0.05], [-0.05, 0.95], false, true));
        vertices.extend(quad_vertices([0.05, 0.05], [0.95, 0.95], true, true));
        let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
            std::mem::size_of_val(vertices.as_slice()),
            BufferUsage::Vertex,
        ));
        heph_expect_success!(renderer.write_buffer(
            vertex_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&vertices)
        ));

        let start = Instant::now();
        while start.elapsed() < ANIMATION_DURATION {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let time = start.elapsed().as_secs_f32();
            heph_expect_success!(renderer.clear(
                Some(canvas.as_mut()),
                [0.2 + 0.15 * time.sin(), 0.1, 0.2 + 0.15 * time.cos()],
            ));
            heph_expect_success!(renderer.record_graphics_command(
                Some(canvas.as_mut()),
                triangle_pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &[],
                    draw_count: 3,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            let vertex_bindings = [ResourceBinding::buffer(
                0,
                vertex_buffer.as_ref(),
                0,
                vertex_buffer.size(),
            )];
            let resource_bindings = [
                ResourceBinding::texture(0, canvas.textures().next().unwrap()),
                ResourceBinding::sampler(1, sampler.as_ref()),
            ];
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                canvas_pipeline.as_mut(),
                &[&resource_bindings],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &vertex_bindings,
                    draw_count: vertices.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            heph_expect_success!(renderer.end_frame());
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        heph_expect_success!(renderer.destroy_canvas(canvas.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(canvas_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(triangle_pipeline.as_mut()));
    }

    pub(crate) fn test_render_mrt(&self) {
        type Vertex = [f32; 4];

        let create_pipeline =
            |renderer: &mut TestRenderer,
             vertex_shader: &str,
             fragment_shader: &str,
             texture_formats: &[Option<TextureFormat>]| {
                let vert_shader = heph_expect_success!(Shader::from_file(format!(
                    "{SHADERS_DIR}/{vertex_shader}"
                )));
                let frag_shader = heph_expect_success!(Shader::from_file(format!(
                    "{SHADERS_DIR}/{fragment_shader}"
                )));
                heph_expect_success!(renderer.create_graphics_pipeline(
                    &[&vert_shader, &frag_shader],
                    &GraphicsPipelineOptions {
                        texture_formats: texture_formats.to_vec(),
                        ..Default::default()
                    },
                ))
            };
        let quad_vertices = |min: [f32; 2], max: [f32; 2]| -> [Vertex; 6] {
            let top_left = [min[0], min[1], 0.0, 0.0];
            let top_right = [max[0], min[1], 1.0, 0.0];
            let bottom_right = [max[0], max[1], 1.0, 1.0];
            let bottom_left = [min[0], max[1], 0.0, 1.0];
            [
                top_left,
                top_right,
                bottom_right,
                top_left,
                bottom_right,
                bottom_left,
            ]
        };

        let mut renderer = self.create_renderer_with_any_device(&[]);
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        heph_expect_success!(renderer.set_settings(Settings {
            msaa,
            max_fps: Some(60),
            ..Default::default()
        }));

        let texture_formats = [
            DISPLAY_TEXTURE_FORMAT,
            Some(TextureFormat::Rgba8Unorm),
            Some(TextureFormat::Rgba16Sfloat),
            Some(TextureFormat::R8Unorm),
        ];
        let mut triangle_pipeline = create_pipeline(
            &mut renderer,
            "shapes/basic_triangle_vert.spv",
            "mrt_frag.spv",
            &texture_formats,
        );
        let mut canvas_pipeline = create_pipeline(
            &mut renderer,
            "canvas_vert.spv",
            "canvas_frag.spv",
            &[DISPLAY_TEXTURE_FORMAT],
        );

        heph_expect_success!(renderer.begin_frame());
        let mut canvas = heph_expect_success!(renderer.create_canvas(&CanvasOptions {
            width: 640,
            height: 360,
            texture_formats: texture_formats.to_vec(),
            ..Default::default()
        }));
        heph_expect_success!(renderer.end_frame());
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));

        let mut vertices = Vec::with_capacity(4 * 6);
        vertices.extend(quad_vertices([-0.95, -0.95], [-0.05, -0.05]));
        vertices.extend(quad_vertices([0.05, -0.95], [0.95, -0.05]));
        vertices.extend(quad_vertices([-0.95, 0.05], [-0.05, 0.95]));
        vertices.extend(quad_vertices([0.05, 0.05], [0.95, 0.95]));
        let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
            std::mem::size_of_val(vertices.as_slice()),
            BufferUsage::Vertex,
        ));
        heph_expect_success!(renderer.write_buffer(
            vertex_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&vertices)
        ));

        let start = Instant::now();
        while start.elapsed() < ANIMATION_DURATION {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let time = start.elapsed().as_secs_f32();
            heph_expect_success!(renderer.clear(
                Some(canvas.as_mut()),
                [0.2 + 0.15 * time.sin(), 0.1, 0.2 + 0.15 * time.cos()],
            ));
            heph_expect_success!(renderer.record_graphics_command(
                Some(canvas.as_mut()),
                triangle_pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &[],
                    draw_count: 3,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            let quad_size = 6 * std::mem::size_of::<Vertex>();
            for (index, texture) in canvas.textures().enumerate() {
                let vertex_bindings = [ResourceBinding::buffer(
                    0,
                    vertex_buffer.as_ref(),
                    index * quad_size,
                    quad_size,
                )];
                let resource_bindings = [
                    ResourceBinding::texture(0, texture),
                    ResourceBinding::sampler(1, sampler.as_ref()),
                ];
                heph_expect_success!(renderer.record_graphics_command(
                    DISPLAY_CANVAS,
                    canvas_pipeline.as_mut(),
                    &[&resource_bindings],
                    &GraphicsCommandArgs::VertexArgs {
                        index_buffer: None,
                        vertex_bindings: &vertex_bindings,
                        draw_count: 6,
                        instance_count: 1
                    },
                    &[],
                    &[]
                ));
            }

            heph_expect_success!(renderer.end_frame());
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        heph_expect_success!(renderer.destroy_canvas(canvas.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(canvas_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(triangle_pipeline.as_mut()));
    }

    pub(crate) fn test_render_text(&self) {
        const FONT_PATH: &str = "assets/liberation_sans/LiberationSans-Regular.ttf";
        const FONT_SIZE: u32 = 72;

        let create_pipeline = |renderer: &mut TestRenderer,
                               vertex_shader: &str,
                               fragment_shader: &str,
                               options: &GraphicsPipelineOptions| {
            let vert_shader =
                heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/{vertex_shader}")));
            let frag_shader = heph_expect_success!(Shader::from_file(format!(
                "{SHADERS_DIR}/{fragment_shader}"
            )));
            heph_expect_success!(
                renderer.create_graphics_pipeline(&[&vert_shader, &frag_shader], options)
            )
        };
        let create_vertex_buffer = |renderer: &mut TestRenderer, vertices: &[TextVertex]| {
            let mut buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(vertices), BufferUsage::Vertex)
            );
            heph_expect_success!(renderer.write_buffer(
                buffer.as_mut(),
                0,
                bytemuck::cast_slice(vertices)
            ));
            buffer
        };
        let center_vertices = |vertices: &mut [TextVertex]| {
            let mut min = Vec3::from_slice(&vertices[0][..3]);
            let mut max = min;
            for vertex in vertices.iter() {
                let position = Vec3::from_slice(&vertex[..3]);
                min = min.min(position);
                max = max.max(position);
            }

            let center = (min + max) * 0.5;
            for vertex in vertices {
                vertex[0] -= center.x;
                vertex[1] -= center.y;
                vertex[2] -= center.z;
            }
        };

        let mut renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(AsyncTransfer, false)]);
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        let settings = Settings {
            frames_in_flight: 3,
            vsync: true,
            msaa,
            ..Default::default()
        };
        heph_expect_success!(renderer.set_settings(settings));

        let mut screen_pipeline = create_pipeline(
            &mut renderer,
            "text_vert.spv",
            "text_frag.spv",
            &GraphicsPipelineOptions {
                blending: ColorBlending::Alpha,
                depth_test: false,
                depth_write: false,
                ..Default::default()
            },
        );
        let mut world_pipeline = create_pipeline(
            &mut renderer,
            "text_world_vert.spv",
            "text_frag.spv",
            &GraphicsPipelineOptions {
                blending: ColorBlending::Alpha,
                ..Default::default()
            },
        );
        let mut extruded_pipeline = create_pipeline(
            &mut renderer,
            "text_world_vert.spv",
            "text_extruded_frag.spv",
            &GraphicsPipelineOptions::default(),
        );

        let mut font = heph_expect_success!(Font::from_file(
            FONT_PATH,
            &FontOptions {
                enable_screen_text: true,
                enable_world_text: true,
                enable_extruded_text: true,
            }
        ));
        let screen_vertices = heph_expect_success!(font.vertices(
            "Screen Text",
            FONT_SIZE,
            &Vec3::new(460.0, 36.0, 0.0),
            [1.0, 1.0, 1.0, 1.0],
            TextType::Screen {
                viewport_size: [1280.0, 720.0],
            },
        ));
        let mut world_vertices = heph_expect_success!(font.vertices(
            "World Text",
            FONT_SIZE * 3 / 4,
            &Vec3::ZERO,
            [0.3, 0.8, 1.0, 1.0],
            TextType::World { scale: 0.018 },
        ));
        let mut extruded_vertices = heph_expect_success!(font.vertices(
            "Extruded Text",
            FONT_SIZE / 2,
            &Vec3::ZERO,
            [1.0, 0.65, 0.2, 1.0],
            TextType::Extruded {
                scale: 0.018,
                depth: 0.35,
                curve_tolerance_divider: 512.0,
            },
        ));

        center_vertices(&mut world_vertices);
        center_vertices(&mut extruded_vertices);
        let mut screen_vertex_buffer = create_vertex_buffer(&mut renderer, &screen_vertices);
        let mut world_vertex_buffer = create_vertex_buffer(&mut renderer, &world_vertices);
        let mut extruded_vertex_buffer = create_vertex_buffer(&mut renderer, &extruded_vertices);

        let mut uniform_buffers = Vec::with_capacity(settings.frames_in_flight);
        for _ in 0..settings.frames_in_flight {
            uniform_buffers.push([
                heph_expect_success!(
                    renderer
                        .create_buffer(std::mem::size_of::<[[f32; 16]; 3]>(), BufferUsage::Uniform)
                ),
                heph_expect_success!(
                    renderer
                        .create_buffer(std::mem::size_of::<[[f32; 16]; 3]>(), BufferUsage::Uniform)
                ),
            ]);
        }

        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));

        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        let mut texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: font.atlas_width(),
                height: font.atlas_height(),
                format: TextureFormat::R8Unorm,
                mip_level_count: 1,
            },
            font.atlas_data(),
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        let camera = Camera::new(Projection::Perspective {
            vertical_fov: std::f32::consts::FRAC_PI_3,
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        });
        let mut transforms = [
            Transform::new(Vec3::new(0.0, 1.3, 8.0), Quat::IDENTITY, Vec3::ONE),
            Transform::new(Vec3::new(0.0, -1.3, 8.0), Quat::IDENTITY, Vec3::ONE),
        ];

        let mut frame_index = 0;
        let start = Instant::now();
        while start.elapsed() < ANIMATION_DURATION {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let progress =
                (start.elapsed().as_secs_f32() / ANIMATION_DURATION.as_secs_f32()).min(1.0);
            let angle = progress * std::f32::consts::TAU;
            for (index, transform) in transforms.iter_mut().enumerate() {
                transform.rotation = Quat::from_rotation_y(angle);
                let matrices = [
                    heph_expect_success!(transform.matrix()).to_cols_array(),
                    heph_expect_success!(camera.view_projection_matrix()).to_cols_array(),
                    Mat4::from_mat3(heph_expect_success!(transform.normal_matrix()))
                        .to_cols_array(),
                ];
                heph_expect_success!(renderer.write_buffer(
                    uniform_buffers[frame_index][index].as_mut(),
                    0,
                    bytemuck::cast_slice(&matrices),
                ));
            }

            let screen_vertex_bindings = [ResourceBinding::buffer(
                0,
                screen_vertex_buffer.as_ref(),
                0,
                screen_vertex_buffer.size(),
            )];
            let screen_resource_bindings = [
                ResourceBinding::texture(0, texture.as_ref()),
                ResourceBinding::sampler(1, sampler.as_ref()),
            ];
            let world_vertex_bindings = [ResourceBinding::buffer(
                0,
                world_vertex_buffer.as_ref(),
                0,
                world_vertex_buffer.size(),
            )];
            let world_resource_bindings = [
                ResourceBinding::texture(0, texture.as_ref()),
                ResourceBinding::sampler(1, sampler.as_ref()),
                ResourceBinding::buffer(
                    2,
                    uniform_buffers[frame_index][0].as_ref(),
                    0,
                    uniform_buffers[frame_index][0].size(),
                ),
            ];
            let extruded_vertex_bindings = [ResourceBinding::buffer(
                0,
                extruded_vertex_buffer.as_ref(),
                0,
                extruded_vertex_buffer.size(),
            )];
            let extruded_resource_bindings = [ResourceBinding::buffer(
                2,
                uniform_buffers[frame_index][1].as_ref(),
                0,
                uniform_buffers[frame_index][1].size(),
            )];

            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                screen_pipeline.as_mut(),
                &[&screen_resource_bindings],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &screen_vertex_bindings,
                    draw_count: screen_vertices.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                world_pipeline.as_mut(),
                &[&world_resource_bindings],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &world_vertex_bindings,
                    draw_count: world_vertices.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                extruded_pipeline.as_mut(),
                &[&extruded_resource_bindings],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &extruded_vertex_bindings,
                    draw_count: extruded_vertices.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            heph_expect_success!(renderer.end_frame());
            frame_index = (frame_index + 1) % uniform_buffers.len();
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(screen_vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(world_vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(extruded_vertex_buffer.as_mut()));
        for frame_buffers in &mut uniform_buffers {
            for buffer in frame_buffers {
                heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
            }
        }
        heph_expect_success!(renderer.destroy_graphics_pipeline(screen_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(world_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(extruded_pipeline.as_mut()));
    }

    pub(crate) fn test_render_mesh(&self) {
        const MESH_PATH: &str = "assets/ship/ship_pinnace_1k.gltf";
        const ANIMATION_DURATION: Duration = Duration::from_secs(5);

        let mut renderer = self.create_renderer_with_any_device(&[
            FeatureRequest::new(AnisotropicFiltering, false),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
        let max_anisotropy = if let Some(device) = renderer.get_device() {
            match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            }
        } else {
            None
        };
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        let settings = Settings {
            frames_in_flight: 3,
            vsync: true,
            msaa,
            ..Default::default()
        };
        heph_expect_success!(renderer.set_settings(settings));

        let vert_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "camera_vert.spv"
        )));
        let frag_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "mesh_frag.spv"
        )));
        let pipeline_options = GraphicsPipelineOptions {
            front_face: FrontFace::Clockwise,
            culling: CullingMode::Back,
            ..Default::default()
        };
        let mut pipeline = heph_expect_success!(
            renderer.create_graphics_pipeline(&[&vert_shader, &frag_shader], &pipeline_options)
        );
        let mut double_sided_pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions {
                culling: CullingMode::Disabled,
                ..pipeline_options
            },
        ));
        drop(vert_shader);
        drop(frag_shader);

        let mesh = heph_expect_success!(Mesh::from_file(MESH_PATH));
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for part in mesh.parts() {
            let positions = heph_expect_success!(part.vertices(&[MeshVertexAttribute::Position]));
            for position in positions.as_chunks::<3>().0 {
                let position = Vec3::from_slice(position);
                min = min.min(position);
                max = max.max(position);
            }
        }
        let center = (min + max) * 0.5;
        let mut transform = Transform::new(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::splat(3.0 / (max - min).max_element()),
        );

        let lighting = Lighting {
            direction: Vec3::new(0.5, -0.8, 1.0),
            intensity: 3.0,
            ambient: [0.15, 0.15, 0.15],
            ..Default::default()
        };
        let mut camera = Camera::new(Projection::Perspective {
            vertical_fov: std::f32::consts::FRAC_PI_3,
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        });
        camera.position = Vec3::new(1.6, 1.0, -3.0);
        heph_expect_success!(camera.look_at(&Vec3::ZERO, &Vec3::Y));

        let mesh_directory = heph_expect_success!(
            Path::new(MESH_PATH)
                .parent()
                .ok_or("Missing mesh directory.")
        );
        let mut textures = HashMap::new();
        let mut part_buffers = Vec::with_capacity(mesh.part_count());
        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        for part in mesh.parts() {
            let vertex_attributes = [
                MeshVertexAttribute::Position,
                MeshVertexAttribute::Normal,
                MeshVertexAttribute::TextureCoordinates(heph_expect_success!(
                    part.base_texture_uv_set()
                        .ok_or("Missing base-color texture UV set.")
                )),
            ];
            let mut vertices = heph_expect_success!(part.vertices(&vertex_attributes));
            let component_count = part.vertex_component_count(&vertex_attributes);
            for vertex in vertices.chunks_exact_mut(component_count) {
                vertex[0] -= center.x;
                vertex[1] -= center.y;
                vertex[2] -= center.z;
            }
            let vertex_count = vertices.len() / component_count;
            let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
                vertex_count * part.vertex_size_bytes(&vertex_attributes),
                BufferUsage::Vertex,
            ));
            heph_expect_success!(renderer.write_buffer(
                vertex_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&vertices)
            ));

            let indices = part.indices();
            let mut index_buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(indices), BufferUsage::Index,)
            );
            heph_expect_success!(renderer.write_buffer(
                index_buffer.as_mut(),
                0,
                bytemuck::cast_slice(indices)
            ));

            let part_textures = [
                (
                    heph_expect_success!(
                        part.base_texture_image_uri()
                            .ok_or("Missing base-color texture URI.")
                    ),
                    TextureFormat::Rgba8Srgb,
                ),
                (
                    heph_expect_success!(
                        part.arm_texture_image_uri()
                            .ok_or("Missing metallic-roughness texture URI.")
                    ),
                    TextureFormat::Rgba8Unorm,
                ),
                (
                    heph_expect_success!(
                        part.normal_texture_image_uri()
                            .ok_or("Missing normal texture URI.")
                    ),
                    TextureFormat::Rgba8Unorm,
                ),
            ]
            .map(|(uri, format)| {
                let _ = textures.entry(uri.to_owned()).or_insert_with(|| {
                    let image =
                        heph_expect_success!(image::open(mesh_directory.join(uri))).to_rgba8();
                    heph_expect_success!(renderer.create_texture(
                        &TextureOptions {
                            width: image.width(),
                            height: image.height(),
                            format,
                            mip_level_count: TextureOptions::max_mip_level_count(
                                image.width(),
                                image.height()
                            ),
                        },
                        image.as_raw(),
                        &[],
                        &[]
                    ))
                });
                uri.to_owned()
            });
            let material = part.material();
            let uniforms = [
                [
                    material.base_color[0],
                    material.base_color[1],
                    material.base_color[2],
                    material.base_color[3],
                ],
                [
                    material.roughness,
                    material.metallicness,
                    material.normal_scale,
                    0.0,
                ],
                [
                    lighting.direction.x,
                    lighting.direction.y,
                    lighting.direction.z,
                    0.0,
                ],
                [
                    lighting.color[0],
                    lighting.color[1],
                    lighting.color[2],
                    lighting.intensity,
                ],
                [
                    lighting.ambient[0],
                    lighting.ambient[1],
                    lighting.ambient[2],
                    0.0,
                ],
                [camera.position.x, camera.position.y, camera.position.z, 1.0],
            ];
            let mut material_buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
            );
            heph_expect_success!(renderer.write_buffer(
                material_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&uniforms)
            ));

            part_buffers.push((
                vertex_buffer,
                index_buffer,
                indices.len() as u32,
                part_textures,
                material_buffer,
                part.is_double_sided(),
            ));
        }

        let part_textures: Vec<_> = part_buffers
            .iter()
            .map(|(_, _, _, uris, _, _)| uris.each_ref().map(|uri| textures[uri].as_ref()))
            .collect();

        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        let mut uniform_buffers = Vec::with_capacity(settings.frames_in_flight);
        for _ in 0..settings.frames_in_flight {
            uniform_buffers.push(heph_expect_success!(
                renderer.create_buffer(std::mem::size_of::<[[f32; 16]; 3]>(), BufferUsage::Uniform)
            ));
        }
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::Repeat,
            max_anisotropy,
            ..Default::default()
        }));

        let mut frame_index = 0;
        let start = Instant::now();
        loop {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let progress =
                (start.elapsed().as_secs_f32() / ANIMATION_DURATION.as_secs_f32()).min(1.0);
            transform.rotation = Quat::from_rotation_y(progress * std::f32::consts::TAU);
            let matrices = [
                heph_expect_success!(transform.matrix()).to_cols_array(),
                heph_expect_success!(camera.view_projection_matrix()).to_cols_array(),
                Mat4::from_mat3(heph_expect_success!(transform.normal_matrix())).to_cols_array(),
            ];

            let uniform_buffer = &mut uniform_buffers[frame_index];
            heph_expect_success!(renderer.write_buffer(
                uniform_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&matrices)
            ));

            for (
                (vertex_buffer, index_buffer, index_count, _, material_buffer, double_sided),
                [texture, arm_texture, normal_texture],
            ) in part_buffers.iter().zip(&part_textures)
            {
                let vertex_bindings = [ResourceBinding::buffer(
                    0,
                    vertex_buffer.as_ref(),
                    0,
                    vertex_buffer.size(),
                )];
                let resource_bindings = [
                    ResourceBinding::texture(0, *texture),
                    ResourceBinding::sampler(1, sampler.as_ref()),
                    ResourceBinding::texture(2, *arm_texture),
                    ResourceBinding::texture(3, *normal_texture),
                    ResourceBinding::buffer(4, material_buffer.as_ref(), 0, material_buffer.size()),
                    ResourceBinding::buffer(5, uniform_buffer.as_ref(), 0, uniform_buffer.size()),
                ];
                heph_expect_success!(renderer.record_graphics_command(
                    DISPLAY_CANVAS,
                    match double_sided {
                        true => double_sided_pipeline.as_mut(),
                        false => pipeline.as_mut(),
                    },
                    &[&resource_bindings],
                    &GraphicsCommandArgs::VertexArgs {
                        index_buffer: Some(index_buffer.as_ref()),
                        vertex_bindings: &vertex_bindings,
                        draw_count: *index_count,
                        instance_count: 1
                    },
                    &[],
                    &[]
                ));
            }
            heph_expect_success!(renderer.end_frame());

            frame_index = (frame_index + 1) % uniform_buffers.len();
            if progress == 1.0 {
                break;
            }
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        for texture in textures.values_mut() {
            heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        }

        for (vertex_buffer, index_buffer, _, _, material_buffer, _) in &mut part_buffers {
            heph_expect_success!(renderer.destroy_buffer(material_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        }
        for uniform_buffer in &mut uniform_buffers {
            heph_expect_success!(renderer.destroy_buffer(uniform_buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(double_sided_pipeline.as_mut()));
    }

    pub(crate) fn test_render_animated_mesh(&self) {
        const MESH_PATH: &str = "assets/dragon/model.glb";
        const ANIMATION_DURATION: Duration = Duration::from_secs(5);

        let mut renderer = self.create_renderer_with_any_device(&[
            FeatureRequest::new(AnisotropicFiltering, false),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
        let max_anisotropy = if let Some(device) = renderer.get_device() {
            match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            }
        } else {
            None
        };
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        let settings = Settings {
            frames_in_flight: 2,
            vsync: true,
            msaa,
            ..Default::default()
        };
        heph_expect_success!(renderer.set_settings(settings));

        let vert_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "animation_vert.spv"
        )));
        let frag_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "mesh_frag.spv"
        )));

        let mesh = heph_expect_success!(Mesh::from_file(MESH_PATH));

        let part = heph_expect_success!(mesh.parts().next().ok_or("Missing mesh part."));
        let mut pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions {
                front_face: FrontFace::Clockwise,
                culling: match part.is_double_sided() {
                    true => CullingMode::Disabled,
                    false => CullingMode::Back,
                },
                ..Default::default()
            },
        ));
        drop(vert_shader);
        drop(frag_shader);
        let skeleton = heph_expect_success!(mesh.skeleton().ok_or("Missing skeleton."));
        let default_transforms = skeleton.transforms();
        let mut transforms = default_transforms.clone();
        let joint_matrices = heph_expect_success!(
            part.joint_matrices(&heph_expect_success!(skeleton.matrices(&transforms)))
        );
        let vertex_attributes = [
            MeshVertexAttribute::Position,
            MeshVertexAttribute::Normal,
            MeshVertexAttribute::TextureCoordinates(heph_expect_success!(
                part.base_texture_uv_set()
                    .ok_or("Missing base-color texture UV set.")
            )),
            MeshVertexAttribute::JointIndices(0),
            MeshVertexAttribute::JointWeights(0),
        ];
        let vertices = heph_expect_success!(part.vertices(&vertex_attributes));
        let component_count = part.vertex_component_count(&vertex_attributes);

        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for vertex in vertices.chunks_exact(component_count) {
            let position = Vec3::from_slice(vertex);
            let mut skinned_position = Vec3::ZERO;
            for influence in 0..4 {
                skinned_position += joint_matrices[vertex[8 + influence] as usize]
                    .transform_point3(position)
                    * vertex[12 + influence];
            }
            min = min.min(skinned_position);
            max = max.max(skinned_position);
        }
        let model = Mat4::from_translation(Vec3::new(0.0, 0.0, 3.0))
            * Mat4::from_scale(Vec3::splat(5.0 / (max - min).max_element()))
            * Mat4::from_translation(-(min + max) * 0.5);

        let lighting = Lighting {
            direction: Vec3::new(0.5, -0.8, 1.0),
            intensity: 3.0,
            ambient: [0.15, 0.15, 0.15],
            ..Default::default()
        };
        let mut camera = Camera::new(Projection::Perspective {
            vertical_fov: std::f32::consts::FRAC_PI_3,
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        });
        camera.position = Vec3::new(1.6, 1.0, -3.0);
        heph_expect_success!(camera.look_at(&Vec3::ZERO, &Vec3::Y));

        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        let vertex_count = vertices.len() / component_count;
        let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
            vertex_count * part.vertex_size_bytes(&vertex_attributes),
            BufferUsage::Vertex,
        ));
        heph_expect_success!(renderer.write_buffer(
            vertex_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&vertices)
        ));

        let indices = part.indices();
        let mut index_buffer = heph_expect_success!(
            renderer.create_buffer(std::mem::size_of_val(indices), BufferUsage::Index)
        );
        heph_expect_success!(renderer.write_buffer(
            index_buffer.as_mut(),
            0,
            bytemuck::cast_slice(indices)
        ));

        let image = heph_expect_success!(image::load_from_memory(heph_expect_success!(
            part.base_texture_image_data()
                .ok_or("Missing embedded base-color texture.")
        )))
        .to_rgba8();
        let (min_filter, mag_filter, mipmap_filter) = heph_expect_success!(
            part.base_texture_sampler_filters()
                .ok_or("Missing base-color sampler filters.")
        );
        let (address_mode_u, address_mode_v) = heph_expect_success!(
            part.base_texture_sampler_address_modes()
                .ok_or("Missing base-color sampler addressing modes.")
        );

        let mut texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: image.width(),
                height: image.height(),
                format: TextureFormat::Rgba8Srgb,
                mip_level_count: match mipmap_filter.is_some() {
                    true => TextureOptions::max_mip_level_count(image.width(), image.height()),
                    false => 1,
                },
            },
            image.as_raw(),
            &[],
            &[]
        ));
        let mut arm_texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                mip_level_count: 1,
            },
            &[255, 255, 255, 255],
            &[],
            &[]
        ));
        let mut normal_texture = heph_expect_success!(renderer.create_texture(
            &TextureOptions {
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                mip_level_count: 1,
            },
            &[128, 128, 255, 255],
            &[],
            &[]
        ));

        let material = part.material();
        let uniforms = [
            [
                material.base_color[0],
                material.base_color[1],
                material.base_color[2],
                material.base_color[3],
            ],
            [material.roughness, material.metallicness, 0.0, 0.0],
            [
                lighting.direction.x,
                lighting.direction.y,
                lighting.direction.z,
                0.0,
            ],
            [
                lighting.color[0],
                lighting.color[1],
                lighting.color[2],
                lighting.intensity,
            ],
            [
                lighting.ambient[0],
                lighting.ambient[1],
                lighting.ambient[2],
                0.0,
            ],
            [camera.position.x, camera.position.y, camera.position.z, 1.0],
        ];
        let mut material_buffer = heph_expect_success!(
            renderer.create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
        );
        heph_expect_success!(renderer.write_buffer(
            material_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&uniforms)
        ));

        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        let matrices = [
            model.to_cols_array(),
            heph_expect_success!(camera.view_projection_matrix()).to_cols_array(),
            model.inverse().transpose().to_cols_array(),
        ];
        let mut uniform_buffer = heph_expect_success!(
            renderer.create_buffer(std::mem::size_of_val(&matrices), BufferUsage::Uniform)
        );
        heph_expect_success!(renderer.write_buffer(
            uniform_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&matrices)
        ));

        let mut joint_buffers = Vec::with_capacity(settings.frames_in_flight);
        for _ in 0..settings.frames_in_flight {
            joint_buffers.push(heph_expect_success!(renderer.create_buffer(
                joint_matrices.len() * std::mem::size_of::<[f32; 16]>(),
                BufferUsage::Storage,
            )));
        }
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
            min_filter,
            mag_filter,
            mipmap_filter: mipmap_filter.unwrap_or_default(),
            address_mode_u,
            address_mode_v,
            max_anisotropy,
            ..Default::default()
        }));

        let mut frame_index = 0;
        let start = Instant::now();
        loop {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let elapsed = start.elapsed().as_secs_f32();
            let clip_index = (elapsed / ANIMATION_DURATION.as_secs_f32()) as usize;
            if clip_index >= mesh.animations().len() {
                heph_expect_success!(renderer.end_frame());
                break;
            }

            let animation = &mesh.animations()[clip_index];
            let clip_time = elapsed % ANIMATION_DURATION.as_secs_f32();
            let time = match animation.duration() > 0.0 {
                true => clip_time % animation.duration(),
                false => 0.0,
            };

            transforms.clone_from_slice(&default_transforms);
            heph_expect_success!(animation.sample(time, &mut transforms));

            let matrices = heph_expect_success!(skeleton.matrices(&transforms));
            let joints: Vec<[f32; 16]> = heph_expect_success!(part.joint_matrices(&matrices))
                .iter()
                .map(Mat4::to_cols_array)
                .collect();
            let joint_buffer = &mut joint_buffers[frame_index];
            heph_expect_success!(renderer.write_buffer(
                joint_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&joints)
            ));

            let vertex_bindings = [ResourceBinding::buffer(
                0,
                vertex_buffer.as_ref(),
                0,
                vertex_buffer.size(),
            )];
            let resource_bindings = [
                ResourceBinding::texture(0, texture.as_ref()),
                ResourceBinding::sampler(1, sampler.as_ref()),
                ResourceBinding::texture(2, arm_texture.as_ref()),
                ResourceBinding::texture(3, normal_texture.as_ref()),
                ResourceBinding::buffer(4, material_buffer.as_ref(), 0, material_buffer.size()),
                ResourceBinding::buffer(5, uniform_buffer.as_ref(), 0, uniform_buffer.size()),
                ResourceBinding::buffer(6, joint_buffer.as_ref(), 0, joint_buffer.size()),
            ];
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                pipeline.as_mut(),
                &[&resource_bindings],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: Some(index_buffer.as_ref()),
                    vertex_bindings: &vertex_bindings,
                    draw_count: indices.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            heph_expect_success!(renderer.end_frame());

            frame_index = (frame_index + 1) % joint_buffers.len();
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        heph_expect_success!(renderer.destroy_texture(arm_texture.as_mut()));
        heph_expect_success!(renderer.destroy_texture(normal_texture.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(material_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(uniform_buffer.as_mut()));
        for joint_buffer in &mut joint_buffers {
            heph_expect_success!(renderer.destroy_buffer(joint_buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
    }

    pub(crate) fn test_render_exploding_mesh(&self) {
        const MESH_PATH: &str = "assets/ship/ship_pinnace_1k.gltf";
        const ANIMATION_DURATION: Duration = Duration::from_secs(5);
        const IMPACT_TIME: Duration = Duration::from_secs(1);
        const IMPACT_POINT: Vec3 = Vec3::new(4.0, 3.7, 0.0);
        const IMPACT_RADIUS: f32 = 2.5;

        let mut renderer = self.create_renderer_with_any_device(&[
            FeatureRequest::new(GeometryShaders, false),
            FeatureRequest::new(AnisotropicFiltering, false),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
        if !renderer
            .get_device()
            .unwrap()
            .supported_features()
            .contains(&GeometryShaders)
        {
            return;
        }
        let max_anisotropy = if let Some(device) = renderer.get_device() {
            match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            }
        } else {
            None
        };
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        let settings = Settings {
            frames_in_flight: 3,
            vsync: true,
            msaa,
            ..Default::default()
        };
        heph_expect_success!(renderer.set_settings(settings));

        let vert_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "camera_vert.spv"
        )));
        let geom_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "explode_geom.spv"
        )));
        let frag_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "mesh_frag.spv"
        )));
        let pipeline_options = GraphicsPipelineOptions {
            front_face: FrontFace::Clockwise,
            culling: CullingMode::Back,
            ..Default::default()
        };
        let mut pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &geom_shader, &frag_shader],
            &pipeline_options,
        ));
        let mut double_sided_pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &geom_shader, &frag_shader],
            &GraphicsPipelineOptions {
                culling: CullingMode::Disabled,
                ..pipeline_options
            },
        ));
        drop(vert_shader);
        drop(geom_shader);
        drop(frag_shader);

        let mesh = heph_expect_success!(Mesh::from_file(MESH_PATH));
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for part in mesh.parts() {
            let positions = heph_expect_success!(part.vertices(&[MeshVertexAttribute::Position]));
            for position in positions.as_chunks::<3>().0 {
                let position = Vec3::from_slice(position);
                min = min.min(position);
                max = max.max(position);
            }
        }
        let center = (min + max) * 0.5;
        let transform = Transform::new(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::splat(3.0 / (max - min).max_element()),
        );

        let lighting = Lighting {
            direction: Vec3::new(0.5, -0.8, 1.0),
            intensity: 3.0,
            ambient: [0.15, 0.15, 0.15],
            ..Default::default()
        };
        let mut camera = Camera::new(Projection::Perspective {
            vertical_fov: std::f32::consts::FRAC_PI_3,
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        });
        camera.position = Vec3::new(2.4, 0.0, -1.2);
        heph_expect_success!(camera.look_at(&Vec3::new(0.0, -0.4, 0.0), &Vec3::Y));

        let mesh_directory = heph_expect_success!(
            Path::new(MESH_PATH)
                .parent()
                .ok_or("Missing mesh directory.")
        );
        let mut textures = HashMap::new();
        let mut part_buffers = Vec::with_capacity(mesh.part_count());
        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        for part in mesh.parts() {
            let vertex_attributes = [
                MeshVertexAttribute::Position,
                MeshVertexAttribute::Normal,
                MeshVertexAttribute::TextureCoordinates(heph_expect_success!(
                    part.base_texture_uv_set()
                        .ok_or("Missing base-color texture UV set.")
                )),
            ];
            let mut vertices = heph_expect_success!(part.vertices(&vertex_attributes));
            let component_count = part.vertex_component_count(&vertex_attributes);
            for vertex in vertices.chunks_exact_mut(component_count) {
                vertex[0] -= center.x;
                vertex[1] -= center.y;
                vertex[2] -= center.z;
            }
            let vertex_count = vertices.len() / component_count;
            let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
                vertex_count * part.vertex_size_bytes(&vertex_attributes),
                BufferUsage::Vertex,
            ));
            heph_expect_success!(renderer.write_buffer(
                vertex_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&vertices)
            ));

            let indices = part.indices();
            let mut index_buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(indices), BufferUsage::Index,)
            );
            heph_expect_success!(renderer.write_buffer(
                index_buffer.as_mut(),
                0,
                bytemuck::cast_slice(indices)
            ));

            let part_textures = [
                (
                    heph_expect_success!(
                        part.base_texture_image_uri()
                            .ok_or("Missing base-color texture URI.")
                    ),
                    TextureFormat::Rgba8Srgb,
                ),
                (
                    heph_expect_success!(
                        part.arm_texture_image_uri()
                            .ok_or("Missing metallic-roughness texture URI.")
                    ),
                    TextureFormat::Rgba8Unorm,
                ),
                (
                    heph_expect_success!(
                        part.normal_texture_image_uri()
                            .ok_or("Missing normal texture URI.")
                    ),
                    TextureFormat::Rgba8Unorm,
                ),
            ]
            .map(|(uri, format)| {
                let _ = textures.entry(uri.to_owned()).or_insert_with(|| {
                    let image =
                        heph_expect_success!(image::open(mesh_directory.join(uri))).to_rgba8();
                    heph_expect_success!(renderer.create_texture(
                        &TextureOptions {
                            width: image.width(),
                            height: image.height(),
                            format,
                            mip_level_count: TextureOptions::max_mip_level_count(
                                image.width(),
                                image.height()
                            ),
                        },
                        image.as_raw(),
                        &[],
                        &[]
                    ))
                });
                uri.to_owned()
            });
            let material = part.material();
            let uniforms = [
                [
                    material.base_color[0],
                    material.base_color[1],
                    material.base_color[2],
                    material.base_color[3],
                ],
                [
                    material.roughness,
                    material.metallicness,
                    material.normal_scale,
                    0.0,
                ],
                [
                    lighting.direction.x,
                    lighting.direction.y,
                    lighting.direction.z,
                    0.0,
                ],
                [
                    lighting.color[0],
                    lighting.color[1],
                    lighting.color[2],
                    lighting.intensity,
                ],
                [
                    lighting.ambient[0],
                    lighting.ambient[1],
                    lighting.ambient[2],
                    0.0,
                ],
                [camera.position.x, camera.position.y, camera.position.z, 1.0],
            ];
            let mut material_buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
            );
            heph_expect_success!(renderer.write_buffer(
                material_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&uniforms)
            ));

            part_buffers.push((
                vertex_buffer,
                index_buffer,
                indices.len() as u32,
                part_textures,
                material_buffer,
                part.is_double_sided(),
            ));
        }

        let part_textures: Vec<_> = part_buffers
            .iter()
            .map(|(_, _, _, uris, _, _)| uris.each_ref().map(|uri| textures[uri].as_ref()))
            .collect();

        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        let model = heph_expect_success!(transform.matrix());
        let matrices = [
            model.to_cols_array(),
            heph_expect_success!(camera.view_projection_matrix()).to_cols_array(),
            Mat4::from_mat3(heph_expect_success!(transform.normal_matrix())).to_cols_array(),
        ];
        let mut uniform_buffer = heph_expect_success!(
            renderer.create_buffer(std::mem::size_of_val(&matrices), BufferUsage::Uniform)
        );
        heph_expect_success!(renderer.write_buffer(
            uniform_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&matrices)
        ));

        let impact_point = model.transform_point3(IMPACT_POINT - center);
        let impact_radius = IMPACT_RADIUS * transform.scale.x;
        let mut explosion_buffers = Vec::with_capacity(settings.frames_in_flight);
        for _ in 0..settings.frames_in_flight {
            explosion_buffers.push(heph_expect_success!(
                renderer.create_buffer(std::mem::size_of::<[f32; 8]>(), BufferUsage::Uniform)
            ));
        }
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::Repeat,
            max_anisotropy,
            ..Default::default()
        }));

        let mut frame_index = 0;
        let start = Instant::now();
        loop {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let elapsed = start.elapsed();
            let time = elapsed.as_secs_f32() - IMPACT_TIME.as_secs_f32();
            let explosion = [
                impact_point.x,
                impact_point.y,
                impact_point.z,
                impact_radius,
                time,
                0.0,
                0.0,
                0.0,
            ];
            let explosion_buffer = &mut explosion_buffers[frame_index];
            heph_expect_success!(renderer.write_buffer(
                explosion_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&explosion)
            ));

            for (
                (vertex_buffer, index_buffer, index_count, _, material_buffer, double_sided),
                [texture, arm_texture, normal_texture],
            ) in part_buffers.iter().zip(&part_textures)
            {
                let vertex_bindings = [ResourceBinding::buffer(
                    0,
                    vertex_buffer.as_ref(),
                    0,
                    vertex_buffer.size(),
                )];
                let resource_bindings = [
                    ResourceBinding::texture(0, *texture),
                    ResourceBinding::sampler(1, sampler.as_ref()),
                    ResourceBinding::texture(2, *arm_texture),
                    ResourceBinding::texture(3, *normal_texture),
                    ResourceBinding::buffer(4, material_buffer.as_ref(), 0, material_buffer.size()),
                    ResourceBinding::buffer(5, uniform_buffer.as_ref(), 0, uniform_buffer.size()),
                    ResourceBinding::buffer(
                        6,
                        explosion_buffer.as_ref(),
                        0,
                        explosion_buffer.size(),
                    ),
                ];
                heph_expect_success!(renderer.record_graphics_command(
                    DISPLAY_CANVAS,
                    match double_sided {
                        true => double_sided_pipeline.as_mut(),
                        false => pipeline.as_mut(),
                    },
                    &[&resource_bindings],
                    &GraphicsCommandArgs::VertexArgs {
                        index_buffer: Some(index_buffer.as_ref()),
                        vertex_bindings: &vertex_bindings,
                        draw_count: *index_count,
                        instance_count: 1
                    },
                    &[],
                    &[]
                ));
            }
            heph_expect_success!(renderer.end_frame());

            frame_index = (frame_index + 1) % explosion_buffers.len();
            if elapsed >= ANIMATION_DURATION {
                break;
            }
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        for texture in textures.values_mut() {
            heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        }

        for (vertex_buffer, index_buffer, _, _, material_buffer, _) in &mut part_buffers {
            heph_expect_success!(renderer.destroy_buffer(material_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_buffer(uniform_buffer.as_mut()));
        for explosion_buffer in &mut explosion_buffers {
            heph_expect_success!(renderer.destroy_buffer(explosion_buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(double_sided_pipeline.as_mut()));
    }

    pub(crate) fn test_render_compressed_assets(&self) {
        const SCENE_DIRECTORY: &str = "assets/medieval_courtyard_scene";
        const SKY_PATH: &str = "assets/medieval_courtyard_scene/river_rocks_1k.dds";
        const MESH_NAMES: [&str; 9] = [
            "cobblestone_floor_04_1k",
            "cobblestone_large_01_1k",
            "potted_plant_01_1k",
            "potted_plant_02_1k",
            "rock_moss_set_02_1k",
            "wooden_barrels_01_1k",
            "wooden_crate_01_1k",
            "wooden_crate_02_1k",
            "wooden_lantern_01_1k",
        ];
        const MESH_SPACING: f32 = 1.4;

        let create_pipeline = |renderer: &mut TestRenderer,
                               vertex_shader: &str,
                               fragment_shader: &str,
                               options: &GraphicsPipelineOptions| {
            let vert_shader =
                heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/{vertex_shader}")));
            let frag_shader = heph_expect_success!(Shader::from_file(format!(
                "{SHADERS_DIR}/{fragment_shader}"
            )));
            heph_expect_success!(
                renderer.create_graphics_pipeline(&[&vert_shader, &frag_shader], options)
            )
        };
        let create_texture = |renderer: &mut TestRenderer, path: &Path, srgb: bool| {
            let dds = heph_expect_success!(Dds::read(heph_expect_success!(File::open(path))));
            let format = match heph_expect_success!(
                dds.get_dxgi_format().ok_or("Missing DDS pixel format.")
            ) {
                DxgiFormat::BC1_UNorm_sRGB => TextureFormat::Bc1Srgb,
                DxgiFormat::BC2_UNorm_sRGB => TextureFormat::Bc2Srgb,
                DxgiFormat::BC3_UNorm_sRGB => TextureFormat::Bc3Srgb,
                DxgiFormat::BC4_UNorm => TextureFormat::Bc4Unorm,
                DxgiFormat::BC5_UNorm => TextureFormat::Bc5Unorm,
                DxgiFormat::BC6H_UF16 => TextureFormat::Bc6hUfloat,
                DxgiFormat::BC7_UNorm => match srgb {
                    true => TextureFormat::Bc7Srgb,
                    false => TextureFormat::Bc7Unorm,
                },
                format => panic!("Unsupported DDS pixel format: {format:?}"),
            };
            heph_expect_success!(renderer.create_texture(
                &TextureOptions {
                    width: dds.get_width(),
                    height: dds.get_height(),
                    format,
                    mip_level_count: dds.get_num_mipmap_levels(),
                },
                heph_expect_success!(dds.get_data(0)),
                &[],
                &[]
            ))
        };

        let mut renderer = self.create_renderer_with_any_device(&[
            FeatureRequest::new(BcTextures, false),
            FeatureRequest::new(AnisotropicFiltering, false),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
        if renderer
            .get_device()
            .map(|d| !d.supported_features().contains(&BcTextures))
            .unwrap_or(true)
        {
            return;
        }
        let max_anisotropy = if let Some(device) = renderer.get_device() {
            match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            }
        } else {
            None
        };
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        let settings = Settings {
            frames_in_flight: 3,
            vsync: true,
            msaa,
            ..Default::default()
        };
        heph_expect_success!(renderer.set_settings(settings));

        let mut sky_pipeline = create_pipeline(
            &mut renderer,
            "canvas_vert.spv",
            "canvas_frag.spv",
            &GraphicsPipelineOptions {
                depth_test: false,
                depth_write: false,
                ..Default::default()
            },
        );
        let mesh_pipeline_options = GraphicsPipelineOptions {
            front_face: FrontFace::Clockwise,
            culling: CullingMode::Back,
            ..Default::default()
        };
        let mut mesh_pipeline = create_pipeline(
            &mut renderer,
            "camera_vert.spv",
            "compressed_mesh_frag.spv",
            &mesh_pipeline_options,
        );
        let mut double_sided_mesh_pipeline = create_pipeline(
            &mut renderer,
            "camera_vert.spv",
            "compressed_mesh_frag.spv",
            &GraphicsPipelineOptions {
                culling: CullingMode::Disabled,
                ..mesh_pipeline_options
            },
        );

        let lighting = Lighting {
            direction: Vec3::new(0.5, -0.8, 1.0),
            intensity: 3.0,
            ambient: [0.15, 0.15, 0.15],
            ..Default::default()
        };
        let mut camera = Camera::new(Projection::Perspective {
            vertical_fov: std::f32::consts::FRAC_PI_3,
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        });
        camera.position = Vec3::new(0.0, 2.2, -4.0);
        heph_expect_success!(camera.look_at(&Vec3::ZERO, &Vec3::Y));
        let mut transform = Transform::default();

        let sky_vertices: [[f32; 4]; 6] = [
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let mut sky_vertex_buffer = heph_expect_success!(
            renderer.create_buffer(std::mem::size_of_val(&sky_vertices), BufferUsage::Vertex)
        );
        heph_expect_success!(renderer.write_buffer(
            sky_vertex_buffer.as_mut(),
            0,
            bytemuck::cast_slice(&sky_vertices)
        ));

        let mut textures = HashMap::new();
        let mut part_buffers = Vec::new();
        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        let mut sky_texture = create_texture(&mut renderer, Path::new(SKY_PATH), false);
        for (mesh_index, mesh_name) in MESH_NAMES.iter().enumerate() {
            let mesh_directory = Path::new(SCENE_DIRECTORY).join(mesh_name);
            let mesh = heph_expect_success!(Mesh::from_file(
                mesh_directory.join(format!("{mesh_name}.gltf"))
            ));
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for part in mesh.parts() {
                let positions =
                    heph_expect_success!(part.vertices(&[MeshVertexAttribute::Position]));
                for position in positions.as_chunks::<3>().0 {
                    let position = Vec3::from_slice(position);
                    min = min.min(position);
                    max = max.max(position);
                }
            }
            let center = (min + max) * 0.5;
            let scale = 1.0 / (max - min).max_element();
            let offset = Vec3::new(
                (mesh_index % 3) as f32 - 1.0,
                0.0,
                (mesh_index / 3) as f32 - 1.0,
            ) * MESH_SPACING;

            for part in mesh.parts() {
                let vertex_attributes = [
                    MeshVertexAttribute::Position,
                    MeshVertexAttribute::Normal,
                    MeshVertexAttribute::TextureCoordinates(heph_expect_success!(
                        part.base_texture_uv_set()
                            .ok_or("Missing base-color texture UV set.")
                    )),
                ];
                let mut vertices = heph_expect_success!(part.vertices(&vertex_attributes));
                let component_count = part.vertex_component_count(&vertex_attributes);
                for vertex in vertices.chunks_exact_mut(component_count) {
                    let position = (Vec3::from_slice(&vertex[..3]) - center) * scale + offset;
                    vertex[..3].copy_from_slice(&position.to_array());
                }
                let vertex_count = vertices.len() / component_count;
                let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
                    vertex_count * part.vertex_size_bytes(&vertex_attributes),
                    BufferUsage::Vertex,
                ));
                heph_expect_success!(renderer.write_buffer(
                    vertex_buffer.as_mut(),
                    0,
                    bytemuck::cast_slice(&vertices)
                ));

                let indices = part.indices();
                let mut index_buffer = heph_expect_success!(
                    renderer.create_buffer(std::mem::size_of_val(indices), BufferUsage::Index)
                );
                heph_expect_success!(renderer.write_buffer(
                    index_buffer.as_mut(),
                    0,
                    bytemuck::cast_slice(indices)
                ));

                let part_textures = [
                    (
                        heph_expect_success!(
                            part.base_texture_image_uri()
                                .ok_or("Missing base-color texture URI.")
                        ),
                        true,
                    ),
                    (
                        heph_expect_success!(
                            part.arm_texture_image_uri()
                                .ok_or("Missing metallic-roughness texture URI.")
                        ),
                        false,
                    ),
                    (
                        heph_expect_success!(
                            part.normal_texture_image_uri()
                                .ok_or("Missing normal texture URI.")
                        ),
                        false,
                    ),
                ]
                .map(|(uri, srgb)| {
                    let path = mesh_directory.join(uri).with_extension("dds");
                    let _ = textures
                        .entry(path.clone())
                        .or_insert_with(|| create_texture(&mut renderer, &path, srgb));
                    path
                });
                let roughness_only =
                    textures[&part_textures[1]].format() == TextureFormat::Bc4Unorm;
                let material = part.material();
                let uniforms = [
                    [
                        material.base_color[0],
                        material.base_color[1],
                        material.base_color[2],
                        material.base_color[3],
                    ],
                    [
                        material.roughness,
                        material.metallicness,
                        material.normal_scale,
                        f32::from(roughness_only),
                    ],
                    [
                        lighting.direction.x,
                        lighting.direction.y,
                        lighting.direction.z,
                        0.0,
                    ],
                    [
                        lighting.color[0],
                        lighting.color[1],
                        lighting.color[2],
                        lighting.intensity,
                    ],
                    [
                        lighting.ambient[0],
                        lighting.ambient[1],
                        lighting.ambient[2],
                        0.0,
                    ],
                    [camera.position.x, camera.position.y, camera.position.z, 1.0],
                ];
                let mut material_buffer = heph_expect_success!(
                    renderer.create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
                );
                heph_expect_success!(renderer.write_buffer(
                    material_buffer.as_mut(),
                    0,
                    bytemuck::cast_slice(&uniforms)
                ));

                part_buffers.push((
                    vertex_buffer,
                    index_buffer,
                    indices.len() as u32,
                    part_textures,
                    material_buffer,
                    part.is_double_sided(),
                ));
            }
        }

        let part_textures: Vec<_> = part_buffers
            .iter()
            .map(|(_, _, _, paths, _, _)| paths.each_ref().map(|path| textures[path].as_ref()))
            .collect();

        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        let mut uniform_buffers = Vec::with_capacity(settings.frames_in_flight);
        for _ in 0..settings.frames_in_flight {
            uniform_buffers.push(heph_expect_success!(
                renderer.create_buffer(std::mem::size_of::<[[f32; 16]; 3]>(), BufferUsage::Uniform)
            ));
        }
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::Repeat,
            max_anisotropy,
            ..Default::default()
        }));

        let mut frame_index = 0;
        let start = Instant::now();
        loop {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let sky_vertex_bindings = [ResourceBinding::buffer(
                0,
                sky_vertex_buffer.as_ref(),
                0,
                sky_vertex_buffer.size(),
            )];
            let sky_resource_bindings = [
                ResourceBinding::texture(0, sky_texture.as_ref()),
                ResourceBinding::sampler(1, sampler.as_ref()),
            ];
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                sky_pipeline.as_mut(),
                &[&sky_resource_bindings],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &sky_vertex_bindings,
                    draw_count: sky_vertices.len() as u32,
                    instance_count: 1
                },
                &[],
                &[]
            ));

            let progress =
                (start.elapsed().as_secs_f32() / ANIMATION_DURATION.as_secs_f32()).min(1.0);
            transform.rotation = Quat::from_rotation_y(progress * std::f32::consts::TAU);
            let matrices = [
                heph_expect_success!(transform.matrix()).to_cols_array(),
                heph_expect_success!(camera.view_projection_matrix()).to_cols_array(),
                Mat4::from_mat3(heph_expect_success!(transform.normal_matrix())).to_cols_array(),
            ];

            let uniform_buffer = &mut uniform_buffers[frame_index];
            heph_expect_success!(renderer.write_buffer(
                uniform_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&matrices)
            ));

            for (
                (vertex_buffer, index_buffer, index_count, _, material_buffer, double_sided),
                [texture, arm_texture, normal_texture],
            ) in part_buffers.iter().zip(&part_textures)
            {
                let vertex_bindings = [ResourceBinding::buffer(
                    0,
                    vertex_buffer.as_ref(),
                    0,
                    vertex_buffer.size(),
                )];
                let resource_bindings = [
                    ResourceBinding::texture(0, *texture),
                    ResourceBinding::sampler(1, sampler.as_ref()),
                    ResourceBinding::texture(2, *arm_texture),
                    ResourceBinding::texture(3, *normal_texture),
                    ResourceBinding::buffer(4, material_buffer.as_ref(), 0, material_buffer.size()),
                    ResourceBinding::buffer(5, uniform_buffer.as_ref(), 0, uniform_buffer.size()),
                ];
                heph_expect_success!(renderer.record_graphics_command(
                    DISPLAY_CANVAS,
                    match double_sided {
                        true => double_sided_mesh_pipeline.as_mut(),
                        false => mesh_pipeline.as_mut(),
                    },
                    &[&resource_bindings],
                    &GraphicsCommandArgs::VertexArgs {
                        index_buffer: Some(index_buffer.as_ref()),
                        vertex_bindings: &vertex_bindings,
                        draw_count: *index_count,
                        instance_count: 1
                    },
                    &[],
                    &[]
                ));
            }
            heph_expect_success!(renderer.end_frame());

            frame_index = (frame_index + 1) % uniform_buffers.len();
            if progress == 1.0 {
                break;
            }
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        heph_expect_success!(renderer.destroy_texture(sky_texture.as_mut()));
        for texture in textures.values_mut() {
            heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        }

        for (vertex_buffer, index_buffer, _, _, material_buffer, _) in &mut part_buffers {
            heph_expect_success!(renderer.destroy_buffer(material_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        }
        for uniform_buffer in &mut uniform_buffers {
            heph_expect_success!(renderer.destroy_buffer(uniform_buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_buffer(sky_vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(mesh_pipeline.as_mut()));
        heph_expect_success!(
            renderer.destroy_graphics_pipeline(double_sided_mesh_pipeline.as_mut())
        );
        heph_expect_success!(renderer.destroy_graphics_pipeline(sky_pipeline.as_mut()));
    }

    fn load_exr(&self, path: &str, channel_names: [&str; 3]) -> image::RgbaImage {
        let layer =
            heph_expect_success!(exr::prelude::read_first_flat_layer_from_file(path)).layer_data;
        let mut channels = channel_names.map(|name| {
            heph_expect_success!(
                layer
                    .channel_data
                    .list
                    .iter()
                    .find(|channel| channel.name == *name)
                    .ok_or("Missing EXR channel.")
            )
            .sample_data
            .values_as_f32()
        });
        image::RgbaImage::from_fn(
            layer.size.width() as u32,
            layer.size.height() as u32,
            |_, _| {
                let [r, g, b] = std::array::from_fn(|i| {
                    (heph_expect_success!(channels[i].next().ok_or("Missing EXR sample."))
                        .clamp(0.0, 1.0)
                        * 255.0)
                        .round() as u8
                });
                image::Rgba([r, g, b, 255])
            },
        )
    }

    fn displace_vertices(
        &self,
        vertices: &mut [SphereVertex],
        displacement: &HeightMap,
        material: &MaterialProperties,
    ) {
        for vertex in vertices {
            let u = vertex[6];
            let v = vertex[7];
            let u = if v == 0.0 || v == 1.0 { 0.0 } else { u };
            let x = u.rem_euclid(1.0) * displacement.width() as f32 - 0.5;
            let y = (v * displacement.height() as f32 - 0.5)
                .clamp(0.0, (displacement.height() - 1) as f32);
            let x0 = (x.floor() as i32).rem_euclid(displacement.width() as i32) as u32;
            let x1 = (x0 + 1) % displacement.width();
            let y0 = y.floor() as u32;
            let y1 = (y0 + 1).min(displacement.height() - 1);
            let tx = x - x.floor();
            let ty = y - y.floor();
            let top = displacement.get_pixel(x0, y0)[0] as f32 * (1.0 - tx)
                + displacement.get_pixel(x1, y0)[0] as f32 * tx;
            let bottom = displacement.get_pixel(x0, y1)[0] as f32 * (1.0 - tx)
                + displacement.get_pixel(x1, y1)[0] as f32 * tx;

            let height = (top * (1.0 - ty) + bottom * ty) / u16::MAX as f32;
            let offset = height * material.displacement_scale + material.displacement_bias;
            for axis in 0..3 {
                vertex[axis] += vertex[axis + 3] * offset;
            }
        }
    }

    fn sphere_position(&self, radius: f32, x_offset: f32, u: f32, v: f32) -> [f32; 3] {
        if v == 0.0 {
            return [x_offset, radius, 0.0];
        }
        if v == 1.0 {
            return [x_offset, -radius, 0.0];
        }
        let theta = v * std::f32::consts::PI;
        let phi = u.rem_euclid(1.0) * std::f32::consts::TAU;
        let sin_theta = theta.sin();
        [
            x_offset + radius * sin_theta * phi.cos(),
            radius * theta.cos(),
            radius * sin_theta * phi.sin(),
        ]
    }

    fn sphere_vertices(&self, radius: f32, x_offset: f32) -> Vec<SphereVertex> {
        let mut vertices = Vec::with_capacity(
            BROKEN_BRICK_WALL_LATITUDE_SEGMENTS * BROKEN_BRICK_WALL_LONGITUDE_SEGMENTS * 6,
        );

        for y in 0..BROKEN_BRICK_WALL_LATITUDE_SEGMENTS {
            let v0 = y as f32 / BROKEN_BRICK_WALL_LATITUDE_SEGMENTS as f32;
            let v1 = (y + 1) as f32 / BROKEN_BRICK_WALL_LATITUDE_SEGMENTS as f32;

            for x in 0..BROKEN_BRICK_WALL_LONGITUDE_SEGMENTS {
                let u0 = x as f32 / BROKEN_BRICK_WALL_LONGITUDE_SEGMENTS as f32;
                let u1 = (x + 1) as f32 / BROKEN_BRICK_WALL_LONGITUDE_SEGMENTS as f32;

                let p00 = self.sphere_position(radius, x_offset, u0, v0);
                let p10 = self.sphere_position(radius, x_offset, u1, v0);
                let p01 = self.sphere_position(radius, x_offset, u0, v1);
                let p11 = self.sphere_position(radius, x_offset, u1, v1);

                let n00 = [
                    (p00[0] - x_offset) / radius,
                    p00[1] / radius,
                    p00[2] / radius,
                ];
                let n10 = [
                    (p10[0] - x_offset) / radius,
                    p10[1] / radius,
                    p10[2] / radius,
                ];
                let n01 = [
                    (p01[0] - x_offset) / radius,
                    p01[1] / radius,
                    p01[2] / radius,
                ];
                let n11 = [
                    (p11[0] - x_offset) / radius,
                    p11[1] / radius,
                    p11[2] / radius,
                ];
                let texture_u0 = u0 * BROKEN_BRICK_WALL_TEXTURE_REPEATS_U;
                let texture_u1 = u1 * BROKEN_BRICK_WALL_TEXTURE_REPEATS_U;

                vertices.extend_from_slice(&[
                    [
                        p00[0], p00[1], p00[2], n00[0], n00[1], n00[2], texture_u0, v0,
                    ],
                    [
                        p10[0], p10[1], p10[2], n10[0], n10[1], n10[2], texture_u1, v0,
                    ],
                    [
                        p11[0], p11[1], p11[2], n11[0], n11[1], n11[2], texture_u1, v1,
                    ],
                    [
                        p00[0], p00[1], p00[2], n00[0], n00[1], n00[2], texture_u0, v0,
                    ],
                    [
                        p11[0], p11[1], p11[2], n11[0], n11[1], n11[2], texture_u1, v1,
                    ],
                    [
                        p01[0], p01[1], p01[2], n01[0], n01[1], n01[2], texture_u0, v1,
                    ],
                ]);
            }
        }

        vertices
    }

    pub(crate) fn test_render_mesh_shaders(&self) {
        const MESH_PATH: &str = "assets/ship/ship_pinnace_1k.gltf";
        const ANIMATION_DURATION: Duration = Duration::from_secs(5);
        const TRIANGLES_PER_MESHLET: usize = 64;
        const MESHLETS_PER_TASK: usize = 32;

        let mut renderer = self.create_renderer_with_any_device(&[
            FeatureRequest::new(MeshShaders, false),
            FeatureRequest::new(AnisotropicFiltering, false),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
        if !renderer
            .get_device()
            .unwrap()
            .supported_features()
            .contains(&MeshShaders)
        {
            return;
        }
        let max_anisotropy = if let Some(device) = renderer.get_device() {
            match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            }
        } else {
            None
        };
        let Some(&msaa) = renderer
            .get_device()
            .and_then(|device| device.supported_msaa_levels().last())
        else {
            panic!("Failed to get a supported MSAA sample count.");
        };
        let settings = Settings {
            frames_in_flight: 3,
            vsync: true,
            msaa,
            ..Default::default()
        };
        heph_expect_success!(renderer.set_settings(settings));

        let task_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "meshlet_task.spv"
        )));
        let mesh_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "meshlet_mesh.spv"
        )));
        let frag_shader = heph_expect_success!(Shader::from_file(format!(
            "{}/{}",
            SHADERS_DIR, "mesh_frag.spv"
        )));
        let pipeline_options = GraphicsPipelineOptions {
            front_face: FrontFace::Clockwise,
            culling: CullingMode::Back,
            ..Default::default()
        };
        let mut pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&task_shader, &mesh_shader, &frag_shader],
            &pipeline_options
        ));
        let mut double_sided_pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&task_shader, &mesh_shader, &frag_shader],
            &GraphicsPipelineOptions {
                culling: CullingMode::Disabled,
                ..pipeline_options
            },
        ));
        drop(task_shader);
        drop(mesh_shader);
        drop(frag_shader);

        let mesh = heph_expect_success!(Mesh::from_file(MESH_PATH));
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for part in mesh.parts() {
            let positions = heph_expect_success!(part.vertices(&[MeshVertexAttribute::Position]));
            for position in positions.as_chunks::<3>().0 {
                let position = Vec3::from_slice(position);
                min = min.min(position);
                max = max.max(position);
            }
        }
        let center = (min + max) * 0.5;
        let mut transform = Transform::new(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::splat(3.0 / (max - min).max_element()),
        );

        let lighting = Lighting {
            direction: Vec3::new(0.5, -0.8, 1.0),
            intensity: 3.0,
            ambient: [0.15, 0.15, 0.15],
            ..Default::default()
        };
        let mut camera = Camera::new(Projection::Perspective {
            vertical_fov: std::f32::consts::FRAC_PI_3,
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        });
        camera.position = Vec3::new(1.6, 1.0, -3.0);
        heph_expect_success!(camera.look_at(&Vec3::ZERO, &Vec3::Y));

        let mesh_directory = heph_expect_success!(
            Path::new(MESH_PATH)
                .parent()
                .ok_or("Missing mesh directory.")
        );
        let mut textures = HashMap::new();
        let mut part_buffers = Vec::with_capacity(mesh.part_count());
        heph_expect_success!(renderer.begin_frame());
        heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));
        for part in mesh.parts() {
            let vertex_attributes = [
                MeshVertexAttribute::Position,
                MeshVertexAttribute::Normal,
                MeshVertexAttribute::TextureCoordinates(heph_expect_success!(
                    part.base_texture_uv_set()
                        .ok_or("Missing base-color texture UV set.")
                )),
            ];
            let mut vertices = heph_expect_success!(part.vertices(&vertex_attributes));
            let component_count = part.vertex_component_count(&vertex_attributes);
            for vertex in vertices.chunks_exact_mut(component_count) {
                vertex[0] -= center.x;
                vertex[1] -= center.y;
                vertex[2] -= center.z;
            }
            let vertex_count = vertices.len() / component_count;
            let mut vertex_buffer = heph_expect_success!(renderer.create_buffer(
                vertex_count * part.vertex_size_bytes(&vertex_attributes),
                BufferUsage::Storage,
            ));
            heph_expect_success!(renderer.write_buffer(
                vertex_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&vertices)
            ));

            let indices = part.indices();
            let mut index_buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(indices), BufferUsage::Storage)
            );
            heph_expect_success!(renderer.write_buffer(
                index_buffer.as_mut(),
                0,
                bytemuck::cast_slice(indices)
            ));

            let part_textures = [
                (
                    heph_expect_success!(
                        part.base_texture_image_uri()
                            .ok_or("Missing base-color texture URI.")
                    ),
                    TextureFormat::Rgba8Srgb,
                ),
                (
                    heph_expect_success!(
                        part.arm_texture_image_uri()
                            .ok_or("Missing metallic-roughness texture URI.")
                    ),
                    TextureFormat::Rgba8Unorm,
                ),
                (
                    heph_expect_success!(
                        part.normal_texture_image_uri()
                            .ok_or("Missing normal texture URI.")
                    ),
                    TextureFormat::Rgba8Unorm,
                ),
            ]
            .map(|(uri, format)| {
                let _ = textures.entry(uri.to_owned()).or_insert_with(|| {
                    let image =
                        heph_expect_success!(image::open(mesh_directory.join(uri))).to_rgba8();
                    heph_expect_success!(renderer.create_texture(
                        &TextureOptions {
                            width: image.width(),
                            height: image.height(),
                            format,
                            mip_level_count: TextureOptions::max_mip_level_count(
                                image.width(),
                                image.height()
                            ),
                        },
                        image.as_raw(),
                        &[],
                        &[]
                    ))
                });
                uri.to_owned()
            });
            let material = part.material();
            let uniforms = [
                [
                    material.base_color[0],
                    material.base_color[1],
                    material.base_color[2],
                    material.base_color[3],
                ],
                [
                    material.roughness,
                    material.metallicness,
                    material.normal_scale,
                    0.0,
                ],
                [
                    lighting.direction.x,
                    lighting.direction.y,
                    lighting.direction.z,
                    0.0,
                ],
                [
                    lighting.color[0],
                    lighting.color[1],
                    lighting.color[2],
                    lighting.intensity,
                ],
                [
                    lighting.ambient[0],
                    lighting.ambient[1],
                    lighting.ambient[2],
                    0.0,
                ],
                [camera.position.x, camera.position.y, camera.position.z, 1.0],
            ];
            let mut material_buffer = heph_expect_success!(
                renderer.create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
            );
            heph_expect_success!(renderer.write_buffer(
                material_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&uniforms)
            ));

            part_buffers.push((
                vertex_buffer,
                index_buffer,
                (indices.len() / 3)
                    .div_ceil(TRIANGLES_PER_MESHLET)
                    .div_ceil(MESHLETS_PER_TASK) as u32,
                part_textures,
                material_buffer,
                part.is_double_sided(),
            ));
        }

        let part_textures: Vec<_> = part_buffers
            .iter()
            .map(|(_, _, _, uris, _, _)| uris.each_ref().map(|uri| textures[uri].as_ref()))
            .collect();

        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        let mut uniform_buffers = Vec::with_capacity(settings.frames_in_flight);
        for _ in 0..settings.frames_in_flight {
            uniform_buffers.push(heph_expect_success!(
                renderer.create_buffer(std::mem::size_of::<[[f32; 16]; 3]>(), BufferUsage::Uniform)
            ));
        }
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::Repeat,
            max_anisotropy,
            ..Default::default()
        }));

        let mut frame_index = 0;
        let start = Instant::now();
        loop {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]));

            let progress =
                (start.elapsed().as_secs_f32() / ANIMATION_DURATION.as_secs_f32()).min(1.0);
            transform.rotation = Quat::from_rotation_y(progress * std::f32::consts::TAU);
            let matrices = [
                heph_expect_success!(transform.matrix()).to_cols_array(),
                heph_expect_success!(camera.view_projection_matrix()).to_cols_array(),
                Mat4::from_mat3(heph_expect_success!(transform.normal_matrix())).to_cols_array(),
            ];

            let uniform_buffer = &mut uniform_buffers[frame_index];
            heph_expect_success!(renderer.write_buffer(
                uniform_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&matrices)
            ));

            for (
                (vertex_buffer, index_buffer, task_count, _, material_buffer, double_sided),
                [texture, arm_texture, normal_texture],
            ) in part_buffers.iter().zip(&part_textures)
            {
                let resource_bindings = [
                    ResourceBinding::texture(0, *texture),
                    ResourceBinding::sampler(1, sampler.as_ref()),
                    ResourceBinding::texture(2, *arm_texture),
                    ResourceBinding::texture(3, *normal_texture),
                    ResourceBinding::buffer(4, material_buffer.as_ref(), 0, material_buffer.size()),
                    ResourceBinding::buffer(5, uniform_buffer.as_ref(), 0, uniform_buffer.size()),
                    ResourceBinding::buffer(6, vertex_buffer.as_ref(), 0, vertex_buffer.size()),
                    ResourceBinding::buffer(7, index_buffer.as_ref(), 0, index_buffer.size()),
                ];
                heph_expect_success!(renderer.record_graphics_command(
                    DISPLAY_CANVAS,
                    match double_sided {
                        true => double_sided_pipeline.as_mut(),
                        false => pipeline.as_mut(),
                    },
                    &[&resource_bindings],
                    &GraphicsCommandArgs::MeshArgs {
                        group_count: (*task_count, 1, 1),
                    },
                    &[],
                    &[]
                ));
            }
            heph_expect_success!(renderer.end_frame());

            frame_index = (frame_index + 1) % uniform_buffers.len();
            if progress == 1.0 {
                break;
            }
        }

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        for texture in textures.values_mut() {
            heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        }

        for (vertex_buffer, index_buffer, _, _, material_buffer, _) in &mut part_buffers {
            heph_expect_success!(renderer.destroy_buffer(material_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
            heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        }
        for uniform_buffer in &mut uniform_buffers {
            heph_expect_success!(renderer.destroy_buffer(uniform_buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_graphics_pipeline(pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(double_sided_pipeline.as_mut()));
    }
}
