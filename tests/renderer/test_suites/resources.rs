use std::fs::File;

use ddsfile::{Dds, DxgiFormat};
use heph_gl::{
    Error,
    GraphicsDeviceFeature::{AnisotropicFiltering, BcTextures, ComputeShaders},
    Shader,
    renderers::{
        BufferUsage, CompareOp, DISPLAY_CANVAS, FeatureRequest, GraphicsCommandArgs,
        GraphicsPipelineOptions, Renderer, RendererBuffer, RendererResource, RendererSampler,
        RendererTexture, ResourceBinding, SamplerOptions, TextureFormat, TextureOptions,
        debug::RendererDebugObject,
    },
};

use crate::{heph_expect_err, heph_expect_success, renderer::RendererTests, utils::SHADERS_DIR};

const BUFFER_SIZE: usize = 1024;
const COMPUTE_BUFFER_SIZE: usize = 256 * size_of::<f32>();
const QUAD_VERTEX_COUNT: u32 = 6;
const QUAD_VERTEX_BUFFER_SIZE: usize = size_of::<[f32; 4]>() * QUAD_VERTEX_COUNT as usize;
const QUAD_INDEX_BUFFER_SIZE: usize = size_of::<u32>() * QUAD_VERTEX_COUNT as usize;
const SINGLE_PIXEL_TEXTURE_OPTIONS: TextureOptions = TextureOptions {
    width: 1,
    height: 1,
    format: TextureFormat::Rgba8Unorm,
    mip_level_count: 1,
};

struct ForeignBuffer;
impl RendererDebugObject for ForeignBuffer {}
impl RendererResource for ForeignBuffer {
    fn is_allocated(&self) -> bool {
        false
    }
}
impl RendererBuffer for ForeignBuffer {
    fn size(&self) -> usize {
        4
    }
    fn usage(&self) -> BufferUsage {
        BufferUsage::Storage
    }
}

struct ForeignTexture;
impl RendererDebugObject for ForeignTexture {}
impl RendererResource for ForeignTexture {
    fn is_allocated(&self) -> bool {
        false
    }
}
impl RendererTexture for ForeignTexture {
    fn width(&self) -> u32 {
        1
    }
    fn height(&self) -> u32 {
        1
    }
    fn format(&self) -> TextureFormat {
        TextureFormat::Rgba8Unorm
    }
    fn mip_level_count(&self) -> u32 {
        1
    }
}

struct ForeignSampler;
impl RendererDebugObject for ForeignSampler {}
impl RendererResource for ForeignSampler {
    fn is_allocated(&self) -> bool {
        false
    }
}
impl RendererSampler for ForeignSampler {}

impl<TestRenderer: Renderer> RendererTests<TestRenderer> {
    pub(crate) fn test_buffer_io(&self) {
        let renderer = self.create_renderer_with_any_device(&[]);

        let data = [1u32, 2, 3, 4, 5];
        let buffer_size = data.len() * size_of::<u32>();
        let create_buffer = || {
            let mut buffer =
                heph_expect_success!(renderer.create_buffer(buffer_size, BufferUsage::Storage));
            heph_expect_success!(renderer.write_buffer(
                buffer.as_mut(),
                0,
                bytemuck::cast_slice(&data)
            ));
            buffer
        };

        {
            let mut result = [0u32; 5];
            let mut buffer = create_buffer();
            heph_expect_success!(renderer.read_buffer(
                buffer.as_ref(),
                0,
                bytemuck::cast_slice_mut(&mut result)
            ));
            assert_eq!(data, result);
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }

        {
            let mut result = [0u32; 2];
            let mut buffer = create_buffer();
            heph_expect_success!(renderer.read_buffer(
                buffer.as_ref(),
                2 * size_of::<u32>(),
                bytemuck::cast_slice_mut(&mut result)
            ));
            assert_eq!(result, [3, 4]);
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }

        {
            let new_data = [5u32, 4, 3, 2, 1];
            let mut result = [0u32; 5];
            let mut buffer = create_buffer();
            heph_expect_success!(renderer.write_buffer(
                buffer.as_mut(),
                0,
                bytemuck::cast_slice(&new_data)
            ));
            heph_expect_success!(renderer.read_buffer(
                buffer.as_ref(),
                0,
                bytemuck::cast_slice_mut(&mut result)
            ));
            assert_eq!(result, new_data);
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }

        {
            let new_data = [32u32, 86];
            let mut result = [0u32; 5];
            let mut buffer = create_buffer();
            heph_expect_success!(renderer.write_buffer(
                buffer.as_mut(),
                3 * size_of::<u32>(),
                bytemuck::cast_slice(&new_data)
            ));
            heph_expect_success!(renderer.read_buffer(
                buffer.as_ref(),
                0,
                bytemuck::cast_slice_mut(&mut result)
            ));
            assert_eq!(result, [1u32, 2, 3, 32, 86]);
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }

        {
            let mut result = [0u32; 10];
            let mut buffer = create_buffer();
            heph_expect_err!(
                renderer.read_buffer(buffer.as_ref(), 0, bytemuck::cast_slice_mut(&mut result)),
                Error::Fail(_)
            );
            heph_expect_err!(
                renderer.read_buffer(
                    buffer.as_ref(),
                    2 * size_of::<u32>(),
                    bytemuck::cast_slice_mut(&mut result[..5])
                ),
                Error::Fail(_)
            );
            heph_expect_err!(
                renderer.read_buffer(
                    buffer.as_ref(),
                    5 * size_of::<u32>(),
                    bytemuck::cast_slice_mut(&mut result[..5])
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.read_buffer(
                    buffer.as_ref(),
                    6 * size_of::<u32>(),
                    bytemuck::cast_slice_mut(&mut result[..5])
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.read_buffer(
                    buffer.as_ref(),
                    2 * size_of::<u32>(),
                    bytemuck::cast_slice_mut(&mut result[..0])
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }

        {
            let new_data = [0u32; 10];
            let mut buffer = create_buffer();
            heph_expect_err!(
                renderer.write_buffer(buffer.as_mut(), 0, bytemuck::cast_slice(&new_data)),
                Error::Fail(_)
            );
            heph_expect_err!(
                renderer.write_buffer(
                    buffer.as_mut(),
                    2 * size_of::<u32>(),
                    bytemuck::cast_slice(&new_data[..5])
                ),
                Error::Fail(_)
            );
            heph_expect_err!(
                renderer.write_buffer(
                    buffer.as_mut(),
                    5 * size_of::<u32>(),
                    bytemuck::cast_slice(&new_data[..1])
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.write_buffer(
                    buffer.as_mut(),
                    6 * size_of::<u32>(),
                    bytemuck::cast_slice(&new_data[..1])
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.write_buffer(
                    buffer.as_mut(),
                    2 * size_of::<u32>(),
                    bytemuck::cast_slice(&new_data[..0])
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }
    }

    pub(crate) fn test_uniform_buffer(&self) {
        let mut data = Vec::with_capacity(BUFFER_SIZE);
        for i in 0..BUFFER_SIZE {
            data.push(i + 1);
        }
        self.test_buffer(&data, BufferUsage::Uniform);
    }

    pub(crate) fn test_storage_buffer(&self) {
        let mut data = Vec::with_capacity(BUFFER_SIZE);
        for i in 0..BUFFER_SIZE {
            data.push(i + 1);
        }
        self.test_buffer(&data, BufferUsage::Storage);
    }

    pub(crate) fn test_index_buffer(&self) {
        let mut data = Vec::with_capacity(BUFFER_SIZE);
        for i in 0..BUFFER_SIZE {
            data.push(i + 1);
        }
        self.test_buffer(&data, BufferUsage::Index);
    }

    pub(crate) fn test_vertex_buffer(&self) {
        let mut data = Vec::with_capacity(BUFFER_SIZE);
        for i in 0..BUFFER_SIZE {
            data.push(i + 1);
        }
        self.test_buffer(&data, BufferUsage::Vertex);
    }

    pub(crate) fn test_impossible_buffer_size(&self) {
        let renderer = self.create_renderer_with_any_device(&[]);
        let buffer_size = 1024 * 1024 * 1024 * 1024; // 1 TB
        heph_expect_err!(renderer.create_buffer(buffer_size, BufferUsage::Storage));
    }

    pub(crate) fn test_texture(&self) {
        const RGBA_IMAGE_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_diff_1k.jpg";
        const BC_IMAGE_PATH: &str = "assets/medieval_courtyard_scene/cobblestone_floor_04_1k/textures/cobblestone_floor_04_diff_1k.dds";

        let rgba_image = heph_expect_success!(image::open(RGBA_IMAGE_PATH)).into_rgba8();
        let rgba_image_max_mip_level_count =
            TextureOptions::max_mip_level_count(rgba_image.width(), rgba_image.height());

        let bc_image =
            heph_expect_success!(Dds::read(heph_expect_success!(File::open(BC_IMAGE_PATH))));
        let bc_image_format = match heph_expect_success!(
            bc_image
                .get_dxgi_format()
                .ok_or("Missing DDS pixel format.")
        ) {
            DxgiFormat::BC1_UNorm_sRGB => TextureFormat::Bc1Srgb,
            DxgiFormat::BC2_UNorm_sRGB => TextureFormat::Bc2Srgb,
            DxgiFormat::BC3_UNorm_sRGB => TextureFormat::Bc3Srgb,
            DxgiFormat::BC4_UNorm => TextureFormat::Bc4Unorm,
            DxgiFormat::BC5_UNorm => TextureFormat::Bc5Unorm,
            DxgiFormat::BC6H_UF16 => TextureFormat::Bc6hUfloat,
            DxgiFormat::BC7_UNorm => TextureFormat::Bc7Srgb,
            format => panic!("Unsupported DDS pixel format: {format:?}"),
        };

        {
            let renderer = self.create_renderer_with_any_device(&[]);

            for mip_level_count in 1..=rgba_image_max_mip_level_count {
                let texture_options = TextureOptions {
                    width: rgba_image.width(),
                    height: rgba_image.height(),
                    format: TextureFormat::Rgba8Srgb,
                    mip_level_count,
                };

                heph_expect_success!(renderer.begin_frame());
                let mut texture = heph_expect_success!(renderer.create_texture(
                    &texture_options,
                    &rgba_image,
                    &[],
                    &[]
                ));
                heph_expect_success!(renderer.end_frame());
                heph_expect_success!(renderer.wait_idle());

                assert!(texture.is_allocated());
                assert_eq!(texture.as_ref().width(), texture_options.width);
                assert_eq!(texture.as_ref().height(), texture_options.height);
                assert_eq!(texture.as_ref().format(), texture_options.format);
                assert_eq!(
                    texture.as_ref().mip_level_count(),
                    texture_options.mip_level_count
                );

                heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
                assert!(!texture.is_allocated());
            }
        }

        {
            let renderer = self.create_renderer_with_any_device(&[]);
            heph_expect_success!(renderer.begin_frame());
            heph_expect_err!(
                renderer.create_texture(
                    &TextureOptions {
                        width: 0,
                        height: rgba_image.height(),
                        format: TextureFormat::Rgba8Srgb,
                        mip_level_count: TextureOptions::max_mip_level_count(
                            rgba_image.width(),
                            rgba_image.height()
                        ),
                    },
                    &rgba_image,
                    &[],
                    &[]
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.create_texture(
                    &TextureOptions {
                        width: rgba_image.width(),
                        height: 0,
                        format: TextureFormat::Rgba8Srgb,
                        mip_level_count: TextureOptions::max_mip_level_count(
                            rgba_image.width(),
                            rgba_image.height()
                        ),
                    },
                    &rgba_image,
                    &[],
                    &[]
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.create_texture(
                    &TextureOptions {
                        width: rgba_image.width(),
                        height: rgba_image.height(),
                        format: TextureFormat::Rgba8Srgb,
                        mip_level_count: 0,
                    },
                    &rgba_image,
                    &[],
                    &[]
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_err!(
                renderer.create_texture(
                    &TextureOptions {
                        width: rgba_image.width(),
                        height: rgba_image.height(),
                        format: TextureFormat::Rgba8Srgb,
                        mip_level_count: TextureOptions::max_mip_level_count(
                            rgba_image.width(),
                            rgba_image.height()
                        ) + 1,
                    },
                    &rgba_image,
                    &[],
                    &[]
                ),
                Error::InvalidArgument(_)
            );
            heph_expect_success!(renderer.end_frame());
        }

        {
            let renderer = self.create_renderer_with_any_device(&[]);
            heph_expect_err!(
                renderer.create_texture(
                    &TextureOptions {
                        width: rgba_image.width(),
                        height: rgba_image.height(),
                        format: TextureFormat::Rgba8Srgb,
                        mip_level_count: 1,
                    },
                    &rgba_image,
                    &[],
                    &[]
                ),
                Error::InvalidOperation(_)
            );
        }

        {
            let renderer =
                self.create_renderer_with_any_device(&[FeatureRequest::new(BcTextures, false)]);
            if renderer
                .get_device()
                .is_some_and(|d| d.supported_features().contains(&BcTextures))
            {
                let texture_options = TextureOptions {
                    width: bc_image.get_width(),
                    height: bc_image.get_height(),
                    format: bc_image_format,
                    mip_level_count: bc_image.get_num_mipmap_levels(),
                };

                heph_expect_success!(renderer.begin_frame());
                let mut texture = heph_expect_success!(renderer.create_texture(
                    &texture_options,
                    &bc_image.data,
                    &[],
                    &[]
                ));
                heph_expect_success!(renderer.end_frame());
                heph_expect_success!(renderer.wait_idle());

                assert!(texture.is_allocated());
                assert_eq!(texture.as_ref().width(), texture_options.width);
                assert_eq!(texture.as_ref().height(), texture_options.height);
                assert_eq!(texture.as_ref().format(), texture_options.format);
                assert_eq!(
                    texture.as_ref().mip_level_count(),
                    texture_options.mip_level_count
                );

                heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
                assert!(!texture.is_allocated());
            }
        }

        {
            let renderer = self.create_renderer_with_any_device(&[]);
            heph_expect_success!(renderer.begin_frame());
            heph_expect_err!(
                renderer.create_texture(
                    &TextureOptions {
                        width: bc_image.get_width(),
                        height: bc_image.get_height(),
                        format: bc_image_format,
                        mip_level_count: bc_image.get_num_mipmap_levels(),
                    },
                    &bc_image.data,
                    &[],
                    &[]
                ),
                Error::InvalidOperation(_)
            );
            heph_expect_success!(renderer.end_frame());
        }

        {
            let renderer =
                self.create_renderer_with_any_device(&[FeatureRequest::new(BcTextures, false)]);
            if renderer
                .get_device()
                .is_some_and(|d| d.supported_features().contains(&BcTextures))
            {
                heph_expect_success!(renderer.begin_frame());
                heph_expect_err!(
                    renderer.create_texture(
                        &TextureOptions {
                            width: bc_image.get_width(),
                            height: bc_image.get_height(),
                            format: bc_image_format,
                            mip_level_count: bc_image.get_num_mipmap_levels() - 1,
                        },
                        &bc_image.data,
                        &[],
                        &[]
                    ),
                    Error::InvalidOperation(_)
                );
                heph_expect_err!(
                    renderer.create_texture(
                        &TextureOptions {
                            width: bc_image.get_width(),
                            height: bc_image.get_height(),
                            format: bc_image_format,
                            mip_level_count: bc_image.get_num_mipmap_levels() + 1,
                        },
                        &bc_image.data,
                        &[],
                        &[]
                    ),
                    Error::InvalidArgument(_)
                );
                heph_expect_success!(renderer.end_frame());
            }
        }
    }

    pub(crate) fn test_sampler(&self) {
        {
            let renderer = self.create_renderer_with_any_device(&[]);
            let mut sampler =
                heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));
            assert!(sampler.as_ref().is_allocated());
            heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
            assert!(!sampler.as_ref().is_allocated());
        }

        {
            let renderer = self.create_renderer_with_any_device(&[FeatureRequest::new(
                AnisotropicFiltering,
                false,
            )]);
            if renderer
                .get_device()
                .is_some_and(|d| d.supported_features().contains(&AnisotropicFiltering))
            {
                let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
                    max_anisotropy: Some(1.0),
                    ..Default::default()
                }));
                assert!(sampler.as_ref().is_allocated());
                heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
            }
        }

        {
            let renderer = self.create_renderer_with_any_device(&[FeatureRequest::new(
                AnisotropicFiltering,
                false,
            )]);
            heph_expect_err!(
                renderer.create_sampler(&SamplerOptions {
                    max_anisotropy: Some(0.5),
                    ..Default::default()
                }),
                Error::InvalidArgument(_)
            );
        }

        {
            let renderer = self.create_renderer_with_any_device(&[]);
            heph_expect_err!(
                renderer.create_sampler(&SamplerOptions {
                    max_anisotropy: Some(1.0),
                    ..Default::default()
                }),
                Error::InvalidOperation(_)
            );
        }

        {
            let renderer = self.create_renderer_with_any_device(&[]);
            let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions {
                compare_op: Some(CompareOp::Less),
                ..Default::default()
            }));
            assert!(sampler.as_ref().is_allocated());
            heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        }
    }

    pub(crate) fn test_reject_foreign_resources(&self) {
        let renderer = self.create_renderer_with_any_device(&[]);
        let mut buffer: Box<dyn RendererBuffer> = Box::new(ForeignBuffer);
        let mut texture: Box<dyn RendererTexture> = Box::new(ForeignTexture);
        let mut sampler: Box<dyn RendererSampler> = Box::new(ForeignSampler);

        heph_expect_err!(
            renderer.write_buffer(buffer.as_mut(), 0, &[0; 4]),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.read_buffer(buffer.as_ref(), 0, &mut [0; 4]),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.destroy_buffer(buffer.as_mut()),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.destroy_texture(texture.as_mut()),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.destroy_sampler(sampler.as_mut()),
            Error::InvalidArgument(_)
        );
    }

    pub(crate) fn test_reject_resource_use_after_free(&self) {
        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);

        let mut buffer =
            heph_expect_success!(renderer.create_buffer(COMPUTE_BUFFER_SIZE, BufferUsage::Storage));
        let mut vertex_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_VERTEX_BUFFER_SIZE, BufferUsage::Vertex)
        );
        let mut index_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_INDEX_BUFFER_SIZE, BufferUsage::Index)
        );
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));
        heph_expect_success!(renderer.begin_frame());
        let mut texture = heph_expect_success!(renderer.create_texture(
            &SINGLE_PIXEL_TEXTURE_OPTIONS,
            &[255; 4],
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));

        Self::expect_resources_rejected(
            &renderer,
            buffer.as_mut(),
            vertex_buffer.as_mut(),
            index_buffer.as_mut(),
            texture.as_mut(),
            sampler.as_mut(),
        );
    }

    pub(crate) fn test_reject_resource_use_in_other_renderer(&self) {
        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);

        let mut buffer =
            heph_expect_success!(renderer.create_buffer(COMPUTE_BUFFER_SIZE, BufferUsage::Storage));
        let mut vertex_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_VERTEX_BUFFER_SIZE, BufferUsage::Vertex)
        );
        let mut index_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_INDEX_BUFFER_SIZE, BufferUsage::Index)
        );
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));
        heph_expect_success!(renderer.begin_frame());
        let mut texture = heph_expect_success!(renderer.create_texture(
            &SINGLE_PIXEL_TEXTURE_OPTIONS,
            &[255; 4],
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));
        drop(renderer);

        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        Self::expect_resources_rejected(
            &renderer,
            buffer.as_mut(),
            vertex_buffer.as_mut(),
            index_buffer.as_mut(),
            texture.as_mut(),
            sampler.as_mut(),
        );
    }

    pub(crate) fn test_reject_resource_use_from_previous_device(&self) {
        let mut renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);

        let mut buffer =
            heph_expect_success!(renderer.create_buffer(COMPUTE_BUFFER_SIZE, BufferUsage::Storage));
        let mut vertex_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_VERTEX_BUFFER_SIZE, BufferUsage::Vertex)
        );
        let mut index_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_INDEX_BUFFER_SIZE, BufferUsage::Index)
        );
        let mut sampler = heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));
        heph_expect_success!(renderer.begin_frame());
        let mut texture = heph_expect_success!(renderer.create_texture(
            &SINGLE_PIXEL_TEXTURE_OPTIONS,
            &[255; 4],
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(index_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        heph_expect_success!(renderer.destroy_sampler(sampler.as_mut()));

        heph_expect_success!(
            renderer.set_device(None, &[FeatureRequest::new(ComputeShaders, true)])
        );
        Self::expect_resources_rejected(
            &renderer,
            buffer.as_mut(),
            vertex_buffer.as_mut(),
            index_buffer.as_mut(),
            texture.as_mut(),
            sampler.as_mut(),
        );
    }

    fn expect_resources_rejected(
        renderer: &TestRenderer,
        buffer: &mut dyn RendererBuffer,
        vertex_buffer: &mut dyn RendererBuffer,
        index_buffer: &mut dyn RendererBuffer,
        texture: &mut dyn RendererTexture,
        sampler: &mut dyn RendererSampler,
    ) {
        let compute_shader =
            heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/addition.spv")));
        let vert_shader =
            heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/canvas_vert.spv")));
        let frag_shader =
            heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/canvas_frag.spv")));
        let mut compute_pipeline =
            heph_expect_success!(renderer.create_compute_pipeline(&compute_shader));
        let mut graphics_pipeline = heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions::default()
        ));

        let mut valid_buffer =
            heph_expect_success!(renderer.create_buffer(COMPUTE_BUFFER_SIZE, BufferUsage::Storage));
        let mut valid_vertex_buffer = heph_expect_success!(
            renderer.create_buffer(QUAD_VERTEX_BUFFER_SIZE, BufferUsage::Vertex)
        );
        let mut valid_sampler =
            heph_expect_success!(renderer.create_sampler(&SamplerOptions::default()));
        heph_expect_success!(renderer.begin_frame());
        let mut valid_texture = heph_expect_success!(renderer.create_texture(
            &SINGLE_PIXEL_TEXTURE_OPTIONS,
            &[255; 4],
            &[],
            &[]
        ));
        heph_expect_success!(renderer.end_frame());
        heph_expect_success!(renderer.wait_idle());

        heph_expect_success!(renderer.begin_frame());
        heph_expect_err!(
            renderer.record_compute_command(
                compute_pipeline.as_mut(),
                &[&[
                    ResourceBinding::buffer(0, buffer, 0, COMPUTE_BUFFER_SIZE),
                    ResourceBinding::buffer(1, valid_buffer.as_ref(), 0, COMPUTE_BUFFER_SIZE),
                    ResourceBinding::buffer(2, valid_buffer.as_ref(), 0, COMPUTE_BUFFER_SIZE),
                ]],
                (1, 1, 1),
                &[],
                &[]
            ),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[&[
                    ResourceBinding::texture(0, valid_texture.as_ref()),
                    ResourceBinding::sampler(1, valid_sampler.as_ref()),
                ]],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &[ResourceBinding::buffer(
                        0,
                        vertex_buffer,
                        0,
                        QUAD_VERTEX_BUFFER_SIZE
                    )],
                    draw_count: QUAD_VERTEX_COUNT,
                    instance_count: 1
                },
                &[],
                &[]
            ),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[&[
                    ResourceBinding::texture(0, valid_texture.as_ref()),
                    ResourceBinding::sampler(1, valid_sampler.as_ref()),
                ]],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: Some(&*index_buffer),
                    vertex_bindings: &[ResourceBinding::buffer(
                        0,
                        valid_vertex_buffer.as_ref(),
                        0,
                        QUAD_VERTEX_BUFFER_SIZE
                    )],
                    draw_count: QUAD_VERTEX_COUNT,
                    instance_count: 1
                },
                &[],
                &[]
            ),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[&[
                    ResourceBinding::texture(0, texture),
                    ResourceBinding::sampler(1, valid_sampler.as_ref()),
                ]],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &[ResourceBinding::buffer(
                        0,
                        valid_vertex_buffer.as_ref(),
                        0,
                        QUAD_VERTEX_BUFFER_SIZE
                    )],
                    draw_count: QUAD_VERTEX_COUNT,
                    instance_count: 1
                },
                &[],
                &[]
            ),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[&[
                    ResourceBinding::texture(0, valid_texture.as_ref()),
                    ResourceBinding::sampler(1, sampler),
                ]],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: None,
                    vertex_bindings: &[ResourceBinding::buffer(
                        0,
                        valid_vertex_buffer.as_ref(),
                        0,
                        QUAD_VERTEX_BUFFER_SIZE
                    )],
                    draw_count: QUAD_VERTEX_COUNT,
                    instance_count: 1
                },
                &[],
                &[]
            ),
            Error::InvalidArgument(_)
        );
        heph_expect_success!(renderer.end_frame());

        heph_expect_err!(
            renderer.write_buffer(buffer, 0, &[0; 4]),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.read_buffer(buffer, 0, &mut [0; 4]),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(renderer.destroy_buffer(buffer), Error::InvalidArgument(_));
        heph_expect_err!(
            renderer.destroy_buffer(vertex_buffer),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(
            renderer.destroy_buffer(index_buffer),
            Error::InvalidArgument(_)
        );
        heph_expect_err!(renderer.destroy_texture(texture), Error::InvalidArgument(_));
        heph_expect_err!(renderer.destroy_sampler(sampler), Error::InvalidArgument(_));

        heph_expect_success!(renderer.wait_idle());
        heph_expect_success!(renderer.destroy_buffer(valid_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_buffer(valid_vertex_buffer.as_mut()));
        heph_expect_success!(renderer.destroy_texture(valid_texture.as_mut()));
        heph_expect_success!(renderer.destroy_sampler(valid_sampler.as_mut()));
        heph_expect_success!(renderer.destroy_compute_pipeline(compute_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(graphics_pipeline.as_mut()));
    }

    fn test_buffer<T>(&self, data: &Vec<T>, usage: BufferUsage)
    where
        T: bytemuck::Pod + PartialEq + Default + std::fmt::Debug,
    {
        let renderer = self.create_renderer_with_any_device(&[]);

        let buffer_size = data.len() * size_of::<T>();
        let mut buffer = heph_expect_success!(renderer.create_buffer(buffer_size, usage));
        assert!(buffer.is_allocated());
        assert_eq!(buffer.size(), buffer_size);
        assert_eq!(buffer.usage(), usage);

        heph_expect_success!(renderer.write_buffer(buffer.as_mut(), 0, bytemuck::cast_slice(data)));

        let mut output = vec![T::default(); data.len()];
        heph_expect_success!(renderer.read_buffer(
            buffer.as_ref(),
            0,
            bytemuck::cast_slice_mut(&mut output)
        ));

        assert_eq!(*data, output);

        heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        assert_eq!(buffer.size(), 0);
        assert!(!buffer.is_allocated());
    }
}
