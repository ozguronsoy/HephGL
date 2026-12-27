use heph_gl::{
    GraphicsDeviceFeature::{AnisotropicFiltering, AsyncTransfer, TessellationShaders},
    Lighting, MaterialProperties, Shader,
    math::Vec3,
    renderers::{
        BufferUsage, CullingMode, DISPLAY_CANVAS, FeatureRequest, GraphicsCommandArgs,
        GraphicsPipelineOptions, PrimitiveTopology, ResourceBinding, SamplerAddressMode,
        SamplerOptions, TextureFormat, TextureOptions,
    },
};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

mod utils;

const IMAGE_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_diff_1k.jpg";
const DISPLACEMENT_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_disp_1k.png";
const ARM_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_arm_1k.exr";
const NORMAL_PATH: &str = "assets/broken_brick_wall/broken_brick_wall_nor_gl_1k.exr";

fn example(
    renderer: &mut utils::renderer::ExampleRenderer,
    _: RawWindowHandle,
    _: RawDisplayHandle,
) {
    let device = utils::renderer::get_best_device(renderer);
    renderer
        .set_device(
            Some(&device),
            &[
                FeatureRequest::new(TessellationShaders, true),
                FeatureRequest::new(AnisotropicFiltering, false),
                FeatureRequest::new(AsyncTransfer, false),
            ],
        )
        .unwrap();
    utils::renderer::set_best_msaa(renderer);

    let vert_shader = Shader::from_file(format!(
        "{}/{}",
        utils::SHADERS_DIR,
        "broken_brick_wall_vert.spv"
    ))
    .unwrap();
    let tesc_shader = Shader::from_file(format!(
        "{}/{}",
        utils::SHADERS_DIR,
        "broken_brick_wall_tesc.spv"
    ))
    .unwrap();
    let tese_shader = Shader::from_file(format!(
        "{}/{}",
        utils::SHADERS_DIR,
        "broken_brick_wall_tese.spv"
    ))
    .unwrap();
    let frag_shader = Shader::from_file(format!(
        "{}/{}",
        utils::SHADERS_DIR,
        "broken_brick_wall_frag.spv"
    ))
    .unwrap();
    let mut pipeline = renderer
        .create_graphics_pipeline(
            &[&vert_shader, &tesc_shader, &tese_shader, &frag_shader],
            &GraphicsPipelineOptions {
                culling: CullingMode::Back,
                // Each triangle of the sphere is a patch.
                topology: PrimitiveTopology::PatchList { control_points: 3 },
                ..Default::default()
            },
        )
        .unwrap();
    drop(vert_shader);
    drop(tesc_shader);
    drop(tese_shader);
    drop(frag_shader);

    let image = image::open(IMAGE_PATH).unwrap().to_rgba8();
    let displacement = image::open(DISPLACEMENT_PATH).unwrap().to_luma16();
    let arm = utils::load_exr(ARM_PATH, ["R", "G", "B"]);
    let normal = utils::load_exr(NORMAL_PATH, ["R", "G", "B"]);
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
    let mut uniform_buffer = renderer
        .create_buffer(std::mem::size_of_val(&uniforms), BufferUsage::Uniform)
        .unwrap();
    renderer
        .write_buffer(uniform_buffer.as_mut(), 0, bytemuck::cast_slice(&uniforms))
        .unwrap();

    let sphere = utils::renderer::sphere_vertices(1.0, 0.0);
    let vertex_count: usize = utils::renderer::sphere_vertex_count();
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
    let mut vertex_buffer = renderer
        .create_buffer(
            vertices.len() * std::mem::size_of::<utils::renderer::SphereVertex>(),
            BufferUsage::Vertex,
        )
        .unwrap();
    renderer
        .write_buffer(vertex_buffer.as_mut(), 0, bytemuck::cast_slice(&vertices))
        .unwrap();
    drop(vertices);

    let mut sampler = renderer
        .create_sampler(&SamplerOptions {
            address_mode_u: SamplerAddressMode::Repeat,
            max_anisotropy: match device.supported_features().contains(&AnisotropicFiltering) {
                true => Some(device.max_sampler_anisotropy()),
                false => None,
            },
            ..Default::default()
        })
        .unwrap();

    // Creating a texture creates a GPU command to transfer the raw pixel data from CPU to GPU, thus
    // we must begin a frame first. Once a texture is loaded, we can use it until we destroy it.
    renderer.begin_frame().unwrap();
    renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]).unwrap();
    let mut texture = renderer
        .create_texture(
            &TextureOptions {
                width: image.width(),
                height: image.height(),
                format: TextureFormat::Rgba8Srgb,
                mip_level_count: TextureOptions::max_mip_level_count(image.width(), image.height()),
            },
            image.as_raw(),
            &[],
            &[],
        )
        .unwrap();
    let mut arm_texture = renderer
        .create_texture(
            &TextureOptions {
                width: arm.width(),
                height: arm.height(),
                format: TextureFormat::Rgba8Unorm,
                mip_level_count: TextureOptions::max_mip_level_count(arm.width(), arm.height()),
            },
            arm.as_raw(),
            &[],
            &[],
        )
        .unwrap();
    let mut normal_texture = renderer
        .create_texture(
            &TextureOptions {
                width: image.width(),
                height: image.height(),
                format: TextureFormat::Rgba8Unorm,
                mip_level_count: TextureOptions::max_mip_level_count(image.width(), image.height()),
            },
            normal.as_raw(),
            &[],
            &[],
        )
        .unwrap();
    // The height map is only sampled at its full resolution, so it does not need mipmaps.
    let mut displacement_texture = renderer
        .create_texture(
            &TextureOptions {
                width: displacement.width(),
                height: displacement.height(),
                format: TextureFormat::R16Unorm,
                mip_level_count: 1,
            },
            bytemuck::cast_slice(displacement.as_raw()),
            &[],
            &[],
        )
        .unwrap();
    renderer.end_frame().unwrap();
    // Make sure the textures are uploaded before rendering with them.
    renderer.wait_idle().unwrap();

    // Render the displaced spheres with the color, ARM, and normal maps applied.
    renderer.begin_frame().unwrap();
    renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]).unwrap();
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
        ResourceBinding::texture(5, displacement_texture.as_ref()),
    ];
    renderer
        .record_graphics_command(
            DISPLAY_CANVAS,
            pipeline.as_mut(),
            &[&resource_bindings],
            &GraphicsCommandArgs::VertexArgs {
                index_buffer: None,
                vertex_bindings: &vertex_bindings,
                draw_count: vertex_count as u32,
                instance_count: 1,
            },
            &[],
            &[],
        )
        .unwrap();
    renderer.end_frame().unwrap();

    // Cleanup.
    renderer.wait_idle().unwrap();
    renderer.destroy_sampler(sampler.as_mut()).unwrap();
    renderer.destroy_texture(texture.as_mut()).unwrap();
    renderer.destroy_texture(arm_texture.as_mut()).unwrap();
    renderer.destroy_texture(normal_texture.as_mut()).unwrap();
    renderer
        .destroy_texture(displacement_texture.as_mut())
        .unwrap();
    renderer.destroy_buffer(uniform_buffer.as_mut()).unwrap();
    renderer.destroy_buffer(vertex_buffer.as_mut()).unwrap();
    renderer
        .destroy_graphics_pipeline(pipeline.as_mut())
        .unwrap();

    std::thread::sleep(std::time::Duration::from_secs(5));
    std::process::exit(0);
}

fn main() {
    const EXAMPLE_NAME: &str = "Render Textures";
    const INIT_RENDERER: bool = true;
    utils::run_example(EXAMPLE_NAME, INIT_RENDERER, example);
}
