use std::time::{Duration, Instant};

use heph_gl::{
    GraphicsDeviceFeature, Shader,
    renderers::{
        BufferUsage, ColorBlending, CullingMode, DISPLAY_CANVAS, FeatureRequest, FrontFace,
        GraphicsCommandArgs, GraphicsPipelineOptions, ResourceBinding,
    },
};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

mod utils;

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
    0, 1, 2, 2, 3, 0, 4, 6, 5, 6, 4, 7, 0, 3, 7, 7, 4, 0, 1, 5, 6, 6, 2, 1, 0, 4, 5, 5, 1, 0, 3, 2,
    6, 6, 7, 3,
];

fn cube_vertices(offset: [f32; 3], color: [f32; 4]) -> [Vertex; 8] {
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
}

fn example(
    renderer: &mut utils::renderer::ExampleRenderer,
    _: RawWindowHandle,
    _: RawDisplayHandle,
) {
    let device = utils::renderer::get_best_device(renderer);
    renderer
        .set_device(
            Some(&device),
            &[FeatureRequest::new(
                GraphicsDeviceFeature::SampleRateShading,
                false,
            )],
        )
        .unwrap();
    utils::renderer::set_best_msaa(renderer);

    let vert_shader =
        Shader::from_file(format!("{}/shapes/{}", utils::SHADERS_DIR, "cube_vert.spv")).unwrap();
    let frag_shader =
        Shader::from_file(format!("{}/shapes/{}", utils::SHADERS_DIR, "cube_frag.spv")).unwrap();
    let mut pipeline = renderer
        .create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions {
                blending: ColorBlending::Alpha,
                culling: CullingMode::Back,
                front_face: FrontFace::Clockwise,
                min_sample_shading: device
                    .supported_features()
                    .contains(&GraphicsDeviceFeature::SampleRateShading)
                    .then_some(1.0),
                ..Default::default()
            },
        )
        .unwrap();
    drop(vert_shader);
    drop(frag_shader);

    let vertex_buffer_size = std::mem::size_of::<[Vertex; 8]>();
    let index_buffer_size = std::mem::size_of_val(&INDICES);

    let mut cube_a_vertex_buffer = renderer
        .create_buffer(vertex_buffer_size, BufferUsage::Vertex)
        .unwrap();
    let mut cube_b_vertex_buffer = renderer
        .create_buffer(vertex_buffer_size, BufferUsage::Vertex)
        .unwrap();
    let mut index_buffer = renderer
        .create_buffer(index_buffer_size, BufferUsage::Index)
        .unwrap();

    renderer
        .write_buffer(index_buffer.as_mut(), 0, bytemuck::cast_slice(&INDICES))
        .unwrap();

    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        renderer.begin_frame().unwrap();
        renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]).unwrap();

        let time = start.elapsed().as_secs_f32();
        let movement = (time * 2.0).sin() * 0.2;

        let cube_a = cube_vertices([-0.1 + movement, -0.125, 0.5], [1.0, 0.0, 0.0, 1.0]);
        let cube_b = cube_vertices([0.1 - movement, 0.125, 0.2], [0.0, 0.0, 1.0, 0.6]);
        renderer
            .write_buffer(
                cube_a_vertex_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&cube_a),
            )
            .unwrap();
        renderer
            .write_buffer(
                cube_b_vertex_buffer.as_mut(),
                0,
                bytemuck::cast_slice(&cube_b),
            )
            .unwrap();

        let cube_a_vertex_bindings = [ResourceBinding::buffer(
            0,
            cube_a_vertex_buffer.as_ref(),
            0,
            cube_a_vertex_buffer.size(),
        )];
        let cube_b_vertex_bindings = [ResourceBinding::buffer(
            0,
            cube_b_vertex_buffer.as_ref(),
            0,
            cube_b_vertex_buffer.size(),
        )];
        renderer
            .record_graphics_command(
                DISPLAY_CANVAS,
                pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: Some(index_buffer.as_ref()),
                    vertex_bindings: &cube_a_vertex_bindings,
                    draw_count: INDICES.len() as u32,
                    instance_count: 1,
                },
                &[],
                &[],
            )
            .unwrap();
        renderer
            .record_graphics_command(
                DISPLAY_CANVAS,
                pipeline.as_mut(),
                &[],
                &GraphicsCommandArgs::VertexArgs {
                    index_buffer: Some(index_buffer.as_ref()),
                    vertex_bindings: &cube_b_vertex_bindings,
                    draw_count: INDICES.len() as u32,
                    instance_count: 1,
                },
                &[],
                &[],
            )
            .unwrap();

        renderer.end_frame().unwrap();
    }

    // Cleanup.
    renderer.wait_idle().unwrap();
    renderer
        .destroy_buffer(cube_a_vertex_buffer.as_mut())
        .unwrap();
    renderer
        .destroy_buffer(cube_b_vertex_buffer.as_mut())
        .unwrap();
    renderer.destroy_buffer(index_buffer.as_mut()).unwrap();
    renderer
        .destroy_graphics_pipeline(pipeline.as_mut())
        .unwrap();

    std::process::exit(0);
}

fn main() {
    const EXAMPLE_NAME: &str = "Render Moving Cubes";
    const INIT_RENDERER: bool = true;
    utils::run_example(EXAMPLE_NAME, INIT_RENDERER, example);
}
