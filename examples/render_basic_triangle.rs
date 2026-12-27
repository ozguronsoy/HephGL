use heph_gl::{
    Shader,
    renderers::{DISPLAY_CANVAS, GraphicsCommandArgs, GraphicsPipelineOptions},
};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

mod utils;

fn example(
    renderer: &mut utils::renderer::ExampleRenderer,
    _: RawWindowHandle,
    _: RawDisplayHandle,
) {
    let device = utils::renderer::get_best_device(renderer);
    renderer.set_device(Some(&device), &[]).unwrap();
    utils::renderer::set_best_msaa(renderer);

    // These shaders do not use resources.
    let vert_shader = Shader::from_file(format!(
        "{}/shapes/{}",
        utils::SHADERS_DIR,
        "basic_triangle_vert.spv"
    ))
    .unwrap();
    let frag_shader = Shader::from_file(format!(
        "{}/shapes/{}",
        utils::SHADERS_DIR,
        "basic_triangle_frag.spv"
    ))
    .unwrap();
    let mut pipeline = renderer
        .create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions::default(),
        )
        .unwrap();
    drop(vert_shader);
    drop(frag_shader);

    renderer.begin_frame().unwrap();
    renderer.clear(DISPLAY_CANVAS, [0.0, 0.0, 0.0]).unwrap();

    const VERTEX_COUNT: u32 = 3;
    const INSTANCE_COUNT: u32 = 1;
    renderer
        .record_graphics_command(
            DISPLAY_CANVAS,
            pipeline.as_mut(),
            &[],
            &GraphicsCommandArgs::VertexArgs {
                index_buffer: None,
                vertex_bindings: &[],
                draw_count: VERTEX_COUNT,
                instance_count: INSTANCE_COUNT,
            },
            &[],
            &[],
        )
        .unwrap();

    renderer.end_frame().unwrap();

    // Cleanup.
    renderer.wait_idle().unwrap();
    renderer
        .destroy_graphics_pipeline(pipeline.as_mut())
        .unwrap();

    std::thread::sleep(std::time::Duration::from_secs(5));
    std::process::exit(0);
}

fn main() {
    const EXAMPLE_NAME: &str = "Render Basic Triangle";
    const INIT_RENDERER: bool = true;
    utils::run_example(EXAMPLE_NAME, INIT_RENDERER, example);
}
