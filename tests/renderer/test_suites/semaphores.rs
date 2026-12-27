use std::sync::{Arc, Barrier, mpsc::Sender};

use heph_gl::{
    Error,
    GraphicsDeviceFeature::{AsyncTransfer, ComputeShaders},
    Result, Shader,
    renderers::{
        BufferUsage, DISPLAY_CANVAS, FeatureRequest, GraphicsCommandArgs, GraphicsPipelineOptions,
        Renderer, RendererBuffer, RendererComputePipeline, RendererGraphicsPipeline,
        RendererSemaphore, RendererTaskParam, ResourceBinding, Settings, TextureFormat,
        TextureOptions,
        debug::{Debugger, Severity},
    },
};

use crate::{heph_expect_err, heph_expect_success, renderer::RendererTests, utils::SHADERS_DIR};

const DATA_COUNT: usize = 256;
const BYTE_SIZE: usize = DATA_COUNT * size_of::<f32>();
const TEXTURE_OPTIONS: TextureOptions = TextureOptions {
    width: 4,
    height: 4,
    format: TextureFormat::Rgba8Unorm,
    mip_level_count: 3,
};
const TEXTURE_DATA: [u8; 64] = [255; 64];
const TRIANGLE_ARGS: GraphicsCommandArgs<'static> = GraphicsCommandArgs::VertexArgs {
    index_buffer: None,
    vertex_bindings: &[],
    draw_count: 3,
    instance_count: 1,
};

fn create_pipelines(
    renderer: &dyn Renderer,
) -> (
    Box<dyn RendererComputePipeline>,
    Box<dyn RendererGraphicsPipeline>,
) {
    let compute_shader =
        heph_expect_success!(Shader::from_file(format!("{SHADERS_DIR}/addition.spv")));
    let vert_shader = heph_expect_success!(Shader::from_file(format!(
        "{SHADERS_DIR}/shapes/basic_triangle_vert.spv"
    )));
    let frag_shader = heph_expect_success!(Shader::from_file(format!(
        "{SHADERS_DIR}/shapes/basic_triangle_frag.spv"
    )));
    (
        heph_expect_success!(renderer.create_compute_pipeline(&compute_shader)),
        heph_expect_success!(renderer.create_graphics_pipeline(
            &[&vert_shader, &frag_shader],
            &GraphicsPipelineOptions::default()
        )),
    )
}

fn create_buffers(
    renderer: &dyn Renderer,
    count: usize,
    multiplier: usize,
) -> Vec<Box<dyn RendererBuffer>> {
    let mut buffers = (0..count)
        .map(|_| heph_expect_success!(renderer.create_buffer(BYTE_SIZE, BufferUsage::Storage)))
        .collect::<Vec<_>>();
    let data = (0..DATA_COUNT)
        .map(|i| (i * multiplier) as f32)
        .collect::<Vec<_>>();
    heph_expect_success!(renderer.write_buffer(
        buffers[0].as_mut(),
        0,
        bytemuck::cast_slice(&data)
    ));
    buffers
}

fn check_and_destroy_buffers(
    renderer: &dyn Renderer,
    buffers: &mut [Box<dyn RendererBuffer>],
    multiplier: usize,
) {
    let mut data = vec![0.0f32; DATA_COUNT];
    heph_expect_success!(renderer.read_buffer(
        buffers[buffers.len() - 1].as_ref(),
        0,
        bytemuck::cast_slice_mut(&mut data)
    ));
    for (i, value) in data.iter().enumerate() {
        assert_eq!(*value, (i * multiplier) as f32);
    }
    for buffer in buffers {
        heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
    }
}

fn record_doubling(
    renderer: &dyn Renderer,
    pipeline: &mut dyn RendererComputePipeline,
    src: &dyn RendererBuffer,
    dest: &dyn RendererBuffer,
    wait_semaphores: &[&dyn RendererSemaphore],
    signal_semaphores: &[&dyn RendererSemaphore],
) -> Result<()> {
    renderer.record_compute_command(
        pipeline,
        &[&[
            ResourceBinding::buffer(0, src, 0, BYTE_SIZE),
            ResourceBinding::buffer(1, src, 0, BYTE_SIZE),
            ResourceBinding::buffer(2, dest, 0, BYTE_SIZE),
        ]],
        (1, 1, 1),
        wait_semaphores,
        signal_semaphores,
    )
}

impl<TestRenderer: Renderer> RendererTests<TestRenderer> {
    pub(crate) fn test_reject_semaphore_use_after_free(&self) {
        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        let mut semaphore = heph_expect_success!(renderer.create_semaphore());
        assert!(semaphore.is_allocated());
        heph_expect_success!(renderer.destroy_semaphore(semaphore.as_mut()));
        assert!(!semaphore.is_allocated());

        Self::expect_semaphore_rejected(&renderer, semaphore.as_mut());
    }

    pub(crate) fn test_reject_semaphore_use_in_other_renderer(&self) {
        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        let mut semaphore = heph_expect_success!(renderer.create_semaphore());
        let mut stale_semaphore = semaphore.clone();
        heph_expect_success!(renderer.destroy_semaphore(semaphore.as_mut()));
        drop(renderer);

        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        Self::expect_semaphore_rejected(&renderer, stale_semaphore.as_mut());
    }

    pub(crate) fn test_reject_semaphore_use_from_previous_device(&self) {
        let mut renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        let mut semaphore = heph_expect_success!(renderer.create_semaphore());
        let mut stale_semaphore = semaphore.clone();
        heph_expect_success!(renderer.destroy_semaphore(semaphore.as_mut()));

        heph_expect_success!(
            renderer.set_device(None, &[FeatureRequest::new(ComputeShaders, true)])
        );
        Self::expect_semaphore_rejected(&renderer, stale_semaphore.as_mut());
    }

    pub(crate) fn test_semaphores_across_queues(&self) {
        self.test_semaphore_chain(&[FeatureRequest::new(ComputeShaders, true)]);
        self.test_semaphore_chain(&[
            FeatureRequest::new(ComputeShaders, true),
            FeatureRequest::new(AsyncTransfer, false),
        ]);
    }

    pub(crate) fn test_semaphores_across_workers(&self) {
        const N_FRAMES: usize = 5;

        struct DoublingParam {
            pipeline: Box<dyn RendererComputePipeline>,
            buffers: Vec<Box<dyn RendererBuffer>>,
            src_index: usize,
            wait_semaphores: Vec<Box<dyn RendererSemaphore>>,
            signal_semaphores: Vec<Box<dyn RendererSemaphore>>,
            frame_barrier: Arc<Barrier>,
            buffer_sender: Sender<Vec<Box<dyn RendererBuffer>>>,
        }
        impl RendererTaskParam for DoublingParam {}

        fn doubling_task(
            renderer: &dyn Renderer,
            param: Option<&mut dyn RendererTaskParam>,
        ) -> Result<Option<Box<dyn RendererTaskParam>>> {
            let param = heph_expect_success!(
                heph_expect_success!(param.ok_or("Missing the doubling param."))
                    .downcast_mut::<DoublingParam>()
            );
            heph_expect_success!(renderer.begin_frame());
            let _ = param.frame_barrier.wait();
            heph_expect_success!(record_doubling(
                renderer,
                param.pipeline.as_mut(),
                param.buffers[param.src_index].as_ref(),
                param.buffers[param.src_index + 1].as_ref(),
                &param
                    .wait_semaphores
                    .iter()
                    .map(|semaphore| semaphore.as_ref())
                    .collect::<Vec<_>>(),
                &param
                    .signal_semaphores
                    .iter()
                    .map(|semaphore| semaphore.as_ref())
                    .collect::<Vec<_>>(),
            ));
            heph_expect_success!(param.buffer_sender.send(std::mem::take(&mut param.buffers)));
            heph_expect_success!(renderer.end_frame());
            Ok(None)
        }

        let renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        let (mut compute_pipeline, mut graphics_pipeline) = create_pipelines(&*renderer);
        let mut first_semaphore = heph_expect_success!(renderer.create_semaphore());
        let mut second_semaphore = heph_expect_success!(renderer.create_semaphore());
        let frame_barrier = Arc::new(Barrier::new(2));
        let (buffer_sender, buffer_receiver) = std::sync::mpsc::channel();
        let mut first_worker = renderer.spawn_worker();
        let mut last_worker = renderer.spawn_worker();

        for i in 0..N_FRAMES {
            heph_expect_success!(
                last_worker
                    .work(
                        &[doubling_task],
                        Some(Box::new(DoublingParam {
                            pipeline: compute_pipeline.clone(),
                            buffers: create_buffers(&*renderer, 4, i + 1),
                            src_index: 2,
                            wait_semaphores: vec![second_semaphore.clone()],
                            signal_semaphores: Vec::new(),
                            frame_barrier: frame_barrier.clone(),
                            buffer_sender: buffer_sender.clone(),
                        })),
                        true,
                    )
                    .map_err(|(e, _)| e)
            );
            heph_expect_success!(renderer.begin_frame());
            let _ = frame_barrier.wait();
            let buffers = heph_expect_success!(buffer_receiver.recv());
            heph_expect_success!(record_doubling(
                &*renderer,
                compute_pipeline.as_mut(),
                buffers[1].as_ref(),
                buffers[2].as_ref(),
                &[first_semaphore.as_ref()],
                &[second_semaphore.as_ref()],
            ));
            heph_expect_success!(
                first_worker
                    .work(
                        &[doubling_task],
                        Some(Box::new(DoublingParam {
                            pipeline: compute_pipeline.clone(),
                            buffers,
                            src_index: 0,
                            wait_semaphores: Vec::new(),
                            signal_semaphores: vec![first_semaphore.clone()],
                            frame_barrier: frame_barrier.clone(),
                            buffer_sender: buffer_sender.clone(),
                        })),
                        true,
                    )
                    .map_err(|(e, _)| e)
            );
            let _ = frame_barrier.wait();
            let mut buffers = heph_expect_success!(buffer_receiver.recv());
            heph_expect_success!(renderer.end_frame());
            heph_expect_success!(renderer.wait_idle());
            let _ = heph_expect_success!(first_worker.finish());
            let _ = heph_expect_success!(last_worker.finish());
            check_and_destroy_buffers(&*renderer, &mut buffers, 8 * (i + 1));
        }

        heph_expect_success!(renderer.destroy_semaphore(first_semaphore.as_mut()));
        heph_expect_success!(renderer.destroy_semaphore(second_semaphore.as_mut()));
        heph_expect_success!(renderer.destroy_compute_pipeline(compute_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(graphics_pipeline.as_mut()));
    }

    pub(crate) fn test_reusing_semaphore(&self) {
        const FRAMES_IN_FLIGHT: usize = 2;
        const N_FRAMES: usize = 6;

        let mut renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        heph_expect_success!(renderer.set_settings(Settings {
            frames_in_flight: FRAMES_IN_FLIGHT,
            ..Default::default()
        }));
        let (mut compute_pipeline, mut graphics_pipeline) = create_pipelines(&*renderer);
        let mut buffers = create_buffers(&*renderer, 2, 1);
        let mut semaphore = heph_expect_success!(renderer.create_semaphore());
        let mut unused_semaphore = heph_expect_success!(renderer.create_semaphore());

        for i in 0..N_FRAMES {
            heph_expect_success!(renderer.begin_frame());
            if i % FRAMES_IN_FLIGHT == 0 {
                heph_expect_success!(renderer.record_graphics_command(
                    DISPLAY_CANVAS,
                    graphics_pipeline.as_mut(),
                    &[],
                    &TRIANGLE_ARGS,
                    &[],
                    &[semaphore.as_ref(), unused_semaphore.as_ref()]
                ));
                heph_expect_success!(record_doubling(
                    &*renderer,
                    compute_pipeline.as_mut(),
                    buffers[0].as_ref(),
                    buffers[1].as_ref(),
                    &[semaphore.as_ref()],
                    &[],
                ));
            }
            for signal_semaphore in [semaphore.as_ref(), unused_semaphore.as_ref()] {
                heph_expect_err!(
                    renderer.record_graphics_command(
                        DISPLAY_CANVAS,
                        graphics_pipeline.as_mut(),
                        &[],
                        &TRIANGLE_ARGS,
                        &[],
                        &[signal_semaphore]
                    ),
                    Error::InvalidOperation(_)
                );
            }
            heph_expect_err!(
                record_doubling(
                    &*renderer,
                    compute_pipeline.as_mut(),
                    buffers[0].as_ref(),
                    buffers[1].as_ref(),
                    &[semaphore.clone().as_ref()],
                    &[],
                ),
                Error::InvalidOperation(_)
            );
            heph_expect_success!(renderer.end_frame());
        }

        heph_expect_success!(renderer.wait_idle());
        check_and_destroy_buffers(&*renderer, &mut buffers, 2);
        heph_expect_success!(renderer.destroy_semaphore(semaphore.as_mut()));
        heph_expect_success!(renderer.destroy_semaphore(unused_semaphore.as_mut()));
        heph_expect_success!(renderer.destroy_compute_pipeline(compute_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(graphics_pipeline.as_mut()));
    }

    pub(crate) fn test_semaphore_without_signal(&self) {
        self.expect_ignored_wait(false);
    }

    pub(crate) fn test_cyclic_semaphores(&self) {
        self.expect_ignored_wait(true);
    }

    fn test_semaphore_chain(&self, requested_features: &[FeatureRequest]) {
        const FRAMES_IN_FLIGHT: usize = 2;
        const N_FRAMES: usize = 6;
        const SEMAPHORE_COUNT: usize = 5;

        let mut renderer = self.create_renderer_with_any_device(requested_features);
        heph_expect_success!(renderer.set_settings(Settings {
            frames_in_flight: FRAMES_IN_FLIGHT,
            ..Default::default()
        }));
        let (mut compute_pipeline, mut graphics_pipeline) = create_pipelines(&*renderer);
        let mut semaphores = (0..FRAMES_IN_FLIGHT)
            .map(|_| {
                (0..SEMAPHORE_COUNT)
                    .map(|_| heph_expect_success!(renderer.create_semaphore()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut textures = Vec::new();
        let mut frame_buffers = (0..N_FRAMES)
            .map(|i| create_buffers(&*renderer, 3, i + 1))
            .collect::<Vec<_>>();

        for (i, buffers) in frame_buffers.iter().enumerate() {
            let semaphores = &semaphores[i % FRAMES_IN_FLIGHT];
            heph_expect_success!(renderer.begin_frame());
            textures.push(heph_expect_success!(renderer.create_texture(
                &TEXTURE_OPTIONS,
                &TEXTURE_DATA,
                &[],
                &[semaphores[0].as_ref()]
            )));
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[],
                &TRIANGLE_ARGS,
                &[semaphores[0].as_ref()],
                &[semaphores[1].as_ref()]
            ));
            heph_expect_success!(record_doubling(
                &*renderer,
                compute_pipeline.as_mut(),
                buffers[0].as_ref(),
                buffers[1].as_ref(),
                &[semaphores[1].as_ref()],
                &[semaphores[2].as_ref()],
            ));
            heph_expect_success!(record_doubling(
                &*renderer,
                compute_pipeline.as_mut(),
                buffers[1].as_ref(),
                buffers[2].as_ref(),
                &[semaphores[2].as_ref()],
                &[semaphores[3].as_ref()],
            ));
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[],
                &TRIANGLE_ARGS,
                &[semaphores[3].as_ref()],
                &[semaphores[4].as_ref()]
            ));
            textures.push(heph_expect_success!(renderer.create_texture(
                &TEXTURE_OPTIONS,
                &TEXTURE_DATA,
                &[semaphores[4].as_ref()],
                &[]
            )));
            heph_expect_success!(renderer.end_frame());
        }

        heph_expect_success!(renderer.wait_idle());
        for (i, buffers) in frame_buffers.iter_mut().enumerate() {
            check_and_destroy_buffers(&*renderer, buffers, 4 * (i + 1));
        }
        for texture in &mut textures {
            heph_expect_success!(renderer.destroy_texture(texture.as_mut()));
        }
        for semaphore in semaphores.iter_mut().flatten() {
            heph_expect_success!(renderer.destroy_semaphore(semaphore.as_mut()));
        }
        heph_expect_success!(renderer.destroy_compute_pipeline(compute_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(graphics_pipeline.as_mut()));
    }

    fn expect_ignored_wait(&self, cyclic: bool) {
        const N_FRAMES: usize = 3;

        let mut renderer =
            self.create_renderer_with_any_device(&[FeatureRequest::new(ComputeShaders, true)]);
        let (mut compute_pipeline, mut graphics_pipeline) = create_pipelines(&*renderer);
        let mut buffers = create_buffers(&*renderer, 2, 1);
        let mut semaphores = (0..3)
            .map(|_| heph_expect_success!(renderer.create_semaphore()))
            .collect::<Vec<_>>();

        let last_signal_index = match cyclic {
            true => 0,
            false => 2,
        };

        for _ in 0..N_FRAMES {
            heph_expect_success!(renderer.begin_frame());
            heph_expect_success!(renderer.record_graphics_command(
                DISPLAY_CANVAS,
                graphics_pipeline.as_mut(),
                &[],
                &TRIANGLE_ARGS,
                &[semaphores[0].as_ref()],
                &[semaphores[1].as_ref()]
            ));
            heph_expect_success!(record_doubling(
                &*renderer,
                compute_pipeline.as_mut(),
                buffers[0].as_ref(),
                buffers[1].as_ref(),
                &[semaphores[1].as_ref()],
                &[semaphores[last_signal_index].as_ref()],
            ));
            heph_expect_success!(renderer.end_frame());
        }
        heph_expect_success!(renderer.wait_idle());

        let debugger = heph_expect_success!(renderer.detach_debugger());
        let mut warning_count = 0;
        for log in debugger.logs().iter() {
            assert!(!matches!(log.severity(), Severity::Error), "{log}");
            if matches!(log.severity(), Severity::Warning) {
                assert!(log.message().contains("Ignored a semaphore wait"), "{log}");
                warning_count += 1;
            }
        }
        assert_eq!(warning_count, N_FRAMES);
        heph_expect_success!(
            renderer
                .attach_debugger(Debugger::default())
                .map_err(|(e, _)| e)
        );

        check_and_destroy_buffers(&*renderer, &mut buffers, 2);
        for semaphore in &mut semaphores {
            heph_expect_success!(renderer.destroy_semaphore(semaphore.as_mut()));
        }
        heph_expect_success!(renderer.destroy_compute_pipeline(compute_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(graphics_pipeline.as_mut()));
    }

    fn expect_semaphore_rejected(renderer: &TestRenderer, semaphore: &mut dyn RendererSemaphore) {
        let (mut compute_pipeline, mut graphics_pipeline) = create_pipelines(renderer);
        let mut buffers = create_buffers(renderer, 2, 1);

        heph_expect_success!(renderer.begin_frame());
        {
            let semaphores: &[&dyn RendererSemaphore] = &[&*semaphore];
            for (wait_semaphores, signal_semaphores) in [(semaphores, &[][..]), (&[], semaphores)] {
                heph_expect_err!(
                    renderer.create_texture(
                        &TEXTURE_OPTIONS,
                        &TEXTURE_DATA,
                        wait_semaphores,
                        signal_semaphores
                    ),
                    Error::InvalidArgument(_)
                );
                heph_expect_err!(
                    record_doubling(
                        renderer,
                        compute_pipeline.as_mut(),
                        buffers[0].as_ref(),
                        buffers[1].as_ref(),
                        wait_semaphores,
                        signal_semaphores,
                    ),
                    Error::InvalidArgument(_)
                );
                heph_expect_err!(
                    renderer.record_graphics_command(
                        DISPLAY_CANVAS,
                        graphics_pipeline.as_mut(),
                        &[],
                        &TRIANGLE_ARGS,
                        wait_semaphores,
                        signal_semaphores
                    ),
                    Error::InvalidArgument(_)
                );
            }
        }
        heph_expect_success!(renderer.end_frame());
        heph_expect_err!(
            renderer.destroy_semaphore(semaphore),
            Error::InvalidArgument(_)
        );

        heph_expect_success!(renderer.wait_idle());
        for buffer in &mut buffers {
            heph_expect_success!(renderer.destroy_buffer(buffer.as_mut()));
        }
        heph_expect_success!(renderer.destroy_compute_pipeline(compute_pipeline.as_mut()));
        heph_expect_success!(renderer.destroy_graphics_pipeline(graphics_pipeline.as_mut()));
    }
}
