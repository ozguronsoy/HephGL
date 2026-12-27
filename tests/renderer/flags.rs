macro_rules! define_renderer_test_flags {
    (
        $($tfn:ident),* $(,)?
    ) => {
        paste::paste! {
            #[derive(Default, Clone, Copy)]
            pub struct RendererTestFlags {
                /// Skips all tests.
                pub skip_all_tests: bool,

                $(
                    /// Skips testing this feature.
                    pub [<skip_ $tfn>]: bool,
                    /// Indicates whether the feature is not yet implemented, and tests should fail
                    /// with a `todo!()`.
                    pub [<todo_ $tfn>]: bool,
                    /// Indicates whether the feature is not supported by this renderer, and tests
                    /// should fail with an `unimplemented!()`.
                    pub [<unimplemented_ $tfn>]: bool,
                )*
            }
        }
    };
}

define_renderer_test_flags!(
    test_create_multiple_instances,
    test_create_instances_concurrently,
    test_initialize_renderer,
    test_debugger,
    test_enumerate_devices,
    test_set_device,
    test_set_settings,
    test_is_hdr_mode_supported,
    test_buffer_io,
    test_uniform_buffer,
    test_storage_buffer,
    test_index_buffer,
    test_vertex_buffer,
    test_impossible_buffer_size,
    test_texture,
    test_sampler,
    test_canvas,
    test_compute_pipeline,
    test_graphics_pipeline,
    test_reject_foreign_resources,
    test_reject_foreign_pipelines,
    test_reject_resource_use_after_free,
    test_reject_resource_use_in_other_renderer,
    test_reject_resource_use_from_previous_device,
    test_reject_canvas_use_after_free,
    test_reject_canvas_use_in_other_renderer,
    test_reject_canvas_use_from_previous_device,
    test_reject_pipeline_use_after_free,
    test_reject_pipeline_use_in_other_renderer,
    test_reject_pipeline_use_from_previous_device,
    test_reject_semaphore_use_after_free,
    test_reject_semaphore_use_in_other_renderer,
    test_reject_semaphore_use_from_previous_device,
    test_begin_twice,
    test_end_without_begin,
    test_calling_frame_only_fn_outside_of_frame,
    test_resize_window,
    test_calling_main_thread_only_fn_from_worker_thread,
    test_calling_main_thread_only_fn_while_worker_active,
    test_reusing_worker,
    test_workers_begin_before_main,
    test_excess_threads,
    test_single_threaded_compute_discrete_gpu,
    test_single_threaded_compute_integrated_gpu,
    test_single_threaded_compute_cpu,
    test_single_threaded_compute_virtual_gpu,
    test_single_threaded_compute_other,
    test_multi_threaded_compute_discrete_gpu,
    test_multi_threaded_compute_integrated_gpu,
    test_multi_threaded_compute_cpu,
    test_multi_threaded_compute_virtual_gpu,
    test_multi_threaded_compute_other,
    test_semaphores_across_queues,
    test_semaphores_across_workers,
    test_reusing_semaphore,
    test_semaphore_without_signal,
    test_cyclic_semaphores,
    test_render_static_shapes,
    test_render_dynamic_cubes,
    test_render_texture,
    test_render_canvas,
    test_render_mrt,
    test_render_text,
    test_render_mesh,
    test_render_animated_mesh,
    test_render_exploding_mesh,
    test_render_compressed_assets,
    test_render_mesh_shaders,
    test_render_scene_medieval_courtyard
);
