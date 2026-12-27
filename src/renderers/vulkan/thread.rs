use std::any::Any;

use ash::vk::{
    CommandBuffer, CommandBufferAllocateInfo, CommandBufferBeginInfo, CommandBufferLevel,
    CommandBufferUsageFlags, CommandPool, CommandPoolCreateFlags, CommandPoolCreateInfo,
};

use crate::{
    Error, Result,
    renderers::{
        RendererSemaphore, downcast_ref,
        vulkan::{
            THREAD_CONTEXT_INDEX, VulkanRenderer, descriptor_pool::DescriptorPoolManager,
            frame::VulkanFrame, queue::QueueContext, resources::VulkanBuffer,
            sync::VulkanSemaphore,
        },
    },
};

/// Represents the commands that are submitted to the queue together.
pub(super) struct CommandBatch {
    /// The buffer used to record the commands of the batch.
    pub(super) command_buffer: CommandBuffer,
    /// The semaphores the batch waits for before its commands are executed.
    pub(super) wait_semaphores: Vec<VulkanSemaphore>,
    /// The semaphores the batch signals after its commands are executed.
    pub(super) signal_semaphores: Vec<VulkanSemaphore>,
    /// The semaphore a transfer batch signals when it releases the ownership of its textures to
    /// the graphics queue, or `None` if it hasn't been needed yet.
    pub(super) ownership_semaphore: Option<VulkanSemaphore>,
    /// Indicates whether any command has been recorded in the batch.
    pub(super) recorded: bool,
}

/// Represents the base struct per-thread resources used for recording commands.
#[derive(Default)]
pub(super) struct ThreadContextBase {
    /// The command pool allocated exclusively for this thread.
    pub(super) command_pool: CommandPool,
    /// The command batches allocated for this thread, which are reused each time the frame begins.
    pub(super) command_batches: Vec<CommandBatch>,
    /// The index of the command batch that is being recorded. The batches after it are not used in
    /// the current frame.
    pub(super) command_batch_index: usize,
    /// Indicates whether any debug label had begun in the current frame.
    pub(super) debug_label: bool,
}

/// Represents the per-thread resources used for recording commands to the compute queue.
#[derive(Default)]
pub(super) struct ComputeThreadContext {
    /// The base per-thread resources.
    pub(super) base: ThreadContextBase,
    /// Manages descriptor pools for allocating this thread's descriptor sets. Pools are created on
    /// demand and grow as needed.
    pub(super) descriptor_pool_manager: DescriptorPoolManager,
    /// The pipeline currently bound to the command buffer.
    pub(super) bound_pipeline: Option<ash::vk::Pipeline>,
}

/// Represents the per-thread resources used for recording commands to the graphics queue.
#[derive(Default)]
pub(super) struct GraphicsThreadContext {
    /// The base per-thread resources.
    pub(super) base: ThreadContextBase,
    /// Manages descriptor pools for allocating this thread's descriptor sets. Pools are created on
    /// demand and grow as needed.
    pub(super) descriptor_pool_manager: DescriptorPoolManager,
    /// The pipeline currently bound to the command buffer.
    pub(super) bound_pipeline: Option<ash::vk::Pipeline>,
    /// The texture images of the canvas that the command buffer is rendering into, or empty if it
    /// is not rendering.
    pub(super) render_target_images: Vec<ash::vk::Image>,
    /// The aspect of the render target images.
    pub(super) render_target_aspect_mask: ash::vk::ImageAspectFlags,
}

/// Represents the per-thread resources used for recording commands to the transfer queue.
#[derive(Default)]
pub(super) struct TransferThreadContext {
    /// The base per-thread resources.
    pub(super) base: ThreadContextBase,
    /// The temporary buffers used for transfering data to the GPU.
    pub(super) transfer_buffers: Vec<VulkanBuffer>,
}

/// Provides access to the base per-thread resources of a queue's thread context.
pub(super) trait VulkanThreadContext: Any + Default {
    /// Gets the base per-thread resources.
    fn base(&self) -> &ThreadContextBase;
    /// Gets the base per-thread resources as mutable.
    fn base_mut(&mut self) -> &mut ThreadContextBase;
}

impl VulkanThreadContext for TransferThreadContext {
    fn base(&self) -> &ThreadContextBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ThreadContextBase {
        &mut self.base
    }
}

impl VulkanThreadContext for GraphicsThreadContext {
    fn base(&self) -> &ThreadContextBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ThreadContextBase {
        &mut self.base
    }
}

impl VulkanThreadContext for ComputeThreadContext {
    fn base(&self) -> &ThreadContextBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ThreadContextBase {
        &mut self.base
    }
}

impl ThreadContextBase {
    /// Gets the command batch that is being recorded as mutable.
    pub(super) fn command_batch_mut(&mut self) -> &mut CommandBatch {
        &mut self.command_batches[self.command_batch_index]
    }

    /// Gets the command buffer of the command batch that is being recorded.
    pub(super) fn command_buffer(&self) -> CommandBuffer {
        self.command_batches[self.command_batch_index].command_buffer
    }

    /// Allocates a new command batch from the command pool.
    fn allocate_command_batch(&mut self, logical_device: &ash::Device) -> Result<()> {
        let alloc_info = CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        self.command_batches.push(CommandBatch {
            command_buffer: unsafe { logical_device.allocate_command_buffers(&alloc_info)?[0] },
            wait_semaphores: Vec::new(),
            signal_semaphores: Vec::new(),
            ownership_semaphore: None,
            recorded: false,
        });
        Ok(())
    }
}

impl CommandBatch {
    /// Removes the semaphores from the batch and allows them to be used again.
    pub(super) fn reset_semaphores(&mut self) {
        for semaphore in self.wait_semaphores.drain(..) {
            semaphore.reset_wait();
        }
        for semaphore in self.signal_semaphores.drain(..) {
            semaphore.reset_signal();
        }
    }
}

impl VulkanRenderer {
    /// Checks whether the call is being made from the main thread.
    pub(super) fn is_in_main_thread(&self) -> bool {
        self.main_thread_id == std::thread::current().id()
    }

    /// Checks whether the call is being made from the main thread. If not, returns an error.
    pub(super) fn main_thread_only(&self, fn_name: &str) -> Result<()> {
        match !self.is_in_main_thread() {
            true => Err(Error::InvalidOperation(format!(
                "`Renderer::{fn_name}` can only be called in the main thread."
            ))),
            false => Ok(()),
        }
    }

    /// Gets the current thread's context index.
    pub(super) fn thread_context_index() -> Result<usize> {
        THREAD_CONTEXT_INDEX.with(|index| index.try_get())
    }

    /// Initializes the per-thread execution resources for the renderer.
    ///
    /// ### Important
    /// This function must be run **once per worker thread** that will be
    /// recording commands.
    pub(super) fn initialize_thread(&self) -> Result<()> {
        if let Ok(current_thread_index) = Self::thread_context_index() {
            return Err(Error::InvalidOperation(format!(
                "Current thread ({current_thread_index}) already has a worker."
            )));
        }

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        crate::renderers::thread_context::register(
            &THREAD_CONTEXT_INDEX,
            &mut *device_context.thread_context_masks.lock()?,
            self.main_thread_id == std::thread::current().id(),
        )?;

        self.create_command_pools()?;
        self.create_command_buffers()?;

        Ok(())
    }

    /// Creates a command pool for the current thread of each frame.
    pub(super) fn create_command_pools(&self) -> Result<()> {
        self.destroy_command_pools()?;

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        fn create_command_pool<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
        ) -> Result<()> {
            let pool_info = CommandPoolCreateInfo::default()
                .flags(CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(queue_context.queue_family_index);
            unsafe {
                (*queue_context.frames[frame_index].base().thread_contexts[thread_context_index]
                    .get())
                .base_mut()
                .command_pool = logical_device.create_command_pool(&pool_info, None)?;
            }
            Ok(())
        }
        for frame_index in 0..self.settings.frames_in_flight {
            create_command_pool(
                &device_context.logical_device,
                &device_context.graphics_queue_context,
                frame_index,
                thread_context_index,
            )?;
            create_command_pool(
                &device_context.logical_device,
                &device_context.transfer_queue_context,
                frame_index,
                thread_context_index,
            )?;
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                create_command_pool(
                    &device_context.logical_device,
                    compute_queue_context,
                    frame_index,
                    thread_context_index,
                )?;
            }
        }

        Ok(())
    }

    /// Begins recording the current command batch of the thread context.
    pub(super) fn begin_command_batch<ThreadContext: VulkanThreadContext>(
        logical_device: &ash::Device,
        thread_context: &mut ThreadContext,
    ) -> Result<()> {
        let command_batch = thread_context.base_mut().command_batch_mut();
        command_batch.recorded = false;
        let begin_info =
            CommandBufferBeginInfo::default().flags(CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            logical_device.begin_command_buffer(command_batch.command_buffer, &begin_info)?;
        }

        // The state of a command buffer is not inherited by the next one.
        if let Some(thread_context) =
            <dyn Any>::downcast_mut::<GraphicsThreadContext>(thread_context)
        {
            thread_context.bound_pipeline = None;
            thread_context.render_target_images.clear();
        } else if let Some(thread_context) =
            <dyn Any>::downcast_mut::<ComputeThreadContext>(thread_context)
        {
            thread_context.bound_pipeline = None;
        }
        Ok(())
    }

    /// Ends the current command batch of the thread context, and begins the next one. The labels
    /// that are still active begin again with the next command.
    pub(super) fn next_command_batch<ThreadContext: VulkanThreadContext>(
        &self,
        thread_context: &mut ThreadContext,
    ) -> Result<()> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        let base = thread_context.base_mut();
        if base.debug_label {
            Self::suspend_labels(self.debugger.as_deref(), base.command_buffer())?;
            base.debug_label = false;
        }
        if let Some(thread_context) =
            <dyn Any>::downcast_mut::<GraphicsThreadContext>(thread_context)
        {
            let rendering = unsafe { &*device_context.rendering.get() }
                .as_ref()
                .ok_or(Error::invalid_operation("Device is not set."))?;
            Self::end_rendering(
                &device_context.logical_device,
                rendering.as_ref(),
                thread_context,
                self.settings.array_layer_count(),
                device_context.sampling_stages,
            )?;
        }

        let base = thread_context.base_mut();
        unsafe {
            device_context
                .logical_device
                .end_command_buffer(base.command_buffer())?;
        }
        if base.command_batch_index + 1 == base.command_batches.len() {
            base.allocate_command_batch(&device_context.logical_device)?;
        }
        base.command_batch_index += 1;
        Self::begin_command_batch(&device_context.logical_device, thread_context)
    }

    /// Adds the semaphores of the next command to the thread context, beginning a new command batch
    /// if the command has to wait.
    pub(super) fn use_semaphores<ThreadContext: VulkanThreadContext>(
        &self,
        thread_context: &mut ThreadContext,
        wait_semaphores: &[&dyn RendererSemaphore],
        signal_semaphores: &[&dyn RendererSemaphore],
    ) -> Result<()> {
        for semaphore in wait_semaphores.iter().chain(signal_semaphores) {
            let semaphore = downcast_ref::<VulkanSemaphore>(*semaphore)?;
            if semaphore.renderer_id != self.id {
                return Err(Error::invalid_argument(
                    "Cannot use a semaphore created by another renderer or old device.",
                ));
            }
            if !semaphore.is_allocated() {
                return Err(Error::invalid_argument("Cannot use a destroyed semaphore."));
            }
        }

        if !wait_semaphores.is_empty() && thread_context.base_mut().command_batch_mut().recorded {
            self.next_command_batch(thread_context)?;
        }
        let command_batch = thread_context.base_mut().command_batch_mut();
        for semaphore in wait_semaphores {
            let semaphore = downcast_ref::<VulkanSemaphore>(*semaphore)?;
            if !semaphore.try_wait() {
                return Err(Error::invalid_operation(
                    "Another command already waits for the semaphore.",
                ));
            }
            command_batch.wait_semaphores.push(semaphore.clone());
        }
        for semaphore in signal_semaphores {
            let semaphore = downcast_ref::<VulkanSemaphore>(*semaphore)?;
            if !semaphore.try_signal() {
                return Err(Error::invalid_operation(
                    "Another command already signals the semaphore.",
                ));
            }
            command_batch.signal_semaphores.push(semaphore.clone());
        }
        Ok(())
    }

    /// Makes the current graphics batch of the thread wait until its current transfer batch
    /// releases the ownership of the textures it created.
    pub(super) fn wait_texture_ownership(
        &self,
        logical_device: &ash::Device,
        transfer_context: &mut TransferThreadContext,
        graphics_context: &mut GraphicsThreadContext,
    ) -> Result<()> {
        let transfer_batch = transfer_context.base.command_batch_mut();
        let semaphore = match &transfer_batch.ownership_semaphore {
            Some(semaphore) => semaphore.clone(),
            None => {
                let create_info = ash::vk::SemaphoreCreateInfo::default();
                transfer_batch
                    .ownership_semaphore
                    .insert(VulkanSemaphore::new(self.id, unsafe {
                        logical_device.create_semaphore(&create_info, None)?
                    }))
                    .clone()
            }
        };
        // If the batch already signals the semaphore, an earlier graphics command waits for it, and
        // everything recorded after that command waits too.
        if semaphore.try_signal() {
            let _ = semaphore.try_wait();
            transfer_batch.signal_semaphores.push(semaphore.clone());
            graphics_context
                .base
                .command_batch_mut()
                .wait_semaphores
                .push(semaphore);
        }
        Ok(())
    }

    /// Creates a command buffer for the current thread of each frame.
    pub(super) fn create_command_buffers(&self) -> Result<()> {
        self.destroy_command_buffers()?;

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        fn allocate_buffers<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
        ) -> Result<()> {
            unsafe {
                &mut *queue_context.frames[frame_index].base().thread_contexts[thread_context_index]
                    .get()
            }
            .base_mut()
            .allocate_command_batch(logical_device)
        }
        for frame_index in 0..self.settings.frames_in_flight {
            allocate_buffers(
                &device_context.logical_device,
                &device_context.graphics_queue_context,
                frame_index,
                thread_context_index,
            )?;
            allocate_buffers(
                &device_context.logical_device,
                &device_context.transfer_queue_context,
                frame_index,
                thread_context_index,
            )?;
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                allocate_buffers(
                    &device_context.logical_device,
                    compute_queue_context,
                    frame_index,
                    thread_context_index,
                )?;
            }
        }

        Ok(())
    }

    /// Frees and destroys all per-frame execution resources allocated during
    /// `initialize_frames`.
    pub(super) fn uninitialize_thread(&self) -> Result<()> {
        if Self::thread_context_index().is_err() {
            // Err means the index is set to `INVALID_THREAD_CONTEXT_INDEX`, which means the
            // thread is already uninitialized.
            return Ok(());
        };

        self.destroy_transfer_buffers()?;
        self.destroy_descriptor_pools()?;
        self.destroy_command_buffers()?;
        self.destroy_command_pools()?;

        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        crate::renderers::thread_context::unregister(
            &THREAD_CONTEXT_INDEX,
            &mut *device_context.thread_context_masks.lock()?,
        );

        if let Some(debugger) = self.debugger.as_deref() {
            debugger.clear_labels();
        }

        Ok(())
    }

    /// Destroys the command pools of the current thread if there are any.
    pub(super) fn destroy_command_pools(&self) -> Result<()> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        fn destroy_command_pool<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
        ) {
            let thread_context = unsafe {
                &mut *queue_context.frames[frame_index].base().thread_contexts[thread_context_index]
                    .get()
            }
            .base_mut();
            unsafe {
                logical_device.destroy_command_pool(thread_context.command_pool, None);
            }
            thread_context.command_pool = CommandPool::default();
        }
        for frame_index in 0..self.settings.frames_in_flight {
            destroy_command_pool(
                &device_context.logical_device,
                &device_context.graphics_queue_context,
                frame_index,
                thread_context_index,
            );
            destroy_command_pool(
                &device_context.logical_device,
                &device_context.transfer_queue_context,
                frame_index,
                thread_context_index,
            );
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                destroy_command_pool(
                    &device_context.logical_device,
                    compute_queue_context,
                    frame_index,
                    thread_context_index,
                );
            }
        }

        Ok(())
    }

    /// Destroys the command buffers of the current thread if there are any.
    pub(super) fn destroy_command_buffers(&self) -> Result<()> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        fn destroy_command_buffer<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            queue_context: &QueueContext<Frame>,
            frame_index: usize,
            thread_context_index: usize,
        ) {
            let thread_context = unsafe {
                &mut *queue_context.frames[frame_index].base().thread_contexts[thread_context_index]
                    .get()
            }
            .base_mut();
            for mut command_batch in thread_context.command_batches.drain(..) {
                command_batch.reset_semaphores();
                unsafe {
                    if let Some(semaphore) = command_batch.ownership_semaphore {
                        logical_device.destroy_semaphore(semaphore.semaphore, None);
                    }
                    logical_device.free_command_buffers(
                        thread_context.command_pool,
                        &[command_batch.command_buffer],
                    );
                }
            }
            thread_context.command_batch_index = 0;
        }
        for frame_index in 0..self.settings.frames_in_flight {
            destroy_command_buffer(
                &device_context.logical_device,
                &device_context.graphics_queue_context,
                frame_index,
                thread_context_index,
            );
            destroy_command_buffer(
                &device_context.logical_device,
                &device_context.transfer_queue_context,
                frame_index,
                thread_context_index,
            );
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                destroy_command_buffer(
                    &device_context.logical_device,
                    compute_queue_context,
                    frame_index,
                    thread_context_index,
                );
            }
        }

        Ok(())
    }

    /// Destroys the descriptor pools of the current thread if there are any.
    pub(super) fn destroy_descriptor_pools(&self) -> Result<()> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        for frame_index in 0..self.settings.frames_in_flight {
            unsafe {
                &mut *device_context.graphics_queue_context.frames[frame_index]
                    .base
                    .thread_contexts[thread_context_index]
                    .get()
            }
            .descriptor_pool_manager
            .destroy(&device_context.logical_device);
            if let Some(compute_queue_context) = &device_context.compute_queue_context {
                unsafe {
                    &mut *compute_queue_context.frames[frame_index]
                        .base
                        .thread_contexts[thread_context_index]
                        .get()
                }
                .descriptor_pool_manager
                .destroy(&device_context.logical_device);
            }
        }

        Ok(())
    }

    /// Destroys the transfer buffers of the current thread if there are any.
    pub(super) fn destroy_transfer_buffers(&self) -> Result<()> {
        let device_context = self
            .device_context
            .as_ref()
            .ok_or(Error::invalid_operation("Device is not set."))?;
        let thread_context_index = Self::thread_context_index()?;

        for frame_index in 0..self.settings.frames_in_flight {
            for mut transfer_buffer in unsafe {
                &mut *device_context.transfer_queue_context.frames[frame_index]
                    .base
                    .thread_contexts[thread_context_index]
                    .get()
            }
            .transfer_buffers
            .drain(..)
            {
                unsafe {
                    device_context.vma_allocator.destroy_buffer(
                        transfer_buffer.buffer,
                        &mut transfer_buffer.vma_allocation,
                    );
                }
            }
        }

        Ok(())
    }
}
