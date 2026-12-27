mod fence;
mod semaphore;
mod timeline_semaphore;

use ash::vk::{Queue, SemaphoreCreateInfo, SubmitInfo};
pub use semaphore::*;

use crate::{
    Error, Result,
    renderers::vulkan::{
        VulkanRenderer,
        frame::VulkanFrame,
        queue::QueueContext,
        sync::{fence::FenceFrameSync, timeline_semaphore::TimelineSemaphoreFrameSync},
    },
};

/// Provides frame synchronization operations.
pub(super) trait VulkanFrameSync {
    /// Creates the resources required for frame synchronization.
    fn new(device: &ash::Device, frames_in_flight: usize) -> Result<Self>
    where
        Self: Sized;
    /// Submits the command buffers to the queue.
    fn submit(
        &mut self,
        device: &ash::Device,
        frame_index: usize,
        queue: Queue,
        submits: &[SubmitInfo],
    ) -> Result<()>;
    /// Waits for GPU to finish processing the frame.
    fn wait(&mut self, device: &ash::Device, frame_index: usize) -> Result<()>;
    /// Frees the allocated resources.
    fn destroy(&mut self, device: &ash::Device) -> Result<()>;
}

impl VulkanRenderer {
    /// Creates frame synchronization resources for each queue.
    pub(super) fn create_frame_sync(&mut self) -> Result<()> {
        self.destroy_frame_sync()?;

        let device_context = self
            .device_context
            .as_mut()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        fn create_queue_frame_sync<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            supports_timeline_semaphore: bool,
            frames_in_flight: usize,
            queue_context: &mut QueueContext<Frame>,
        ) -> Result<()> {
            if supports_timeline_semaphore {
                *queue_context.frame_sync.get_mut() = Some(Box::new(
                    TimelineSemaphoreFrameSync::new(logical_device, frames_in_flight)?,
                ));
            } else {
                *queue_context.frame_sync.get_mut() = Some(Box::new(FenceFrameSync::new(
                    logical_device,
                    frames_in_flight,
                )?));
            }
            Ok(())
        }
        create_queue_frame_sync(
            &device_context.logical_device,
            device_context.supports_timeline_semaphore,
            self.settings.frames_in_flight,
            &mut device_context.graphics_queue_context,
        )?;
        create_queue_frame_sync(
            &device_context.logical_device,
            device_context.supports_timeline_semaphore,
            self.settings.frames_in_flight,
            &mut device_context.transfer_queue_context,
        )?;
        if let Some(compute_queue_context) = &mut device_context.compute_queue_context {
            create_queue_frame_sync(
                &device_context.logical_device,
                device_context.supports_timeline_semaphore,
                self.settings.frames_in_flight,
                compute_queue_context,
            )?;
        }

        if device_context.transfer_queue_context.queue
            != device_context.graphics_queue_context.queue
        {
            let create_info = SemaphoreCreateInfo::default();
            for frame in &mut device_context.transfer_queue_context.frames {
                frame.semaphore = Some(unsafe {
                    device_context
                        .logical_device
                        .create_semaphore(&create_info, None)?
                });
            }
        }
        Ok(())
    }

    /// Destroys the frame synchronization resources of each queue.
    pub(super) fn destroy_frame_sync(&mut self) -> Result<()> {
        let device_context = self
            .device_context
            .as_mut()
            .ok_or(Error::invalid_operation("Device is not set."))?;

        fn destroy_queue_frame_sync<Frame: VulkanFrame>(
            logical_device: &ash::Device,
            queue_context: &mut QueueContext<Frame>,
        ) -> Result<()> {
            if let Some(mut frame_sync) = queue_context.frame_sync.get_mut().take() {
                frame_sync.destroy(logical_device)?;
            }
            Ok(())
        }
        destroy_queue_frame_sync(
            &device_context.logical_device,
            &mut device_context.graphics_queue_context,
        )?;
        destroy_queue_frame_sync(
            &device_context.logical_device,
            &mut device_context.transfer_queue_context,
        )?;
        if let Some(compute_queue_context) = &mut device_context.compute_queue_context {
            destroy_queue_frame_sync(&device_context.logical_device, compute_queue_context)?;
        }

        for frame in &mut device_context.transfer_queue_context.frames {
            if let Some(semaphore) = frame.semaphore.take() {
                unsafe {
                    device_context
                        .logical_device
                        .destroy_semaphore(semaphore, None);
                }
            }
        }
        Ok(())
    }
}
