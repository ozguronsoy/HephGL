use std::sync::Mutex;

use ash::vk::Handle;

use crate::{
    Result,
    renderers::{RendererSemaphore, debug::RendererDebugObject, id::RendererId},
};

pub struct VulkanSemaphore {
    pub renderer_id: RendererId,
    pub semaphore: ash::vk::Semaphore,
    is_used: Mutex<bool>,
}

impl RendererDebugObject for VulkanSemaphore {}
impl RendererSemaphore for VulkanSemaphore {
    fn is_allocated(&self) -> bool {
        !self.semaphore.is_null()
    }
}

impl VulkanSemaphore {
    pub fn new(renderer_id: RendererId, semaphore: ash::vk::Semaphore) -> Self {
        Self {
            renderer_id,
            semaphore,
            is_used: Mutex::new(false),
        }
    }

    /// Tries to use the semaphore, returns `false` if another command is already using it.
    #[allow(unused)]
    pub fn try_use(&self) -> Result<bool> {
        let mut is_used = self.is_used.lock()?;
        if *is_used {
            Ok(false)
        } else {
            *is_used = true;
            Ok(true)
        }
    }
}
