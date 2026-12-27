use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use ash::vk::Handle;

use crate::renderers::{RendererSemaphore, debug::RendererDebugObject, id::RendererId};

/// Represents a binary Vulkan semaphore.
#[derive(Clone)]
pub struct VulkanSemaphore {
    pub renderer_id: RendererId,
    pub semaphore: ash::vk::Semaphore,
    /// Indicates whether the semaphore is used for signaling and waiting, respectively. Shared
    /// between the clones of the semaphore.
    is_used: Arc<(AtomicBool, AtomicBool)>,
}

impl RendererDebugObject for VulkanSemaphore {}
impl RendererSemaphore for VulkanSemaphore {
    fn is_allocated(&self) -> bool {
        !self.semaphore.is_null()
    }

    fn clone_semaphore(&self) -> Box<dyn RendererSemaphore> {
        Box::new(self.clone())
    }
}

impl VulkanSemaphore {
    pub fn new(renderer_id: RendererId, semaphore: ash::vk::Semaphore) -> Self {
        Self {
            renderer_id,
            semaphore,
            is_used: Arc::default(),
        }
    }

    /// Tries to use the semaphore for signaling, returns `false` if another command already signals
    /// it.
    #[allow(unused)]
    pub fn try_signal(&self) -> bool {
        !self.is_used.0.swap(true, Ordering::Relaxed)
    }

    /// Tries to use the semaphore for waiting, returns `false` if another command already waits for
    /// it.
    #[allow(unused)]
    pub fn try_wait(&self) -> bool {
        !self.is_used.1.swap(true, Ordering::Relaxed)
    }

    /// Allows the semaphore to be used for signaling again.
    pub fn reset_signal(&self) {
        self.is_used.0.store(false, Ordering::Relaxed);
    }

    /// Allows the semaphore to be used for waiting again.
    pub fn reset_wait(&self) {
        self.is_used.1.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_usage() {
        let semaphore = VulkanSemaphore::new(RendererId::new(), ash::vk::Semaphore::null());
        let clone = semaphore.clone();

        assert!(semaphore.try_signal());
        assert!(!semaphore.try_signal());
        assert!(!clone.try_signal());
        assert!(clone.try_wait());
        assert!(!clone.try_wait());
        assert!(!semaphore.try_wait());

        clone.reset_signal();
        assert!(!semaphore.try_wait());
        assert!(semaphore.try_signal());
        assert!(!clone.try_signal());

        semaphore.reset_wait();
        assert!(!clone.try_signal());
        assert!(clone.try_wait());
        assert!(!semaphore.try_wait());
    }
}
