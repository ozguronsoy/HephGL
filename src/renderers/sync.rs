use crate::renderers::debug::RendererDebugObject;

/// GPU-GPU Sync -- one time use
pub trait RendererSemaphore: RendererDebugObject {
    /// Indicates whether the semaphore has an allocation.
    fn is_allocated(&self) -> bool;
    /// Creates a shallow copy of the semaphore.
    fn clone_semaphore(&self) -> Box<dyn RendererSemaphore>;
}

impl Clone for Box<dyn RendererSemaphore> {
    fn clone(&self) -> Self {
        self.clone_semaphore()
    }
}
