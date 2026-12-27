use crate::renderers::debug::RendererDebugObject;

/// GPU-GPU Sync -- one time use
pub trait RendererSemaphore: RendererDebugObject {
    /// Indicates whether the semaphore has an allocation.
    fn is_allocated(&self) -> bool;
}
