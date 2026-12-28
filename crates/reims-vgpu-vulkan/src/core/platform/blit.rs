//! Borrowed `id<MTLResource>` reference [`ResourceRef`] for encoder resource synchronization and
//! residency declarations.

use super::Platform;

/// An `id<MTLResource>` passed to `synchronizeResource:`, `useResources:count:usage:[stages:]`
/// and `memoryBarrierWithResources:count:`: a buffer, a texture or an indirect command buffer.
/// Nil is `None` around this type.
///
/// A borrowed reference, not a handle: the send retains nothing (D6).
#[derive(Debug)]
pub enum ResourceRef<'a, P: Platform> {
    /// An `id<MTLBuffer>`.
    Buffer(&'a P::Buffer),
    /// An `id<MTLTexture>`.
    Texture(&'a P::Texture),
    /// An `id<MTLIndirectCommandBuffer>`.
    Icb(&'a P::Icb),
}

// Written out: a derive would require `P: Clone`/`P: Copy`.
impl<P: Platform> Clone for ResourceRef<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: Platform> Copy for ResourceRef<'_, P> {}
