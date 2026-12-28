//! Batched vertex-buffer + draw descriptor [`VertexDraw`].

use super::Platform;

/// One batched vertex bind + draw item: `setVertexBuffer:offset:atIndex:` of `buffer`, `offset`
/// and `index`, then `drawPrimitives:vertexStart:vertexCount:` of `primitive_type`,
/// `vertex_start` and `vertex_count`.
#[derive(Debug)]
#[allow(missing_docs)] // the fields are the two commands' arguments
pub struct VertexDraw<'a, P: Platform> {
    pub buffer: Option<&'a P::Buffer>,
    pub offset: u64,
    pub index: u64,
    pub primitive_type: u64,
    pub vertex_start: u64,
    pub vertex_count: u64,
}

impl<P: Platform> Clone for VertexDraw<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: Platform> Copy for VertexDraw<'_, P> {}
