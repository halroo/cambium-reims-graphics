//! Compute dispatch grid values ([`Dispatch`], [`IMAGEBLOCK_UNSET`]).

use super::types::MtlSize;

/// A compute dispatch's grid as its encoder call takes it, for a pre-pass that makes ahead what
/// the dispatch makes at its first use
/// ([`ComputePipeline::prepare_dispatch`](super::resource::ComputePipeline::prepare_dispatch)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dispatch {
    /// `dispatchThreads:threadsPerThreadgroup:`'s threads per grid.
    Threads(MtlSize),
    /// `dispatchThreadgroups:threadsPerThreadgroup:`'s threadgroups per grid.
    Threadgroups(MtlSize),
    /// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`,
    /// whose grid the GPU reads.
    ThreadgroupsIndirect,
}

/// The imageblock size, width then height, of a compute encoder that `setImageblockWidth:height:`
/// has not set: 1 by 1, the size Metal's dispatches of such an encoder run a kernel's explicit
/// imageblock at (measured on the M3 Max by metal2vulkan's conformance case
/// `compute-imageblock-sizes`). A pre-pass passes it to
/// [`ComputePipeline::prepare_dispatch`](super::resource::ComputePipeline::prepare_dispatch) for
/// the dispatches before the encoder's first set.
pub const IMAGEBLOCK_UNSET: [u64; 2] = [1, 1];
