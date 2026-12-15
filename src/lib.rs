//! Cache-friendly, parallel, sample-sort-based suffix array construction.
//!
//! This crate is a Rust port of [CaPS-SA] (Khan et al., WABI 2023), a parallel
//! and cache-friendly suffix-array constructor based on sample sort with
//! LCP-enhanced comparison.
//!
//! The crate is generic over the symbol type (`u8`, `u16`, …; any `Ord + Copy`)
//! and the index type (`u32`, `u64`; via the [`Index`] trait). It produces a
//! standard lexicographic suffix array. Callers who need a *generalized* suffix
//! array can supply a [`LimitProvider`] (for example [`SegmentedText`]) to stop
//! comparisons at string boundaries and define their boundary ordering. This
//! avoids enlarging the symbol alphabet with one distinct sentinel per input
//! string.
//!
//! Phase 1 of the port provides the **in-memory** algorithm; the external-memory
//! variant (disk-spilling buckets) is layered on top in a later phase.
//!
//! [CaPS-SA]: https://github.com/jamshed/CaPS-SA

mod ext_bucket;
mod ext_mem;
mod lcp;
mod lcp_memo;
mod limits;
mod pack;
mod sample_sort;

pub use ext_mem::{
    BuildError, ExtMemOpts, build_ext_mem, build_ext_mem_for_filter, build_ext_mem_for_filter_with,
    build_ext_mem_for_positions, build_ext_mem_for_positions_with, build_ext_mem_with,
    build_in_memory_sample_sort, build_in_memory_sample_sort_for_positions,
    build_in_memory_sample_sort_for_positions_with, build_in_memory_sample_sort_with,
    try_build_ext_mem, try_build_ext_mem_for_filter, try_build_ext_mem_for_filter_with,
    try_build_ext_mem_for_positions, try_build_ext_mem_for_positions_with, try_build_ext_mem_with,
    try_build_in_memory_sample_sort, try_build_in_memory_sample_sort_for_positions,
    try_build_in_memory_sample_sort_for_positions_with, try_build_in_memory_sample_sort_with,
};
pub use lcp::{LcpDispatch, Symbol, lcp, lcp_scalar, lcp_u8, suffix_cmp};
pub use lcp_memo::{GeometricMemoizationConfig, LcpMemoizationPolicy};
pub use limits::{BoundaryRank, LimitProvider, PlainText, SegmentedText};
pub use pack::PackedPrefixSeedPolicy;
pub use sample_sort::{
    Opts, build_in_memory, build_in_memory_for_positions, build_in_memory_for_positions_with,
    build_in_memory_for_positions_with_opts, build_in_memory_with, build_in_memory_with_opts,
};

/// Trait implemented by integer types usable as suffix array indices.
///
/// Provided for `u32`, `u64`, and `usize`. The type must represent every
/// requested suffix start. For a full-text build that includes the last
/// position of the text. Custom indices must satisfy
/// `Self::from_usize(i.to_usize()) == i` for every supplied start `i`,
/// because a wide subset sort converts its output back to this type.
pub trait Index:
    Copy
    + Eq
    + Ord
    + Send
    + Sync
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
{
    /// Largest common-prefix length guaranteed to round-trip through this
    /// index type. Every value from zero through this bound must fit.
    /// Explicit subsets use `usize` working arrays when the comparison
    /// bound exceeds this value. The conservative default keeps custom
    /// indices safe without attempting an out-of-range conversion.
    const MAX_STORED_LCP: usize = 0;

    /// Convert from `usize`.
    ///
    /// Current primitive implementations use Rust's `as` casts and
    /// therefore truncate if the value does not fit.
    fn from_usize(v: usize) -> Self;
    /// Convert to `usize`. Lossless for `u32`/`u64`/`usize` on 64-bit targets.
    fn to_usize(self) -> usize;
    /// The zero value.
    fn zero() -> Self;
}

macro_rules! impl_index {
    ($t:ty) => {
        impl Index for $t {
            const MAX_STORED_LCP: usize = <$t>::MAX as usize;

            #[inline]
            fn from_usize(v: usize) -> Self {
                v as $t
            }
            #[inline]
            fn to_usize(self) -> usize {
                self as usize
            }
            #[inline]
            fn zero() -> Self {
                0
            }
        }
    };
}

impl_index!(u32);
impl_index!(u64);
impl_index!(usize);

// Exercise the width boundary in tests without allocating a multi-GiB text.
#[cfg(test)]
impl_index!(u8);
