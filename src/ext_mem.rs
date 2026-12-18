//! External-memory suffix array construction.
//!
//! Implements upstream CaPS-SA's *sample-sort + LCP-enhanced merge*
//! external-memory algorithm:
//!
//! 1. **Presample pivots.** Sort a small deterministic sample and pick
//!    `p − 1` pivots at evenly-spaced ranks, splitting the suffix order into
//!    `p` partitions.
//! 2. **Sort + distribute.** Split the selected positions into `p` subarrays.
//!    In parallel, sort each with a task-local LCP merge-sort, split it by the
//!    pivots, and write each sorted slice directly to its final partition
//!    bucket. The complete intermediate subarray spill is avoided.
//! 3. **Per-partition merge.** Load a whole bucket into RAM, about
//!    `n / p` records for balanced partitions. Merge its sorted slices
//!    using a cascade of two-way LCP-enhanced merges.
//! 4. **Stream output.** Iterate partitions in order and emit each
//!    position via the caller's closure.
//!
//! Budget for the text, position source, bucket metadata and working buffers.
//! Several partitions can be in memory at once, including completed results
//! awaiting emission. A single partition can hold all selected positions.

use std::cmp::Ordering;
use std::io;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;

use crate::Index;
use crate::ext_bucket::{BucketPool, BucketRecord, InMemBucket, SaLcp, SaLcpBucketStore};
use crate::lcp::{LcpDispatch, Symbol};
use crate::lcp_memo::{
    GeometricMemo, GeometricMemoizationConfig, LcpMemoizationPolicy, MemoConfig, MemoStats,
};
use crate::limits::{BoundaryRank, LimitProvider, PlainText};
use crate::pack::{PackedPrefixSeedPolicy, Packer};
use crate::sample_sort;

/// Emit a phase-timing line to stderr if `CAPS_SA_PROFILE` is set in
/// the environment. Used to localise where the ext-mem path spends its
/// time without paying the cost of always logging — see
/// `bench/README.md` "Where AVX-512 helps and where it doesn't" for
/// how this is used.
fn profile_log(message: &str) {
    if std::env::var_os("CAPS_SA_PROFILE").is_some() {
        eprintln!("caps-sa profile  {message}");
    }
}

/// Tunable options for [`build_ext_mem`].
///
/// This structure is non-exhaustive so future releases can add options
/// without repeatedly breaking callers that use struct literals. Start from
/// [`Self::default`] or [`Self::from_env`] and use the builder methods.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ExtMemOpts {
    /// Bound on suffix-comparison context. Comparisons equal through this many
    /// symbols are resolved by [`LimitProvider::boundary_order`], so
    /// `usize::MAX` (the default) is required for ordinary full lexicographic
    /// ordering unless the caller deliberately wants truncated contexts.
    pub max_context: usize,
    /// Number of subarrays (`p` in upstream CaPS-SA). `0` (default) targets
    /// roughly 65,536 selected positions per subarray, clamped to at least one
    /// subarray per Rayon worker and at most 8,192 (and never above `n`).
    pub subproblem_count: usize,
    /// Directory for temp files. Defaults to [`std::env::temp_dir`].
    pub work_dir: PathBuf,
    /// Maximum number of temporary files backing the partition buckets.
    /// Zero (the default) requests one file per Rayon worker. A positive
    /// `CAPS_SA_N_PHYS` overrides this setting. The pool never opens more
    /// files than there are partitions.
    pub physical_file_count: usize,
    /// Use the bounded ordered phase-4 emitter instead of the default
    /// chunk collect-then-emit path. Standalone callers overlap merging on a
    /// helper thread with serial emission on the calling thread. Calls made
    /// from a Rayon worker use bounded sub-batches on that worker's current
    /// pool to avoid waiting for work submitted to a saturated pool. If a
    /// partition merge fails on the caller-pool route, no positions from that
    /// sub-batch are emitted. A callback failure on either route may follow an
    /// emitted prefix. The standalone helper path can also return a later
    /// merge failure after an earlier prefix was emitted. The mode remains
    /// opt-in because it changes phase-4 scheduling and transient result
    /// residency.
    pub ordered_phase4_emit: bool,
    /// Policy for seeding external-memory phase 1 with fixed-depth packed
    /// prefix keys. WGS defaults to [`PackedPrefixSeedPolicy::DenseAlphabetOnly`],
    /// which avoids a second text-sized buffer.
    pub packed_prefix_seed: PackedPrefixSeedPolicy,
    /// Also apply the selected geometric policy to task-local external
    /// phase-1 final merges. Enabled by default in WGS. Independent of packing.
    pub phase1_memoization: bool,
    /// Policy for reusing exact LCP intervals in phase-4 partition merges.
    /// Enabled by default in WGS. See [`Self::phase1_memoization`] for phase 1.
    pub lcp_memoization: LcpMemoizationPolicy,
    // Diagnostic-only implementation detail selected by `from_env()`. It is
    // intentionally not public API: counters are emitted to the profiling log
    // rather than returned to callers, and their shape may evolve freely.
    collect_lcp_memoization_stats: bool,
}

impl Default for ExtMemOpts {
    fn default() -> Self {
        Self {
            max_context: usize::MAX,
            subproblem_count: 0,
            work_dir: std::env::temp_dir(),
            physical_file_count: 0,
            ordered_phase4_emit: false,
            packed_prefix_seed: PackedPrefixSeedPolicy::default(),
            phase1_memoization: true,
            lcp_memoization: LcpMemoizationPolicy::default(),
            collect_lcp_memoization_stats: false,
        }
    }
}

impl ExtMemOpts {
    /// Convenience constructor with the supplied `work_dir` and defaults
    /// for everything else.
    pub fn with_work_dir(work_dir: impl AsRef<Path>) -> Self {
        Self {
            work_dir: work_dir.as_ref().to_path_buf(),
            ..Self::default()
        }
    }

    /// Defaults plus caps-sa environment overrides.
    ///
    /// Recognised variables:
    /// - `CAPS_SA_WORK_DIR` / `CAPS_SA_TMPDIR`: temp-file directory
    /// - `CAPS_SA_SUBPROBLEMS`: subarray count (`p`)
    /// - `CAPS_SA_N_PHYS`: physical backing-file count
    /// - `CAPS_SA_MAX_CONTEXT`: LCP comparison cap
    /// - `CAPS_SA_ORDERED_PHASE4=1|true|yes|on`: bounded ordered phase-4 emit
    /// - `CAPS_SA_PACKED_PREFIX_SEED=0|false|no|off`: disable dense phase-1 keys
    /// - `CAPS_SA_PACKED_PREFIX_REMAP_BYTES`: explicit ranked-text budget.
    ///   A valid budget, including zero, takes precedence over the seed switch.
    /// - `CAPS_SA_GEOMETRIC_MEMO=0|false|no|off`: disable both phases of memoization
    /// - `CAPS_SA_PHASE1_MEMO=0|false|no|off`: disable only phase 1 memoization
    /// - `CAPS_SA_MEMO_PROBE`: ordinary symbols compared before table lookup
    /// - `CAPS_SA_MEMO_MIN_LCP`: minimum exact LCP admitted to the table
    /// - `CAPS_SA_MEMO_ACTIVATE_ENTRIES`: fixed phase-4 entry count, disabling early lookup
    /// - `CAPS_SA_MEMO_CAPACITY`: maximum entries per table
    /// - `CAPS_SA_MEMO_STATS=1|true|yes|on`: detailed phase-4 memoization counters
    ///
    /// Invalid overrides are ignored. Zero-valued numeric memoization
    /// settings retain their defaults. A zero remap budget permits only
    /// already-dense inputs. Tuning applies while the geometric policy is enabled.
    pub fn from_env() -> Self {
        let mut opts = Self::default();
        if let Some(dir) =
            std::env::var_os("CAPS_SA_WORK_DIR").or_else(|| std::env::var_os("CAPS_SA_TMPDIR"))
        {
            opts.work_dir = PathBuf::from(dir);
        }
        if let Some(v) = read_env_usize("CAPS_SA_SUBPROBLEMS") {
            opts.subproblem_count = v;
        }
        if let Some(v) = read_env_usize("CAPS_SA_N_PHYS") {
            opts.physical_file_count = v;
        }
        if let Some(v) = read_env_usize("CAPS_SA_MAX_CONTEXT") {
            opts.max_context = v;
        }
        if read_env_bool("CAPS_SA_ORDERED_PHASE4", false) {
            opts.ordered_phase4_emit = true;
        }
        if let Some(max_extra_bytes) = read_env_usize("CAPS_SA_PACKED_PREFIX_REMAP_BYTES") {
            opts.packed_prefix_seed = PackedPrefixSeedPolicy::remap(max_extra_bytes);
        } else if !read_env_bool("CAPS_SA_PACKED_PREFIX_SEED", true) {
            opts.packed_prefix_seed = PackedPrefixSeedPolicy::Disabled;
        }
        opts.phase1_memoization = read_env_bool("CAPS_SA_PHASE1_MEMO", opts.phase1_memoization);
        if read_env_bool("CAPS_SA_GEOMETRIC_MEMO", true) {
            let mut config = GeometricMemoizationConfig::default();
            if let Some(v) = read_env_nonzero_usize("CAPS_SA_MEMO_PROBE") {
                config = config.with_probe_symbols(v);
            }
            if let Some(v) = read_env_nonzero_usize("CAPS_SA_MEMO_MIN_LCP") {
                config = config.with_min_lcp_symbols(v);
            }
            if let Some(v) = read_env_nonzero_usize("CAPS_SA_MEMO_ACTIVATE_ENTRIES") {
                config = config.with_activate_after_entries(v);
            }
            if let Some(v) = read_env_nonzero_usize("CAPS_SA_MEMO_CAPACITY") {
                config = config.with_max_entries_per_partition(v);
            }
            opts.lcp_memoization = LcpMemoizationPolicy::Geometric(config);
        } else {
            opts.lcp_memoization = LcpMemoizationPolicy::Disabled;
        }
        opts.collect_lcp_memoization_stats = read_env_bool("CAPS_SA_MEMO_STATS", false);
        opts
    }

    /// Builder-style setter for [`Self::max_context`].
    pub fn max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    /// Builder-style setter for [`Self::subproblem_count`].
    pub fn subproblem_count(mut self, subproblem_count: usize) -> Self {
        self.subproblem_count = subproblem_count;
        self
    }

    /// Builder-style setter for [`Self::work_dir`].
    pub fn work_dir(mut self, work_dir: impl AsRef<Path>) -> Self {
        self.work_dir = work_dir.as_ref().to_path_buf();
        self
    }

    /// Builder-style setter for [`Self::physical_file_count`].
    pub fn physical_file_count(mut self, physical_file_count: usize) -> Self {
        self.physical_file_count = physical_file_count;
        self
    }

    /// Builder-style setter for [`Self::ordered_phase4_emit`].
    pub fn ordered_phase4_emit(mut self, ordered_phase4_emit: bool) -> Self {
        self.ordered_phase4_emit = ordered_phase4_emit;
        self
    }

    /// Builder-style setter for [`Self::packed_prefix_seed`].
    pub fn packed_prefix_seed(mut self, packed_prefix_seed: PackedPrefixSeedPolicy) -> Self {
        self.packed_prefix_seed = packed_prefix_seed;
        self
    }

    /// Also apply [`Self::lcp_memoization`] to external phase 1.
    /// Has no effect when the selected policy is disabled.
    pub fn phase1_memoization(mut self, enabled: bool) -> Self {
        self.phase1_memoization = enabled;
        self
    }

    /// Builder-style setter for [`Self::lcp_memoization`].
    pub fn lcp_memoization(mut self, lcp_memoization: impl Into<LcpMemoizationPolicy>) -> Self {
        self.lcp_memoization = lcp_memoization.into();
        self
    }
}

fn read_env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

fn read_env_nonzero_usize(name: &str) -> Option<NonZeroUsize> {
    NonZeroUsize::new(read_env_usize(name)?)
}

fn read_env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name).as_deref() {
        Ok("1" | "true" | "yes" | "on") => true,
        Ok("0" | "false" | "no" | "off") => false,
        _ => default,
    }
}

/// Error type for `try_*` builders whose output callback can return
/// an application-specific error.
#[derive(Debug)]
pub enum BuildError<E> {
    /// An explicit suffix start was invalid, or temporary-file or bucket I/O failed.
    Io(io::Error),
    /// The caller's output callback rejected an emitted suffix-array
    /// position.
    Emit(E),
}

impl<E> From<io::Error> for BuildError<E> {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

fn into_io_result(result: Result<(), BuildError<io::Error>>) -> io::Result<()> {
    match result {
        Ok(()) => Ok(()),
        Err(BuildError::Io(err) | BuildError::Emit(err)) => Err(err),
    }
}

/// Build the suffix array of `text` with disk-backed buckets and pass each
/// position to `emit` in lexicographic order. Each merge loads a full partition,
/// which can contain all selected positions.
///
/// Returns an [`io::Error`] if temp-file I/O fails. The callback may also
/// return an error to abort construction. Temporary bucket state is discarded
/// and its files are cleaned up when their buckets drop, but positions already
/// passed to `emit` cannot be rolled back.
///
/// Equivalent in semantics to [`crate::build_in_memory`]: produces a
/// standard lexicographic suffix array with the "shorter suffix is
/// smaller when one runs off the end" tie-break.
pub fn build_ext_mem<S, F>(text: &[S], opts: &ExtMemOpts, emit: F) -> io::Result<()>
where
    S: Symbol,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_ext_mem(text, opts, emit))
}

/// Generic-error variant of [`build_ext_mem`].
pub fn try_build_ext_mem<S, E, F>(
    text: &[S],
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    F: FnMut(u64) -> Result<(), E>,
{
    try_build_ext_mem_with(text, &PlainText::new(text.len()), opts, emit)
}

/// Variant of [`build_ext_mem`] that accepts a [`LimitProvider`]. With
/// [`PlainText`] this matches [`build_ext_mem`] exactly (and
/// monomorphizes to identical assembly); with
/// [`SegmentedText`][crate::limits::SegmentedText] the LCP scans stop
/// at segment boundaries.
pub fn build_ext_mem_with<S, L, F>(text: &[S], lp: &L, opts: &ExtMemOpts, emit: F) -> io::Result<()>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_ext_mem_with(text, lp, opts, emit))
}

// The last position, rather than the length, must fit. Checking it
// directly avoids forming 2^32 in a possibly 32-bit usize.
fn positions_fit_u32(text_len: usize) -> bool {
    u32::try_from(text_len.saturating_sub(1)).is_ok()
}

/// Generic-error variant of [`build_ext_mem_with`].
pub fn try_build_ext_mem_with<S, L, E, F>(
    text: &[S],
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> Result<(), E>,
{
    // Dispatch on text size: when every suffix position fits in `u32`
    // (n ≤ 2^32), use the narrow record type to halve all the SaLcp
    // bytes — bucket disk I/O, phase-1 records, and the per-partition
    // load in phase 4.
    if positions_fit_u32(text.len()) {
        build_ext_mem_inner::<S, u32, L, E, F>(
            text,
            PositionSource::Identity(text.len()),
            lp,
            opts,
            emit,
        )
    } else {
        build_ext_mem_inner::<S, u64, L, E, F>(
            text,
            PositionSource::Identity(text.len()),
            lp,
            opts,
            emit,
        )
    }
}

/// Like [`build_ext_mem`], but sort only the supplied starts. Skipping a
/// position does not end a suffix that starts earlier. For comparisons
/// bounded by segment ends, use [`build_ext_mem_for_positions_with`].
///
/// Starts may be unsorted. Each must lie in `0..text.len()`.
/// An out-of-range start is detected before emission and returns
/// [`io::ErrorKind::InvalidInput`]. An earlier I/O failure may be reported first.
pub fn build_ext_mem_for_positions<S, F>(
    text: &[S],
    positions: Vec<u64>,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_ext_mem_for_positions(text, positions, opts, emit))
}

/// Generic-error variant of [`build_ext_mem_for_positions`].
pub fn try_build_ext_mem_for_positions<S, E, F>(
    text: &[S],
    positions: Vec<u64>,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    F: FnMut(u64) -> Result<(), E>,
{
    try_build_ext_mem_for_positions_with(text, positions, &PlainText::new(text.len()), opts, emit)
}

/// Variant of [`build_ext_mem_for_positions`] that accepts a
/// [`LimitProvider`]. See [`build_ext_mem_with`] for the semantics.
pub fn build_ext_mem_for_positions_with<S, L, F>(
    text: &[S],
    positions: Vec<u64>,
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_ext_mem_for_positions_with(
        text, positions, lp, opts, emit,
    ))
}

// Only at 2^32 symbols can the automatic record width hold every start
// but not a full-length LCP. Distinct suffixes match for at most n - 1
// symbols. Use that bound for repeated starts, including overlapping
// presamples. A finite context also prevents uncapped packed-run sorts.
fn subset_opts(text_len: usize, opts: &ExtMemOpts) -> std::borrow::Cow<'_, ExtMemOpts> {
    let max = u32::MAX as usize;
    if text_len.checked_sub(1) == Some(max) && opts.max_context > max {
        std::borrow::Cow::Owned(opts.clone().max_context(max))
    } else {
        std::borrow::Cow::Borrowed(opts)
    }
}

/// Generic-error variant of [`build_ext_mem_for_positions_with`].
pub fn try_build_ext_mem_for_positions_with<S, L, E, F>(
    text: &[S],
    positions: Vec<u64>,
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> Result<(), E>,
{
    // The outer builder retains the positions vector through emission.
    if positions_fit_u32(text.len()) {
        build_ext_mem_inner::<S, u32, L, E, F>(
            text,
            PositionSource::Subset(&positions),
            lp,
            &subset_opts(text.len(), opts),
            emit,
        )
    } else {
        build_ext_mem_inner::<S, u64, L, E, F>(
            text,
            PositionSource::Subset(&positions),
            lp,
            opts,
            emit,
        )
    }
}

/// Like [`build_ext_mem_for_positions`] but takes a **predicate** over
/// text positions instead of a pre-materialised `Vec<u64>` of kept
/// positions.
///
/// The predicate runs once per text position. Later reads use a bitmap
/// and per-block counts. The bitmap uses one `u64` per 64 text positions,
/// rounded up. For sparse selections an explicit list can be smaller.
///
/// `keep` is invoked from rayon worker threads in parallel during
/// the bitmap build; it must be `Send + Sync` (typically a plain
/// closure capturing only `&[u8]` references is fine).
pub fn build_ext_mem_for_filter<S, F, Pred>(
    text: &[S],
    keep: Pred,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    F: FnMut(u64) -> io::Result<()>,
    Pred: Fn(u64) -> bool + Send + Sync,
{
    into_io_result(try_build_ext_mem_for_filter(text, keep, opts, emit))
}

/// Generic-error variant of [`build_ext_mem_for_filter`].
pub fn try_build_ext_mem_for_filter<S, E, F, Pred>(
    text: &[S],
    keep: Pred,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    F: FnMut(u64) -> Result<(), E>,
    Pred: Fn(u64) -> bool + Send + Sync,
{
    try_build_ext_mem_for_filter_with(text, keep, &PlainText::new(text.len()), opts, emit)
}

/// Variant of [`build_ext_mem_for_filter`] that accepts a
/// [`LimitProvider`]. See [`build_ext_mem_with`] for the semantics.
pub fn build_ext_mem_for_filter_with<S, L, F, Pred>(
    text: &[S],
    keep: Pred,
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> io::Result<()>,
    Pred: Fn(u64) -> bool + Send + Sync,
{
    into_io_result(try_build_ext_mem_for_filter_with(
        text, keep, lp, opts, emit,
    ))
}

/// Generic-error variant of [`build_ext_mem_for_filter_with`].
pub fn try_build_ext_mem_for_filter_with<S, L, E, F, Pred>(
    text: &[S],
    keep: Pred,
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> Result<(), E>,
    Pred: Fn(u64) -> bool + Send + Sync,
{
    let filtered = FilteredSource::new(text.len(), keep);
    if positions_fit_u32(text.len()) {
        build_ext_mem_inner::<S, u32, L, E, F>(
            text,
            PositionSource::Filtered(filtered),
            lp,
            opts,
            emit,
        )
    } else {
        build_ext_mem_inner::<S, u64, L, E, F>(
            text,
            PositionSource::Filtered(filtered),
            lp,
            opts,
            emit,
        )
    }
}

fn build_ext_mem_inner<S, I, L, E, F>(
    text: &[S],
    source: PositionSource<'_>,
    lp: &L,
    opts: &ExtMemOpts,
    mut emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    F: FnMut(u64) -> Result<(), E>,
{
    let n = source.len();
    if n == 0 {
        return Ok(());
    }
    let p = effective_subproblem_count(n, opts.subproblem_count);
    let dispatch = LcpDispatch::detect();
    let work_dir = opts.work_dir.clone();

    // The fused phase 1 writes directly to partition buckets, so this path
    // needs only one file pool. The previous subarray pool held a complete
    // spilled copy that phase 3 read and wrote again before the final merge.
    // Bucket IDs are in 0..p. Extra files would never receive a write
    // and can exhaust the descriptor limit even on tiny inputs.
    let n_phys = effective_physical_file_count(
        opts.physical_file_count,
        read_env_nonzero_usize("CAPS_SA_N_PHYS"),
        p,
    );
    let phase3_pool = BucketPool::new(n_phys, &work_dir)?;

    profile_log(&format!(
        "build_ext_mem n={n} p={p} index_width={}b n_phys={n_phys}",
        std::mem::size_of::<I>() * 8
    ));

    // The external builder chooses pivots in phase 0 and distributes runs
    // during phase 1. Only the in-memory builder collects samples
    // for a separate phase 2. Reserve here, before workers contend for the
    // bucket locks, since adding a run also records its end offset.
    let part_factory = |j: usize| {
        let mut bucket = phase3_pool.new_bucket::<SaLcp<I>>(j);
        bucket.reserve_partition_boundaries(n, p);
        bucket
    };

    let t = Instant::now();
    let pivots = phase0_presample_pivots::<S, I, L>(text, lp, &source, p, opts, dispatch)?;
    profile_log(&format!(
        "phase0 (presample pivots)  {:.3}s",
        t.elapsed().as_secs_f64()
    ));

    let t = Instant::now();
    // On AVX-512, use the masked tail for sorting and pivot searches
    // even with reuse off. Presampling and phase 4 keep the original dispatch.
    let mut partition_buckets = phase1_sort_and_distribute::<S, I, L, _, _>(
        text,
        lp,
        &source,
        &pivots,
        p,
        opts,
        LcpDispatch::for_sort(),
        part_factory,
    )?;
    profile_log(&format!(
        "phase1 (sort+distribute)   {:.3}s",
        t.elapsed().as_secs_f64()
    ));

    // Release the filtered bitmap and cumulative counts before phase 4.
    // The explicit subset source only borrows its positions.
    drop(source);

    let t = Instant::now();
    let result = phase4_merge_and_emit::<S, I, L, _, E, F>(
        text,
        lp,
        &mut partition_buckets,
        opts.max_context,
        opts.ordered_phase4_emit,
        memo_config(opts.lcp_memoization),
        opts.collect_lcp_memoization_stats,
        &mut emit,
        dispatch,
    );
    profile_log(&format!(
        "phase4 (merge+emit)          {:.3}s",
        t.elapsed().as_secs_f64()
    ));
    result
}

/// The in-memory path sorts subarrays, selects pivots from their samples,
/// then distributes records to RAM-backed partitions for merging.
/// One set of records takes `n × size_of::<SaLcp<I>>()` bytes. Peak usage
/// also depends on overlapping source and destination buffers, working
/// arrays, the text and any caller-supplied position vector.
fn build_in_memory_ss_inner<S, I, L, E, F>(
    text: &[S],
    source: PositionSource<'_>,
    lp: &L,
    opts: &ExtMemOpts,
    mut emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    F: FnMut(u64) -> Result<(), E>,
{
    let n = source.len();
    if n == 0 {
        return Ok(());
    }
    let p = effective_subproblem_count(n, opts.subproblem_count);
    let dispatch = LcpDispatch::detect();

    let factory = |_i: usize| InMemBucket::<SaLcp<I>>::new();

    let (mut subarray_buckets, samples) =
        phase1_sort_sample_spill::<S, I, L, _, _>(text, lp, &source, p, opts, dispatch, factory)?;
    // Same rationale as in `build_ext_mem_inner` — drop the source
    // as soon as phase 1's `fill_chunk` calls have stopped.
    drop(source);
    // In-memory phase 2 pools samples from all chunks. It uses the same
    // context limit as distribution and never sees an external chunk's memo.
    let pivots = phase2_select_pivots::<S, I, L>(text, lp, samples, p, opts.max_context, dispatch);
    let mut partition_buckets = phase3_distribute::<S, I, L, _, _>(
        text,
        lp,
        &mut subarray_buckets,
        &pivots,
        p,
        opts,
        dispatch,
        factory,
    )?;
    drop(subarray_buckets);
    phase4_merge_and_emit::<S, I, L, _, E, F>(
        text,
        lp,
        &mut partition_buckets,
        opts.max_context,
        opts.ordered_phase4_emit,
        memo_config(opts.lcp_memoization),
        opts.collect_lcp_memoization_stats,
        &mut emit,
        dispatch,
    )
}

fn memo_config(policy: LcpMemoizationPolicy) -> Option<MemoConfig> {
    match policy {
        LcpMemoizationPolicy::Disabled => None,
        LcpMemoizationPolicy::Geometric(config) => Some(config.into()),
    }
}

/// In-memory variant of the sample-sort algorithm used by
/// [`build_ext_mem`]. Skips all disk I/O at the cost of holding the
/// (`pos`, `lcp`) records in RAM throughout. Picks `u32` records when
/// `text.len() ≤ 2³²`, falling back to `u64` otherwise. The callback
/// receives one position per suffix in the order defined by [`build_ext_mem`].
pub fn build_in_memory_sample_sort<S, F>(text: &[S], opts: &ExtMemOpts, emit: F) -> io::Result<()>
where
    S: Symbol,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_in_memory_sample_sort(text, opts, emit))
}

/// Generic-error variant of [`build_in_memory_sample_sort`].
pub fn try_build_in_memory_sample_sort<S, E, F>(
    text: &[S],
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    F: FnMut(u64) -> Result<(), E>,
{
    try_build_in_memory_sample_sort_with(text, &PlainText::new(text.len()), opts, emit)
}

/// Variant of [`build_in_memory_sample_sort`] that accepts a
/// [`LimitProvider`].
pub fn build_in_memory_sample_sort_with<S, L, F>(
    text: &[S],
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_in_memory_sample_sort_with(text, lp, opts, emit))
}

/// Generic-error variant of [`build_in_memory_sample_sort_with`].
pub fn try_build_in_memory_sample_sort_with<S, L, E, F>(
    text: &[S],
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> Result<(), E>,
{
    if positions_fit_u32(text.len()) {
        build_in_memory_ss_inner::<S, u32, L, E, F>(
            text,
            PositionSource::Identity(text.len()),
            lp,
            opts,
            emit,
        )
    } else {
        build_in_memory_ss_inner::<S, u64, L, E, F>(
            text,
            PositionSource::Identity(text.len()),
            lp,
            opts,
            emit,
        )
    }
}

/// Subset-positions variant of [`build_in_memory_sample_sort`]. Same
/// position range and error behavior as [`build_ext_mem_for_positions`].
pub fn build_in_memory_sample_sort_for_positions<S, F>(
    text: &[S],
    positions: Vec<u64>,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_in_memory_sample_sort_for_positions(
        text, positions, opts, emit,
    ))
}

/// Generic-error variant of [`build_in_memory_sample_sort_for_positions`].
pub fn try_build_in_memory_sample_sort_for_positions<S, E, F>(
    text: &[S],
    positions: Vec<u64>,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    F: FnMut(u64) -> Result<(), E>,
{
    try_build_in_memory_sample_sort_for_positions_with(
        text,
        positions,
        &PlainText::new(text.len()),
        opts,
        emit,
    )
}

/// Variant of [`build_in_memory_sample_sort_for_positions`] that
/// accepts a [`LimitProvider`].
pub fn build_in_memory_sample_sort_for_positions_with<S, L, F>(
    text: &[S],
    positions: Vec<u64>,
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> io::Result<()>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> io::Result<()>,
{
    into_io_result(try_build_in_memory_sample_sort_for_positions_with(
        text, positions, lp, opts, emit,
    ))
}

/// Generic-error variant of [`build_in_memory_sample_sort_for_positions_with`].
pub fn try_build_in_memory_sample_sort_for_positions_with<S, L, E, F>(
    text: &[S],
    positions: Vec<u64>,
    lp: &L,
    opts: &ExtMemOpts,
    emit: F,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    L: LimitProvider,
    F: FnMut(u64) -> Result<(), E>,
{
    if positions_fit_u32(text.len()) {
        build_in_memory_ss_inner::<S, u32, L, E, F>(
            text,
            PositionSource::Subset(&positions),
            lp,
            &subset_opts(text.len(), opts),
            emit,
        )
    } else {
        build_in_memory_ss_inner::<S, u64, L, E, F>(
            text,
            PositionSource::Subset(&positions),
            lp,
            opts,
            emit,
        )
    }
}

/// Source of the positions to sort.
///
/// - [`PositionSource::Identity`] generates starts on demand.
/// - [`PositionSource::Subset`] borrows the caller's `u64` starts.
///   The entries occupy eight bytes per selected start.
/// - [`PositionSource::Filtered`] uses a bitmap and per-block counts.
enum PositionSource<'a> {
    Identity(usize),
    Subset(&'a [u64]),
    Filtered(FilteredSource),
}

/// Bitmap words per block. Each block covers up to 65,536 text positions.
/// The count table has one `u64` per block plus a final total.
const FILTERED_WORDS_PER_BLOCK: usize = 1024;

/// Streaming position source backed by a **bitmap** of kept positions
/// plus a per-block popcount prefix-sum. No `Vec<u64>` of kept positions
/// is ever materialised.
///
/// The retained entries occupy `8 × (n_words + n_blocks + 1)` bytes.
/// Construction also uses one temporary `u64` count per block.
///
/// [`Self::fill_chunk`] binary-searches the counts and scans at most one
/// block to locate the first selected position. It then visits every word
/// through the last requested position, including gaps in sparse selections.
struct FilteredSource {
    text_len: usize,
    total_kept: usize,
    /// Bitmap: `(bitmap[w] >> b) & 1 == 1` iff position `64 * w + b`
    /// is kept. Length = `text_len.div_ceil(64)`.
    bitmap: Vec<u64>,
    /// `cumsum[i] = sum of set bits in
    /// `bitmap[0 .. i * FILTERED_WORDS_PER_BLOCK]`. Length =
    /// `n_blocks + 1`; the last entry equals `total_kept`.
    cumsum: Vec<u64>,
}

// The final word may end at usize::MAX. Subtract its known valid base
// instead of rounding that end up to a multiple of 64.
fn filtered_word_bits(text_len: usize, word_idx: usize) -> usize {
    (text_len - word_idx * 64).min(64)
}

impl FilteredSource {
    /// Build a [`FilteredSource`] by walking the predicate once over
    /// `0..text_len` to fill the bitmap, then accumulating per-block
    /// popcounts.
    ///
    /// The predicate is invoked exactly `text_len` times here; once
    /// the bitmap is built, `fill_chunk` never calls it again. This
    /// trades one full predicate pass for zero per-position calls
    /// during all subsequent random-access `fill_chunk`s — a clear
    /// win when (as in caps-sa's phase 1) every position is read at
    /// least once.
    fn new<Pred>(text_len: usize, keep: Pred) -> Self
    where
        Pred: Fn(u64) -> bool + Send + Sync,
    {
        let n_words = text_len.div_ceil(64);
        // Parallel per-word bitmap build. Each word reads 64 text
        // positions (clamped at `text_len`), packs them into a u64.
        let bitmap: Vec<u64> = (0..n_words)
            .into_par_iter()
            .map(|w| {
                let mut word: u64 = 0;
                let base = (w as u64) * 64;
                let limit = filtered_word_bits(text_len, w);
                for b in 0..limit {
                    if keep(base + b as u64) {
                        word |= 1u64 << b;
                    }
                }
                word
            })
            .collect();

        // Per-block popcount cumsum. Each block covers
        // `FILTERED_WORDS_PER_BLOCK` words = `FILTERED_BITS_PER_BLOCK`
        // text positions.
        let n_blocks = n_words.div_ceil(FILTERED_WORDS_PER_BLOCK);
        let per_block: Vec<u64> = (0..n_blocks)
            .into_par_iter()
            .map(|i| {
                let start = i * FILTERED_WORDS_PER_BLOCK;
                let end = ((i + 1) * FILTERED_WORDS_PER_BLOCK).min(n_words);
                let mut c: u64 = 0;
                for &word in &bitmap[start..end] {
                    c += word.count_ones() as u64;
                }
                c
            })
            .collect();
        let mut cumsum = Vec::with_capacity(n_blocks + 1);
        let mut s: u64 = 0;
        cumsum.push(0);
        for &k in &per_block {
            s += k;
            cumsum.push(s);
        }
        let total_kept = s as usize;
        Self {
            text_len,
            total_kept,
            bitmap,
            cumsum,
        }
    }

    /// Number of kept positions.
    #[inline]
    fn len(&self) -> usize {
        self.total_kept
    }

    /// Fill `dst` with the next `dst.len()` kept positions starting
    /// from the `start`-th (0-based) kept position. See type-level
    /// doc for the algorithm; this is the hot path during phase 1
    /// fill_chunk.
    fn fill_chunk<I: Index>(&self, start: usize, dst: &mut [I]) {
        debug_assert!(start + dst.len() <= self.total_kept);
        if dst.is_empty() {
            return;
        }

        // (1) Locate the block containing the `start`-th set bit.
        // `partition_point(|c| c <= start)` gives the first cumsum
        // entry strictly greater than `start`; previous index is the
        // containing block.
        let pp = self.cumsum.partition_point(|&c| c <= start as u64);
        debug_assert!(pp > 0);
        let block_idx = pp - 1;
        let mut word_idx = block_idx * FILTERED_WORDS_PER_BLOCK;
        let mut skip = start as u64 - self.cumsum[block_idx];

        // (2) Skip the first `skip` set bits — possibly spanning
        // several bitmap words. Whole words with `popcount ≤ skip`
        // are consumed wholesale; the final partial word has its
        // lowest `skip` set bits cleared so the emit loop sees only
        // un-skipped 1s.
        //
        // Note: a naive `while skip >= 64 { … }` is wrong because a
        // word's popcount can be far less than 64; we must subtract
        // the actual popcount each iteration, not 64. This matters
        // any time the bitmap is sparser than ~50%.
        let n_words = self.bitmap.len();
        let mut word: u64 = if word_idx < n_words {
            self.bitmap[word_idx]
        } else {
            0
        };
        while skip > 0 {
            let pc = word.count_ones() as u64;
            if skip < pc {
                // Consume `skip` lowest set bits inside the current
                // word; emit loop continues from the remaining ones.
                for _ in 0..skip {
                    word &= word - 1;
                }
                break;
            }
            // Skip ≥ pc: consume the whole word and advance.
            skip -= pc;
            word_idx += 1;
            word = if word_idx < n_words {
                self.bitmap[word_idx]
            } else {
                0
            };
        }

        // (3) Walk `word`+subsequent words, emitting one position per
        // set bit. Uses `trailing_zeros` to jump straight to the next
        // 1 inside a word, then clears it via `word &= word - 1`.
        let mut written = 0usize;
        let need = dst.len();
        loop {
            while word != 0 && written < need {
                let bit = word.trailing_zeros() as u64;
                let pos = (word_idx as u64) * 64 + bit;
                debug_assert!((pos as usize) < self.text_len);
                dst[written] = I::from_usize(pos as usize);
                written += 1;
                word &= word - 1;
            }
            if written == need {
                break;
            }
            word_idx += 1;
            debug_assert!(
                word_idx < n_words,
                "FilteredSource::fill_chunk: walked past bitmap end \
                 ({written}/{need} emitted, word_idx={word_idx}, n_words={n_words})"
            );
            word = self.bitmap[word_idx];
        }
    }
}

impl<'a> PositionSource<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Identity(n) => *n,
            Self::Subset(p) => p.len(),
            Self::Filtered(f) => f.len(),
        }
    }

    /// Fill `dst` with positions for the half-open subarray range
    /// `[start, start + dst.len())`, narrowing the caller's `u64`
    /// positions into `I` via [`Index::from_usize`]. For
    /// [`PositionSource::Identity`] this generates the contiguous
    /// integer range on the fly; for [`PositionSource::Subset`] it
    /// reads from the caller's slice; for [`PositionSource::Filtered`]
    /// it walks the cached bitmap from the first relevant block.
    fn fill_chunk<I: Index>(&self, text_len: usize, start: usize, dst: &mut [I]) -> io::Result<()> {
        match self {
            Self::Identity(_) => {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = I::from_usize(start + i);
                }
            }
            Self::Subset(p) => {
                let end = start + dst.len();
                for (slot, &v) in dst.iter_mut().zip(p[start..end].iter()) {
                    // Validate during the copy. Narrowing first could turn
                    // an invalid u64 into a valid but unrelated u32 start.
                    if v >= text_len as u64 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("suffix start {v} outside text of length {text_len}"),
                        ));
                    }
                    *slot = I::from_usize(v as usize);
                }
            }
            Self::Filtered(f) => f.fill_chunk(start, dst),
        }
        Ok(())
    }
}

/// Target subarray size used by [`effective_subproblem_count`] when
/// auto-picking `p`. Smaller means more (smaller) subarrays — lower
/// per-task phase-1 scratch, at the cost of more pivot splits and logical
/// partition pieces.
const PHASE1_TARGET_CHUNK: usize = 65_536;
/// Hard cap on the number of subarrays. Matches upstream CaPS-SA's
/// default of 8192. The cap keeps pivot splitting, logical partition metadata,
/// and the number of lock acquisitions bounded.
const PHASE1_MAX_PARTITIONS: usize = 8192;

fn effective_physical_file_count(
    requested: usize,
    env_override: Option<NonZeroUsize>,
    partitions: usize,
) -> usize {
    let count = env_override
        .or_else(|| NonZeroUsize::new(requested))
        .map_or_else(rayon::current_num_threads, NonZeroUsize::get);
    count.min(partitions)
}

fn effective_subproblem_count(n: usize, requested: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let raw = if requested == 0 {
        let nthreads = rayon::current_num_threads().max(1);
        let p_from_size = n.div_ceil(PHASE1_TARGET_CHUNK);
        // At least one chunk per thread (otherwise we leave cores idle),
        // at most `PHASE1_MAX_PARTITIONS` (so pivot splitting and partition
        // metadata stay manageable). For
        // small inputs `p_from_size` is well below the cap, so the
        // formula degrades gracefully to roughly "one chunk per thread";
        // for human-scale inputs the cap binds and per-task scratch
        // stays in the tens-of-MB range.
        p_from_size.clamp(nthreads, PHASE1_MAX_PARTITIONS)
    } else {
        requested
    };
    raw.clamp(1, n)
}

// Both phase-1 paths use the same bounds. The last rounded-up endpoint can
// exceed usize::MAX even though every position in 0..n is representable.
fn chunk_bounds(n: usize, chunk_size: usize, i: usize) -> (usize, usize) {
    let start = i.saturating_mul(chunk_size).min(n);
    (start, start.saturating_add(chunk_size).min(n))
}

/// In-memory sample sort keeps each sorted subarray in a separate bucket.
/// When there are at least as many subarrays as workers, each task sorts
/// locally. Otherwise it can split its sort across workers. Scratch space
/// depends on both subarray size and the number of live tasks.
#[allow(clippy::too_many_arguments)]
fn phase1_sort_sample_spill<S, I, L, B, MkB>(
    text: &[S],
    lp: &L,
    source: &PositionSource<'_>,
    p: usize,
    opts: &ExtMemOpts,
    dispatch: LcpDispatch,
    mk_bucket: MkB,
) -> io::Result<(Vec<B>, Vec<I>)>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    MkB: Fn(usize) -> B + Send + Sync,
{
    let n = source.len();
    let chunk_size = n.div_ceil(p);
    let samples_target_total = sample_target_total(n, p);
    let task_local_sort = p >= rayon::current_num_threads().max(1);

    let per_subarray: Vec<(B, Vec<I>)> = (0..p)
        .into_par_iter()
        .map(|i| {
            let (start, end) = chunk_bounds(n, chunk_size, i);
            let len = end - start;

            let mut bucket = mk_bucket(i);
            if len == 0 {
                return Ok::<_, io::Error>((bucket, Vec::new()));
            }

            // In-memory sort of this subarray with LCP maintenance.
            let mut sa: Vec<I> = vec![I::zero(); len];
            source.fill_chunk(text.len(), start, &mut sa)?;
            let mut sa_w = vec![I::zero(); len];
            let mut lcp_arr = vec![I::zero(); len];
            let mut lcp_w = vec![I::zero(); len];
            if task_local_sort {
                sample_sort::merge_sort_task_local(
                    text,
                    lp,
                    &mut sa,
                    &mut sa_w,
                    &mut lcp_arr,
                    &mut lcp_w,
                    opts.max_context,
                    dispatch,
                );
            } else {
                sample_sort::merge_sort(
                    text,
                    lp,
                    &mut sa,
                    &mut sa_w,
                    &mut lcp_arr,
                    &mut lcp_w,
                    opts.max_context,
                    dispatch,
                );
            }

            // Pull `samples_per_subarray` evenly-spaced positions out of
            // the now-sorted subarray. Deterministic — no RNG needed for
            // pivot selection to be globally well-distributed.
            let samples_per_subarray = samples_target_total.div_ceil(p).min(len);
            let samples = evenly_spaced(&sa, samples_per_subarray);

            // Spill (position, lcp) records to the bucket. `lcp[0]`
            // remains 0 (set by the merge-sort base case), making each
            // subarray its own well-formed LCP-annotated sorted run.
            bucket.add_soa(&sa, &lcp_arr)?;

            Ok((bucket, samples))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut buckets = Vec::with_capacity(p);
    let mut all_samples = Vec::with_capacity(samples_target_total);
    for (bucket, samples) in per_subarray {
        buckets.push(bucket);
        all_samples.extend(samples);
    }
    Ok((buckets, all_samples))
}

/// Target sample count *across all subarrays*. Matches upstream CaPS-SA's
/// "`c · ln n`" rule per subarray with `c = 4`, so the global pool is
/// `p · 4 · ln n` samples.
fn sample_target_total(n: usize, p: usize) -> usize {
    let ln_n = (n as f64).ln().max(1.0);
    let per = (4.0 * ln_n).ceil() as usize;
    // At least p (so we have enough to pick p-1 pivots) and at most n.
    p.saturating_mul(per).clamp(p, n)
}

// The rank fits because i < parts, but the product can overflow before
// division, even at ordinary sample counts on 32-bit hosts.
fn sample_rank(n: usize, i: usize, parts: usize) -> usize {
    debug_assert!(i < parts);
    match i.checked_mul(n) {
        Some(product) => product / parts,
        None => (i as u128 * n as u128 / parts as u128) as usize,
    }
}

/// Pick `count` evenly-spaced elements from a slice. Deterministic, which
/// keeps the algorithm reproducible without an RNG dependency.
fn evenly_spaced<T: Copy>(xs: &[T], count: usize) -> Vec<T> {
    let n = xs.len();
    if count == 0 || n == 0 {
        return Vec::new();
    }
    if count >= n {
        return xs.to_vec();
    }
    // Pick indices at positions (i + 0.5) · n / count for i in 0..count,
    // i.e. the floor of each midpoint. Rounding can select an endpoint.
    (0..count)
        .map(|i| xs[sample_rank(n, 2 * i + 1, 2 * count)])
        .collect()
}

/// Phase 2: globally sort the pooled samples and pick `p − 1` pivots at
/// evenly-spaced ranks.
fn phase2_select_pivots<S, I, L>(
    text: &[S],
    lp: &L,
    mut samples: Vec<I>,
    p: usize,
    max_ctx: usize,
    dispatch: LcpDispatch,
) -> Vec<I>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
{
    if p <= 1 || samples.is_empty() {
        return Vec::new();
    }
    let n_samples = samples.len();
    let mut sa_w = vec![I::zero(); n_samples];
    let mut lcp = vec![I::zero(); n_samples];
    let mut lcp_w = vec![I::zero(); n_samples];
    sample_sort::merge_sort(
        text,
        lp,
        &mut samples,
        &mut sa_w,
        &mut lcp,
        &mut lcp_w,
        max_ctx,
        dispatch,
    );

    // p-1 pivots at evenly-spaced ranks across the sorted sample pool.
    (1..p)
        .map(|j| samples[sample_rank(n_samples, j, p)])
        .collect()
}

/// Phase 3: walk each subarray *in parallel*, load it into RAM,
/// binary-search the pivots to find its `p` sub-subarray boundaries,
/// and append each sub-subarray to the corresponding partition bucket.
///
/// Partition buckets are wrapped in a [`Mutex`] each so multiple
/// threads can write to different partitions concurrently without
/// shard-merging afterwards. With `p` in the thousands and `T` in the
/// tens, lock contention is negligible (probability that two threads
/// want the same partition at the same instant is `~T/p`); the lock
/// scope per acquisition is one `add_slice` + `mark_boundary` of a
/// few-KB sub-subarray.
///
/// Phase 4 doesn't care about the relative order of sub-subarrays
/// within a partition — only that each one between consecutive
/// boundaries is internally sorted. Both properties hold under
/// arbitrary thread interleaving.
#[allow(clippy::too_many_arguments)]
fn phase3_distribute<S, I, L, B, MkB>(
    text: &[S],
    lp: &L,
    subarray_buckets: &mut [B],
    pivots: &[I],
    p: usize,
    opts: &ExtMemOpts,
    dispatch: LcpDispatch,
    mk_bucket: MkB,
) -> io::Result<Vec<B>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    MkB: Fn(usize) -> B + Send + Sync,
{
    let _ = opts; // work_dir is used only by the ext-mem factory closure now
    let partition_buckets: Vec<Mutex<B>> = (0..p).map(|j| Mutex::new(mk_bucket(j))).collect();

    subarray_buckets
        .par_iter_mut()
        .try_for_each(|sub_bucket| -> io::Result<()> {
            if sub_bucket.total_records() == 0 {
                return Ok(());
            }
            let records = sub_bucket.load_all()?;

            // Find p-1 split points by binary-searching each pivot's
            // *upper bound* in the sorted subarray.
            let mut splits = Vec::with_capacity(p + 1);
            splits.push(0usize);
            for &pivot in pivots {
                splits.push(upper_bound_by_pivot(
                    &records,
                    pivot,
                    text,
                    lp,
                    opts.max_context,
                    dispatch,
                ));
            }
            splits.push(records.len());

            // Distribute each sub-subarray. Reset the first record's
            // `lcp` to 0 so the per-partition merge sees a well-formed
            // boundary.
            for j in 0..p {
                let lo = splits[j];
                let hi = splits[j + 1];
                if lo >= hi {
                    continue;
                }
                let mut bucket = partition_buckets[j].lock().unwrap();
                bucket.add_slice_reset_first_lcp(&records[lo..hi])?;
                bucket.mark_boundary();
            }
            Ok(())
        })?;

    // Unwrap the Mutexes — at this point only this thread holds
    // references, so the locks are uncontended.
    Ok(partition_buckets
        .into_iter()
        .map(|m| m.into_inner().expect("partition mutex poisoned"))
        .collect())
}

/// Choose `p - 1` pivots before sorting the phase-1 subarrays.
///
/// Any sorted splitters produce a correct sample sort; their quality affects
/// partition balance, not ordering. Selecting them from a cheap block-strided
/// pre-sample lets phase 1 write sorted pieces directly to final partition
/// buckets instead of spilling and re-reading every record in a separate
/// distribution phase.
fn phase0_presample_pivots<S, I, L>(
    text: &[S],
    lp: &L,
    source: &PositionSource<'_>,
    p: usize,
    opts: &ExtMemOpts,
    dispatch: LcpDispatch,
) -> io::Result<Vec<I>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
{
    let n = source.len();
    if p <= 1 || n == 0 {
        return Ok(Vec::new());
    }

    // PositionSource::fill_chunk is substantially cheaper for a contiguous
    // block than for the same number of singleton calls, particularly for the
    // filtered bitmap source used by ruSTAR.
    const BLOCK: usize = 64;
    let target = sample_target_total(n, p).min(n);
    let n_blocks = target.div_ceil(BLOCK).max(1);
    let stride = (n / n_blocks).max(1);

    let mut sample: Vec<I> = Vec::with_capacity(n_blocks * BLOCK);
    let mut start = 0usize;
    while start < n && sample.len() < target {
        let len = BLOCK.min(n - start);
        let base = sample.len();
        sample.resize(base + len, I::zero());
        source.fill_chunk(text.len(), start, &mut sample[base..])?;
        start += stride;
    }
    if sample.is_empty() {
        return Ok(Vec::new());
    }

    let m = sample.len();
    let mut sa_w = vec![I::zero(); m];
    let mut lcp = vec![I::zero(); m];
    let mut lcp_w = vec![I::zero(); m];
    sample_sort::merge_sort(
        text,
        lp,
        &mut sample,
        &mut sa_w,
        &mut lcp,
        &mut lcp_w,
        opts.max_context,
        dispatch,
    );

    Ok((1..p).map(|i| sample[sample_rank(m, i, p)]).collect())
}

/// Prepare the optional packed seed only after all cheap eligibility checks.
fn packed_prefix_seed_params<S: Symbol, L: LimitProvider>(
    text: &[S],
    lp: &L,
    opts: &ExtMemOpts,
) -> Option<(Packer, BoundaryRank)> {
    if opts.packed_prefix_seed == PackedPrefixSeedPolicy::Disabled
        || opts.max_context != usize::MAX
        || std::any::TypeId::of::<S>() != std::any::TypeId::of::<u8>()
    {
        return None;
    }

    // `boundary_rank` is a semantic capability declaration, not the enable
    // switch. Ask only when the policy permits packing and all cheap generic
    // eligibility checks pass; then scan the alphabet at most once.
    let rank = lp.boundary_rank()?;
    let packer = crate::pack::seed_params(text, opts.packed_prefix_seed)?;
    Some((packer, rank))
}

/// Sort each phase-1 subarray and distribute its sorted pieces directly to
/// the final partition buckets.
///
/// Pivots have already been selected by [`phase0_presample_pivots`], so the
/// subarrays never need to be written to one bucket pool and read back into a
/// second one. The partition pieces remain individually sorted and retain an
/// LCP reset at every boundary, exactly as the cascade merge requires.
#[allow(clippy::too_many_arguments)]
fn phase1_sort_and_distribute<S, I, L, B, MkB>(
    text: &[S],
    lp: &L,
    source: &PositionSource<'_>,
    pivots: &[I],
    p: usize,
    opts: &ExtMemOpts,
    dispatch: LcpDispatch,
    mk_bucket: MkB,
) -> io::Result<Vec<B>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    MkB: Fn(usize) -> B + Send + Sync,
{
    let n = source.len();
    let chunk_size = n.div_ceil(p);
    let partition_buckets: Vec<Mutex<B>> = (0..p).map(|j| Mutex::new(mk_bucket(j))).collect();
    let task_local_sort = p >= rayon::current_num_threads().max(1);
    let packed_seed = packed_prefix_seed_params(text, lp, opts);
    if opts.packed_prefix_seed != PackedPrefixSeedPolicy::Disabled {
        profile_log(if packed_seed.is_some() {
            "phase1 packed-prefix seed active"
        } else {
            "phase1 packed-prefix seed unavailable; using comparison sort"
        });
    }

    (0..p).into_par_iter().try_for_each(|i| -> io::Result<()> {
        let (start, end) = chunk_bounds(n, chunk_size, i);
        let len = end - start;
        if len == 0 {
            return Ok(());
        }

        let mut sa: Vec<I> = vec![I::zero(); len];
        source.fill_chunk(text.len(), start, &mut sa)?;
        let mut sa_w = vec![I::zero(); len];
        let mut lcp_arr = vec![I::zero(); len];
        let mut lcp_w = vec![I::zero(); len];
        // Keep one distribution worker for both modes (see sort_reusing).
        // With fewer chunks than workers, retain nested Rayon parallelism.
        // A failed packing eligibility check still permits task-local reuse.
        if opts.phase1_memoization
            && task_local_sort
            && opts.lcp_memoization != LcpMemoizationPolicy::Disabled
        {
            sort_reusing(
                text,
                lp,
                &packed_seed,
                &mut sa,
                &mut sa_w,
                &mut lcp_arr,
                &mut lcp_w,
                opts,
                dispatch,
            );
        } else if let Some((packer, rank)) = packed_seed.as_ref() {
            crate::pack::seed_subarray::<_, _, _, false>(
                text,
                lp,
                packer,
                *rank,
                &mut sa,
                &mut lcp_arr,
                &mut sa_w,
                &mut lcp_w,
                dispatch,
                task_local_sort,
                None,
            );
            #[cfg(test)]
            tests::PACKED_USED.set(true);
            // Sorted by key, with the merge kernel run only inside equal-key
            // groups.
        } else if task_local_sort {
            sample_sort::merge_sort_task_local(
                text,
                lp,
                &mut sa,
                &mut sa_w,
                &mut lcp_arr,
                &mut lcp_w,
                opts.max_context,
                dispatch,
            );
        } else {
            sample_sort::merge_sort(
                text,
                lp,
                &mut sa,
                &mut sa_w,
                &mut lcp_arr,
                &mut lcp_w,
                opts.max_context,
                dispatch,
            );
        }
        drop(sa_w);
        drop(lcp_w);

        // Consecutive pivots have non-decreasing upper bounds. Galloping from
        // the previous split avoids restarting a full binary search p times.
        let mut splits = Vec::with_capacity(p + 1);
        splits.push(0usize);
        let mut from = 0usize;
        for &pivot in pivots {
            from =
                upper_bound_positions_from(&sa, from, pivot, text, lp, opts.max_context, dispatch);
            splits.push(from);
        }
        splits.push(sa.len());

        for j in 0..p {
            let (lo, hi) = (splits[j], splits[j + 1]);
            if lo >= hi {
                continue;
            }
            let mut bucket = partition_buckets[j].lock().unwrap();
            bucket.add_soa_reset_first_lcp(&sa[lo..hi], &lcp_arr[lo..hi])?;
            bucket.mark_boundary();
        }
        Ok(())
    })?;

    Ok(partition_buckets
        .into_iter()
        .map(|m| m.into_inner().expect("partition mutex poisoned"))
        .collect())
}

// Keep only the optional sort out of line. With separate distribution
// workers, LLVM 23 stopped inlining the overflow write under the bucket
// lock and ruSTAR slowed down even with reuse off. If this changes, check
// both the pivot search and the pooled append in both modes.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sort_reusing<S: Symbol, I: Index, L: LimitProvider>(
    text: &[S],
    lp: &L,
    packed_seed: &Option<(Packer, BoundaryRank)>,
    sa: &mut [I],
    sa_w: &mut [I],
    lcp_arr: &mut [I],
    lcp_w: &mut [I],
    opts: &ExtMemOpts,
    dispatch: LcpDispatch,
) {
    // One table lives for this chunk only. Entries describe matches in the
    // original text, so different packed keys may reuse the same interval.
    // Drop it before splitting the sorted chunk or taking any bucket lock.
    let mut memo = if sa.len() > 1 {
        memo_config(opts.lcp_memoization).map(GeometricMemo::for_phase1)
    } else {
        None
    };
    if let Some((packer, rank)) = packed_seed.as_ref() {
        crate::pack::seed_subarray::<_, _, _, true>(
            text,
            lp,
            packer,
            *rank,
            sa,
            lcp_arr,
            sa_w,
            lcp_w,
            dispatch,
            true,
            memo.as_mut(),
        );
        #[cfg(test)]
        {
            tests::PACKED_USED.set(true);
            if memo.is_some_and(|m| m.finish().skipped_matches > 0) {
                tests::PACKED_REUSED.set(true);
            }
        }
    } else {
        sample_sort::merge_sort_task_local_memoized(
            text,
            lp,
            sa,
            sa_w,
            lcp_arr,
            lcp_w,
            opts.max_context,
            dispatch,
            memo.as_mut(),
        );
        #[cfg(test)]
        if memo.is_some_and(|m| m.finish().skipped_matches > 0) {
            tests::UNPACKED_REUSED.set(true);
        }
    }
}

/// Upper bound of `pivot` in `records`, searched forward from the previous
/// pivot's split. Pivots are sorted, so upper bounds never move backward.
fn upper_bound_positions_from<S, I, L>(
    positions: &[I],
    from: usize,
    pivot: I,
    text: &[S],
    lp: &L,
    max_ctx: usize,
    dispatch: LcpDispatch,
) -> usize
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
{
    let n = positions.len();
    let greater = |i: usize| -> bool {
        dispatch.suffix_cmp_with(text, lp, positions[i].to_usize(), pivot.to_usize(), max_ctx)
            == Ordering::Greater
    };

    if from >= n {
        return n;
    }
    if greater(from) {
        return from;
    }

    let mut lo = from;
    let mut step = 1usize;
    loop {
        let probe = from.saturating_add(step);
        if probe >= n {
            break;
        }
        if greater(probe) {
            let mut hi = probe;
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if greater(mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return hi;
        }
        lo = probe;
        step = step.saturating_mul(2);
    }

    let mut hi = n;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if greater(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Upper-bound binary search: returns the first index `i` such that the
/// suffix at `records[i].pos` is **strictly greater than** the suffix at
/// `pivot`.
fn upper_bound_by_pivot<S, I, L>(
    records: &[SaLcp<I>],
    pivot: I,
    text: &[S],
    lp: &L,
    max_ctx: usize,
    dispatch: LcpDispatch,
) -> usize
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
{
    let mut lo = 0;
    let mut hi = records.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match dispatch.suffix_cmp_with(
            text,
            lp,
            records[mid].pos.to_usize(),
            pivot.to_usize(),
            max_ctx,
        ) {
            Ordering::Greater => hi = mid,
            Ordering::Equal | Ordering::Less => lo = mid + 1,
        }
    }
    lo
}

/// Phase 4 + 5: parallel-merge partitions in bounded outer chunks, emitting
/// each chunk's results in lex order before starting the next.
///
/// Up to `4 × T` partitions are dispatched per outer chunk so workers can
/// steal around partition-size skew. With ordered emission, standalone callers
/// merge that chunk on a helper while the caller emits completed partitions in
/// order. Ordered calls entered from a Rayon worker divide the outer chunk into
/// sub-batches of at most `T` partitions and emit each sub-batch before merging
/// the next. Default emission collects the whole outer chunk before emitting
/// it. Active merges hold working arrays. Completed positions may wait
/// for emission. One outer chunk can include all records.
#[allow(clippy::too_many_arguments)]
fn phase4_merge_and_emit<S, I, L, B, E, F>(
    text: &[S],
    lp: &L,
    partition_buckets: &mut [B],
    max_ctx: usize,
    ordered_emit: bool,
    memo_config: Option<MemoConfig>,
    collect_memo_stats: bool,
    emit: &mut F,
    dispatch: LcpDispatch,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    F: FnMut(u64) -> Result<(), E>,
{
    let n_partitions = partition_buckets.len();
    if n_partitions == 0 {
        return Ok(());
    }
    // `chunk_size = 4 × num_threads` (not `= num_threads`): with one
    // partition per thread per chunk, rayon's `par_iter_mut` assigns
    // 1-to-1 with no opportunity to steal, and the chunk's wall is
    // set by its slowest partition. Sample-sort partition sizes vary
    // ~2× from random sampling, so the slow tail leaves ~half the
    // cores idle waiting (observed: 52% parallel efficiency on
    // GRCh38 / 32 t).
    //
    // A larger batch gives workers more tasks to steal. The batch limit
    // counts partitions. Their sizes determine how much memory they need.
    let chunk_size = rayon::current_num_threads().max(1) * 4;

    // Sum elapsed time across partitions. Parallel intervals can overlap,
    // so the totals can exceed phase 4 wall time.
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    let profile = std::env::var_os("CAPS_SA_PROFILE").is_some();
    let memo_profiled = profile && collect_memo_stats && memo_config.is_some();
    let load_us = AtomicU64::new(0);
    let merge_us = AtomicU64::new(0);
    let memo_stats = Mutex::new(MemoStats::default());
    let mut emit_secs: f64 = 0.0;

    let mut start = 0;
    while start < n_partitions {
        let end = (start + chunk_size).min(n_partitions);
        let chunk = &mut partition_buckets[start..end];
        if ordered_emit {
            phase4_merge_chunk_ordered_emit(
                text,
                lp,
                chunk,
                max_ctx,
                emit,
                dispatch,
                memo_config,
                &memo_stats,
                memo_profiled,
                profile,
                &load_us,
                &merge_us,
                &mut emit_secs,
            )?;
        } else {
            phase4_merge_chunk_collect_emit(
                text,
                lp,
                chunk,
                max_ctx,
                emit,
                dispatch,
                memo_config,
                &memo_stats,
                memo_profiled,
                profile,
                &load_us,
                &merge_us,
                &mut emit_secs,
            )?;
        }
        start = end;
    }
    if profile {
        profile_log(&format!(
            "phase4 breakdown (summed partition elapsed time): load {:.3}s merge {:.3}s; wall emit {:.3}s",
            load_us.load(AtomicOrdering::Relaxed) as f64 * 1e-6,
            merge_us.load(AtomicOrdering::Relaxed) as f64 * 1e-6,
            emit_secs,
        ));
        if let Some(config) = memo_config.filter(|_| memo_profiled) {
            let stats = *memo_stats.lock().expect("memo profile mutex poisoned");
            profile_log(&format!(
                "geometric memo probe={} min_lcp={} cap={} activate_entries={} tables={} active_tables={} table_bins=[{},{},{},{},{},{}] calls={} training_direct={} probe_resolved={} lookups={} direct_hits={} gap_hits={} gap_mismatches={} gap_caps={} misses={} inserts={} extensions={} cap_rejects={} final_entries={} max_entries={} unique_diagonals={} singleton_diagonals={} max_entries_per_diagonal={} lookup_steps={} insert_steps={} insert_shifts={} scanned_matches={} skipped_matches={} adaptive_activation={}",
                config.probe,
                config.min_lcp,
                config.capacity,
                config.activate_entries,
                stats.tables,
                stats.active_tables,
                stats.tables_0_15,
                stats.tables_16_31,
                stats.tables_32_63,
                stats.tables_64_127,
                stats.tables_128_255,
                stats.tables_256_plus,
                stats.calls,
                stats.cold_direct,
                stats.probe_resolved,
                stats.lookups,
                stats.direct_hits,
                stats.gap_hits,
                stats.gap_mismatches,
                stats.gap_caps,
                stats.misses,
                stats.inserts,
                stats.extensions,
                stats.capacity_rejects,
                stats.final_entries,
                stats.max_entries,
                stats.unique_diagonals,
                stats.singleton_diagonals,
                stats.max_entries_per_diagonal,
                stats.lookup_steps,
                stats.insert_steps,
                stats.insert_shifts,
                stats.scanned_matches,
                stats.skipped_matches,
                config.next_check < config.activate_entries,
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn phase4_merge_chunk_collect_emit<S, I, L, B, E, F>(
    text: &[S],
    lp: &L,
    chunk: &mut [B],
    max_ctx: usize,
    emit: &mut F,
    dispatch: LcpDispatch,
    memo_config: Option<MemoConfig>,
    memo_stats: &Mutex<MemoStats>,
    memo_profiled: bool,
    profile: bool,
    load_us: &std::sync::atomic::AtomicU64,
    merge_us: &std::sync::atomic::AtomicU64,
    emit_secs: &mut f64,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    F: FnMut(u64) -> Result<(), E>,
{
    // Default fast path: let rayon merge the whole chunk with minimal
    // coordination, then emit the collected partition results in order.
    let merged: Vec<Vec<I>> = chunk
        .par_iter_mut()
        .map(|bucket| -> io::Result<Vec<I>> {
            merge_one_partition(
                text,
                lp,
                bucket,
                max_ctx,
                dispatch,
                memo_config,
                memo_stats,
                memo_profiled,
                profile,
                load_us,
                merge_us,
            )
        })
        .collect::<Result<Vec<_>, io::Error>>()?;

    let t = Instant::now();
    for positions in merged {
        for pos in positions {
            emit(pos.to_usize() as u64).map_err(BuildError::Emit)?;
        }
    }
    if profile {
        *emit_secs += t.elapsed().as_secs_f64();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn phase4_merge_chunk_ordered_emit<S, I, L, B, E, F>(
    text: &[S],
    lp: &L,
    chunk: &mut [B],
    max_ctx: usize,
    emit: &mut F,
    dispatch: LcpDispatch,
    memo_config: Option<MemoConfig>,
    memo_stats: &Mutex<MemoStats>,
    memo_profiled: bool,
    profile: bool,
    load_us: &std::sync::atomic::AtomicU64,
    merge_us: &std::sync::atomic::AtomicU64,
    emit_secs: &mut f64,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    F: FnMut(u64) -> Result<(), E>,
{
    if rayon::current_thread_index().is_some() {
        return phase4_merge_chunk_ordered_emit_on_caller_pool(
            text,
            lp,
            chunk,
            max_ctx,
            emit,
            dispatch,
            memo_config,
            memo_stats,
            memo_profiled,
            profile,
            load_us,
            merge_us,
            emit_secs,
        );
    }

    phase4_merge_chunk_ordered_emit_with_helper(
        text,
        lp,
        chunk,
        max_ctx,
        emit,
        dispatch,
        memo_config,
        memo_stats,
        memo_profiled,
        profile,
        load_us,
        merge_us,
        emit_secs,
    )
}

#[allow(clippy::too_many_arguments)]
fn phase4_merge_chunk_ordered_emit_on_caller_pool<S, I, L, B, E, F>(
    text: &[S],
    lp: &L,
    chunk: &mut [B],
    max_ctx: usize,
    emit: &mut F,
    dispatch: LcpDispatch,
    memo_config: Option<MemoConfig>,
    memo_stats: &Mutex<MemoStats>,
    memo_profiled: bool,
    profile: bool,
    load_us: &std::sync::atomic::AtomicU64,
    merge_us: &std::sync::atomic::AtomicU64,
    emit_secs: &mut f64,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    F: FnMut(u64) -> Result<(), E>,
{
    let batch_size = rayon::current_num_threads().max(1);
    let mut emit_err: Option<E> = None;

    for batch in chunk.chunks_mut(batch_size) {
        let merged: Vec<Vec<I>> = batch
            .par_iter_mut()
            .map(|bucket| -> io::Result<Vec<I>> {
                merge_one_partition(
                    text,
                    lp,
                    bucket,
                    max_ctx,
                    dispatch,
                    memo_config,
                    memo_stats,
                    memo_profiled,
                    profile,
                    load_us,
                    merge_us,
                )
            })
            .collect::<Result<Vec<_>, io::Error>>()?;

        if emit_err.is_none() {
            let t = Instant::now();
            'emit_batch: for positions in merged {
                for pos in positions {
                    if let Err(err) = emit(pos.to_usize() as u64) {
                        emit_err = Some(err);
                        break 'emit_batch;
                    }
                }
            }
            if profile {
                *emit_secs += t.elapsed().as_secs_f64();
            }
        }
    }

    if let Some(err) = emit_err {
        return Err(BuildError::Emit(err));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn phase4_merge_chunk_ordered_emit_with_helper<S, I, L, B, E, F>(
    text: &[S],
    lp: &L,
    chunk: &mut [B],
    max_ctx: usize,
    emit: &mut F,
    dispatch: LcpDispatch,
    memo_config: Option<MemoConfig>,
    memo_stats: &Mutex<MemoStats>,
    memo_profiled: bool,
    profile: bool,
    load_us: &std::sync::atomic::AtomicU64,
    merge_us: &std::sync::atomic::AtomicU64,
    emit_secs: &mut f64,
) -> Result<(), BuildError<E>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I> + Send,
    F: FnMut(u64) -> Result<(), E>,
{
    let n_jobs = chunk.len();
    if n_jobs == 0 {
        return Ok(());
    }
    let mut pending = std::collections::BTreeMap::<usize, Vec<I>>::new();
    let mut next_to_emit = 0usize;
    let mut received = 0usize;
    let mut io_err: Option<io::Error> = None;
    let mut emit_err: Option<E> = None;

    std::thread::scope(|thread_scope| {
        // Every job attempts to publish at most once. Capacity for the entire
        // finite outer chunk lets every successful result publish without
        // waiting behind an output callback that has re-entered Rayon. The
        // total number of completed partition results remains bounded by
        // `n_jobs` whether a result is in this channel, in `pending`, or being
        // emitted.
        let (tx, rx) = ordered_result_channel::<(usize, io::Result<Vec<I>>)>(n_jobs);
        let worker = thread_scope.spawn(|| {
            let _ = chunk.par_iter_mut().enumerate().try_for_each_with(
                tx,
                |tx, (local_idx, bucket)| {
                    let result = merge_one_partition(
                        text,
                        lp,
                        bucket,
                        max_ctx,
                        dispatch,
                        memo_config,
                        memo_stats,
                        memo_profiled,
                        profile,
                        load_us,
                        merge_us,
                    );
                    tx.send((local_idx, result)).map_err(|_| ())
                },
            );
        });

        // The receiver is owned by the scope body. If `emit` panics, it is
        // dropped before `thread::scope` joins the helper, so producer sends
        // observe disconnection instead of waiting for an undrained receiver.
        while received < n_jobs {
            let Ok((local_idx, result)) = rx.recv() else {
                break;
            };
            received += 1;
            match result {
                Ok(positions) => {
                    if io_err.is_none() && emit_err.is_none() {
                        pending.insert(local_idx, positions);
                    }
                }
                Err(err) => {
                    if io_err.is_none() {
                        io_err = Some(err);
                    }
                    pending.clear();
                }
            }

            if io_err.is_none() && emit_err.is_none() {
                while let Some(positions) = pending.remove(&next_to_emit) {
                    let t = Instant::now();
                    for pos in positions {
                        // Widen back to the public `u64` emit contract.
                        if let Err(err) = emit(pos.to_usize() as u64) {
                            emit_err = Some(err);
                            break;
                        }
                    }
                    if profile {
                        *emit_secs += t.elapsed().as_secs_f64();
                    }
                    next_to_emit += 1;
                    if emit_err.is_some() {
                        pending.clear();
                        break;
                    }
                }
            }
        }
        if let Err(payload) = worker.join() {
            std::panic::resume_unwind(payload);
        }
        assert_eq!(
            received, n_jobs,
            "phase4 worker channel closed before all partitions completed"
        );
    });

    if let Some(err) = io_err {
        return Err(BuildError::Io(err));
    }
    if let Some(err) = emit_err {
        return Err(BuildError::Emit(err));
    }
    Ok(())
}

fn ordered_result_channel<T>(
    n_jobs: usize,
) -> (std::sync::mpsc::SyncSender<T>, std::sync::mpsc::Receiver<T>) {
    debug_assert!(n_jobs > 0);
    std::sync::mpsc::sync_channel(n_jobs)
}

#[allow(clippy::too_many_arguments)]
fn merge_one_partition<S, I, L, B>(
    text: &[S],
    lp: &L,
    bucket: &mut B,
    max_ctx: usize,
    dispatch: LcpDispatch,
    memo_config: Option<MemoConfig>,
    memo_stats: &Mutex<MemoStats>,
    memo_profiled: bool,
    profile: bool,
    load_us: &std::sync::atomic::AtomicU64,
    merge_us: &std::sync::atomic::AtomicU64,
) -> io::Result<Vec<I>>
where
    S: Symbol,
    I: Index,
    L: LimitProvider,
    SaLcp<I>: BucketRecord,
    B: SaLcpBucketStore<I>,
{
    use std::sync::atomic::Ordering as AtomicOrdering;

    if bucket.total_records() == 0 {
        return Ok(Vec::new());
    }
    let t = Instant::now();
    let (positions, lcps) = bucket.load_all_soa()?;
    let boundaries: Vec<usize> = bucket.boundaries().to_vec();
    if profile {
        load_us.fetch_add(t.elapsed().as_micros() as u64, AtomicOrdering::Relaxed);
    }

    let t = Instant::now();
    let workspace = CascadeWorkspace::<I>::from_soa(positions, lcps);
    let result = if let Some(config) = memo_config {
        let mut memo = GeometricMemo::new(config);
        let result = if memo_profiled {
            workspace.cascade_merge_memoized_profiled(
                text,
                lp,
                &boundaries,
                max_ctx,
                dispatch,
                &mut memo,
            )
        } else {
            workspace.cascade_merge_memoized(text, lp, &boundaries, max_ctx, dispatch, &mut memo)
        };
        if memo_profiled {
            memo_stats
                .lock()
                .expect("memo profile mutex poisoned")
                .add_assign(memo.finish());
        }
        result
    } else {
        workspace.cascade_merge(text, lp, &boundaries, max_ctx, dispatch)
    };
    if profile {
        merge_us.fetch_add(t.elapsed().as_micros() as u64, AtomicOrdering::Relaxed);
    }
    Ok(result)
}

/// Workspace for one partition. Each side holds one position array and
/// one LCP array sized to this partition. Merge levels alternate sides.
struct CascadeWorkspace<I> {
    a_sa: Vec<I>,
    a_lcp: Vec<I>,
    b_sa: Vec<I>,
    b_lcp: Vec<I>,
}

impl<I: Index> CascadeWorkspace<I> {
    fn from_soa(a_sa: Vec<I>, a_lcp: Vec<I>) -> Self {
        assert_eq!(a_sa.len(), a_lcp.len());
        let n = a_sa.len();
        Self {
            a_sa,
            a_lcp,
            b_sa: vec![I::zero(); n],
            b_lcp: vec![I::zero(); n],
        }
    }

    /// Cascade 2-way LCP-enhanced merges across the sub-subarrays of one
    /// partition (delimited by `boundaries`) until a single sorted run
    /// remains. **Consumes the workspace** and returns the result side
    /// as a `Vec<I>`; the other three buffers (`a_lcp`, the opposing
    /// `*_sa`, the opposing `*_lcp`) drop immediately. This shape lets
    /// the caller skip the per-partition `to_vec()` round-trip that
    /// would otherwise sit briefly alongside all four workspace buffers
    /// at peak.
    fn cascade_merge<S, L>(
        self,
        text: &[S],
        lp: &L,
        boundaries: &[usize],
        max_ctx: usize,
        dispatch: LcpDispatch,
    ) -> Vec<I>
    where
        S: Symbol,
        L: LimitProvider,
    {
        self.cascade_merge_impl(text, lp, boundaries, max_ctx, dispatch, None, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn cascade_merge_memoized<S, L>(
        self,
        text: &[S],
        lp: &L,
        boundaries: &[usize],
        max_ctx: usize,
        dispatch: LcpDispatch,
        memo: &mut GeometricMemo,
    ) -> Vec<I>
    where
        S: Symbol,
        L: LimitProvider,
    {
        self.cascade_merge_impl(text, lp, boundaries, max_ctx, dispatch, Some(memo), false)
    }

    #[allow(clippy::too_many_arguments)]
    fn cascade_merge_memoized_profiled<S, L>(
        self,
        text: &[S],
        lp: &L,
        boundaries: &[usize],
        max_ctx: usize,
        dispatch: LcpDispatch,
        memo: &mut GeometricMemo,
    ) -> Vec<I>
    where
        S: Symbol,
        L: LimitProvider,
    {
        self.cascade_merge_impl(text, lp, boundaries, max_ctx, dispatch, Some(memo), true)
    }

    #[allow(clippy::too_many_arguments)]
    fn cascade_merge_impl<S, L>(
        mut self,
        text: &[S],
        lp: &L,
        boundaries: &[usize],
        max_ctx: usize,
        dispatch: LcpDispatch,
        mut memo: Option<&mut GeometricMemo>,
        memo_profiled: bool,
    ) -> Vec<I>
    where
        S: Symbol,
        L: LimitProvider,
    {
        let n = self.a_sa.len();
        if n == 0 {
            return Vec::new();
        }

        // Side A was decoded directly from the bucket in SOA form. Collect the
        // lengths of the non-empty sub-subarrays.
        let mut run_lens: Vec<usize> = boundaries
            .windows(2)
            .filter_map(|w| {
                let l = w[1] - w[0];
                if l > 0 { Some(l) } else { None }
            })
            .collect();
        let mut src_is_a = true;
        while run_lens.len() > 1 {
            run_lens = self.merge_one_level(
                src_is_a,
                &run_lens,
                text,
                lp,
                max_ctx,
                dispatch,
                memo.as_deref_mut(),
                memo_profiled,
            );
            src_is_a = !src_is_a;
        }

        // Take ownership of the buffer holding the result, truncate to
        // the actual record count, drop the other three buffers with
        // `self` going out of scope.
        let mut result = if src_is_a { self.a_sa } else { self.b_sa };
        result.truncate(n);
        result
    }

    /// Pair the runs in `run_lens` (last odd one passes through unchanged),
    /// running each pair through the LCP-enhanced 2-way merge from the
    /// `src_is_a`-selected buffer side into the other. Returns the new
    /// run-length list (each entry is the sum of the two it replaced, or
    /// the carry-over for an odd tail).
    #[allow(clippy::too_many_arguments)]
    fn merge_one_level<S, L>(
        &mut self,
        src_is_a: bool,
        run_lens: &[usize],
        text: &[S],
        lp: &L,
        max_ctx: usize,
        dispatch: LcpDispatch,
        mut memo: Option<&mut GeometricMemo>,
        memo_profiled: bool,
    ) -> Vec<usize>
    where
        S: Symbol,
        L: LimitProvider,
    {
        // Destructure self so the borrow checker can see the two sides as
        // disjoint locals — we borrow one immutably and the other mutably.
        let Self {
            a_sa,
            a_lcp,
            b_sa,
            b_lcp,
        } = self;
        let (src_sa, src_lcp, dst_sa, dst_lcp) = if src_is_a {
            (
                a_sa.as_slice(),
                a_lcp.as_slice(),
                b_sa.as_mut_slice(),
                b_lcp.as_mut_slice(),
            )
        } else {
            (
                b_sa.as_slice(),
                b_lcp.as_slice(),
                a_sa.as_mut_slice(),
                a_lcp.as_mut_slice(),
            )
        };

        let mut new_lens = Vec::with_capacity(run_lens.len().div_ceil(2));
        let mut src_off = 0usize;
        let mut dst_off = 0usize;
        let mut i = 0;
        while i < run_lens.len() {
            let l1 = run_lens[i];
            if i + 1 < run_lens.len() {
                let l2 = run_lens[i + 1];
                let x_end = src_off + l1;
                let xy_end = x_end + l2;
                let dst_end = dst_off + l1 + l2;
                if let Some(memo) = memo.as_deref_mut() {
                    let active = memo.active_for_merge();
                    if active && memo_profiled {
                        sample_sort::merge_memoized_profiled(
                            text,
                            lp,
                            &src_sa[src_off..x_end],
                            &src_sa[x_end..xy_end],
                            &src_lcp[src_off..x_end],
                            &src_lcp[x_end..xy_end],
                            &mut dst_sa[dst_off..dst_end],
                            &mut dst_lcp[dst_off..dst_end],
                            max_ctx,
                            dispatch,
                            memo,
                        );
                    } else if active {
                        sample_sort::merge_memoized(
                            text,
                            lp,
                            &src_sa[src_off..x_end],
                            &src_sa[x_end..xy_end],
                            &src_lcp[src_off..x_end],
                            &src_lcp[x_end..xy_end],
                            &mut dst_sa[dst_off..dst_end],
                            &mut dst_lcp[dst_off..dst_end],
                            max_ctx,
                            dispatch,
                            memo,
                        );
                    } else if memo_profiled {
                        sample_sort::merge_memoized_training_profiled(
                            text,
                            lp,
                            &src_sa[src_off..x_end],
                            &src_sa[x_end..xy_end],
                            &src_lcp[src_off..x_end],
                            &src_lcp[x_end..xy_end],
                            &mut dst_sa[dst_off..dst_end],
                            &mut dst_lcp[dst_off..dst_end],
                            max_ctx,
                            dispatch,
                            memo,
                        );
                    } else {
                        sample_sort::merge_memoized_training(
                            text,
                            lp,
                            &src_sa[src_off..x_end],
                            &src_sa[x_end..xy_end],
                            &src_lcp[src_off..x_end],
                            &src_lcp[x_end..xy_end],
                            &mut dst_sa[dst_off..dst_end],
                            &mut dst_lcp[dst_off..dst_end],
                            max_ctx,
                            dispatch,
                            memo,
                        );
                    }
                } else {
                    sample_sort::merge(
                        text,
                        lp,
                        &src_sa[src_off..x_end],
                        &src_sa[x_end..xy_end],
                        &src_lcp[src_off..x_end],
                        &src_lcp[x_end..xy_end],
                        &mut dst_sa[dst_off..dst_end],
                        &mut dst_lcp[dst_off..dst_end],
                        max_ctx,
                        dispatch,
                    );
                }
                new_lens.push(l1 + l2);
                src_off = xy_end;
                dst_off = dst_end;
                i += 2;
            } else {
                // Odd run carries over unchanged.
                let end = dst_off + l1;
                dst_sa[dst_off..end].copy_from_slice(&src_sa[src_off..src_off + l1]);
                dst_lcp[dst_off..end].copy_from_slice(&src_lcp[src_off..src_off + l1]);
                new_lens.push(l1);
                src_off += l1;
                dst_off = end;
                i += 1;
            }
        }
        new_lens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_in_memory;
    use crate::pack::tests::repeated_chunk;
    use std::process::Command;
    use tempfile::tempdir;

    thread_local! {
        pub(super) static PACKED_USED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub(super) static PACKED_REUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub(super) static UNPACKED_REUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn external_packed_policy_reuses_intervals() {
        // One task on a private worker isolates the observation from parallel tests.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let text = repeated_chunk();
            let mut expected: Vec<u64> = (0..text.len() as u64).collect();
            expected.sort_unstable_by_key(|&p| &text[p as usize..]);
            let dir = tempdir().unwrap();
            let opts = ExtMemOpts::default()
                .work_dir(dir.path())
                .subproblem_count(1);
            for (enabled, phase4) in [(false, false), (false, true), (true, false), (true, true)] {
                let mut opts = opts.clone().phase1_memoization(enabled);
                if !phase4 {
                    opts = opts.lcp_memoization(LcpMemoizationPolicy::Disabled);
                }
                PACKED_REUSED.set(false);
                let mut got = Vec::new();
                build_ext_mem(&text, &opts, |pos| {
                    got.push(pos);
                    Ok(())
                })
                .unwrap();
                assert_eq!(got, expected);
                assert_eq!(
                    PACKED_REUSED.get(),
                    enabled && phase4,
                    "packed phase-1 reuse"
                );
                PACKED_REUSED.set(false);
                got.clear();
                build_ext_mem_for_filter(
                    &text,
                    |p| p % 2 == 0,
                    &opts,
                    |pos| {
                        got.push(pos);
                        Ok(())
                    },
                )
                .unwrap();
                let filtered: Vec<_> = expected.iter().copied().filter(|p| p % 2 == 0).collect();
                assert_eq!(got, filtered);
                assert_eq!(
                    PACKED_REUSED.get(),
                    enabled && phase4,
                    "filtered phase-1 reuse"
                );
                PACKED_REUSED.set(false);
                got.clear();
                let positions = (0..text.len()).step_by(2).rev().map(|p| p as u64).collect();
                build_ext_mem_for_positions(&text, positions, &opts, |pos| {
                    got.push(pos);
                    Ok(())
                })
                .unwrap();
                assert_eq!(got, filtered);
                assert_eq!(
                    PACKED_REUSED.get(),
                    enabled && phase4,
                    "subset phase-1 reuse"
                );
            }
        });
    }

    #[test]
    fn external_phase1_reuse_requires_task_local_sort() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let dir = tempdir().unwrap();
        let mut text = repeated_chunk();
        // Two equal chunks so each eligible worker can learn a long interval.
        text.extend_from_within(..);

        use PackedPrefixSeedPolicy::{DenseAlphabetOnly, Disabled, Remap};
        for (seed, cap, gapped, packed) in [
            (Disabled, usize::MAX, false, false),
            (DenseAlphabetOnly, usize::MAX, false, true),
            (DenseAlphabetOnly, usize::MAX, true, false),
            (DenseAlphabetOnly, 2048, false, false),
            (
                Remap {
                    max_extra_bytes: text.len(),
                },
                usize::MAX,
                true,
                true,
            ),
        ] {
            let input: Vec<u8> = text
                .iter()
                .map(|&x| if gapped { b"ACGT"[x as usize] } else { x })
                .collect();
            // PlainText breaks ties at the context cap by remaining suffix length.
            let mut expected: Vec<u64> = (0..input.len() as u64).collect();
            expected.sort_unstable_by_key(|&p| {
                let suffix = &input[p as usize..];
                (&suffix[..suffix.len().min(cap)], suffix.len())
            });
            for parts in [1, 2] {
                for enabled in [false, true] {
                    let opts = ExtMemOpts::default()
                        .work_dir(dir.path())
                        .subproblem_count(parts)
                        .max_context(cap)
                        .packed_prefix_seed(seed)
                        .lcp_memoization(LcpMemoizationPolicy::geometric())
                        .phase1_memoization(enabled);
                    let mut got = Vec::new();
                    pool.install(|| {
                        build_ext_mem(&input, &opts, |p| {
                            got.push(p);
                            Ok(())
                        })
                        .unwrap();
                    });
                    // Read and reset the flags on every private worker.
                    let flags = pool.broadcast(|_| {
                        (
                            PACKED_USED.replace(false),
                            PACKED_REUSED.replace(false),
                            UNPACKED_REUSED.replace(false),
                        )
                    });
                    assert_eq!(flags.iter().any(|f| f.0), packed);
                    let reused = (flags.iter().any(|f| f.1), flags.iter().any(|f| f.2));
                    let eligible = enabled && parts >= pool.current_num_threads();
                    assert_eq!(got, expected);
                    assert_eq!(
                        reused,
                        (eligible && packed, eligible && !packed),
                        "{seed:?} cap={cap} gapped={gapped} parts={parts} enabled={enabled}"
                    );
                }
            }
        }
    }

    // Configure only child processes. A test mutex cannot protect unrelated
    // readers of the process environment on Unix.
    fn check_env_cases(
        test: &str,
        count: usize,
        configure: impl Fn(&mut Command, usize),
        verify: impl Fn(ExtMemOpts, usize),
    ) {
        const CASE: &str = "CAPS_SA_TEST_ENV_CASE";
        if let Ok(id) = std::env::var(CASE) {
            let (name, index) = id.split_once(':').unwrap();
            assert_eq!(name, test);
            let case = index.parse().unwrap();
            assert!(case < count);
            verify(ExtMemOpts::from_env(), case);
            println!("passed {id}");
            return;
        }
        for case in 0..count {
            let mut child = Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", &format!("ext_mem::tests::{test}"), "--nocapture"]);
            for key in [
                "CAPS_SA_PACKED_PREFIX_SEED",
                "CAPS_SA_PACKED_PREFIX_REMAP_BYTES",
                "CAPS_SA_PHASE1_MEMO",
                "CAPS_SA_GEOMETRIC_MEMO",
                "CAPS_SA_MEMO_PROBE",
                "CAPS_SA_MEMO_MIN_LCP",
                "CAPS_SA_MEMO_ACTIVATE_ENTRIES",
                "CAPS_SA_MEMO_CAPACITY",
                "CAPS_SA_MEMO_STATS",
            ] {
                child.env_remove(key);
            }
            let id = format!("{test}:{case}");
            child.env(CASE, &id);
            configure(&mut child, case);
            let output = child.output().unwrap();
            // The test harness also exits successfully when no test matched.
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains(&format!("passed {id}")),
                "{test} case {case}: {output:?}"
            );
        }
    }

    fn ext_mem_sa(text: &[u8], p: usize) -> Vec<u64> {
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts {
            subproblem_count: p,
            physical_file_count: 1,
            work_dir: dir.path().to_path_buf(),
            ..ExtMemOpts::default()
        };
        let mut out: Vec<u64> = Vec::with_capacity(text.len());
        build_ext_mem(text, &opts, |pos| {
            out.push(pos);
            Ok(())
        })
        .unwrap();
        out
    }

    fn ext_mem_sa_with_policy(
        text: &[u8],
        p: usize,
        lcp_memoization: LcpMemoizationPolicy,
    ) -> Vec<u64> {
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts {
            subproblem_count: p,
            physical_file_count: 1,
            work_dir: dir.path().to_path_buf(),
            lcp_memoization,
            ..ExtMemOpts::default()
        };
        let mut out = Vec::with_capacity(text.len());
        build_ext_mem(text, &opts, |pos| {
            out.push(pos);
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn wgs_defaults_to_dense_packing_and_both_memoization_phases() {
        let opts = ExtMemOpts::default();
        assert_eq!(
            opts.packed_prefix_seed,
            PackedPrefixSeedPolicy::DenseAlphabetOnly
        );
        assert_eq!(PackedPrefixSeedPolicy::default(), opts.packed_prefix_seed);
        assert!(opts.phase1_memoization);
        assert_eq!(opts.lcp_memoization, LcpMemoizationPolicy::geometric());
        assert_eq!(LcpMemoizationPolicy::default(), opts.lcp_memoization);
        let work = ExtMemOpts::with_work_dir(".");
        assert_eq!(work.packed_prefix_seed, opts.packed_prefix_seed);
        assert!(work.phase1_memoization);
        assert_eq!(work.lcp_memoization, opts.lcp_memoization);
        assert!(!opts.collect_lcp_memoization_stats);

        let config = GeometricMemoizationConfig::default();
        assert_eq!(config.probe_symbols(), 256);
        assert_eq!(config.min_lcp_symbols(), 1_024);
        assert_eq!(config.activate_after_entries(), 64);
        assert_eq!(config.max_entries_per_partition(), 4_096);
        assert_eq!(
            LcpMemoizationPolicy::geometric(),
            LcpMemoizationPolicy::Geometric(config)
        );
    }

    #[test]
    fn packed_seed_policy_matches_direct_external_output() {
        let dense: Vec<u8> = (0..4096).map(|i| ((i * 17 + i / 13) % 6) as u8).collect();
        let gapped: Vec<u8> = dense.iter().map(|&b| b.saturating_mul(17)).collect();
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts::default()
            .subproblem_count(17)
            .physical_file_count(1)
            .work_dir(dir.path());
        let direct = opts
            .clone()
            .packed_prefix_seed(PackedPrefixSeedPolicy::Disabled);
        let sort = |text: &[u8], opts: &ExtMemOpts| {
            let mut out = Vec::with_capacity(text.len());
            build_ext_mem(text, opts, |pos| {
                out.push(pos);
                Ok(())
            })
            .unwrap();
            out
        };
        assert_eq!(sort(&dense, &opts), sort(&dense, &direct));
        let expected = sort(&gapped, &direct);
        assert_eq!(sort(&gapped, &opts), expected);
        let remap = opts.packed_prefix_seed(PackedPrefixSeedPolicy::remap(gapped.len()));
        assert_eq!(sort(&gapped, &remap), expected);
    }

    #[test]
    fn packed_seed_eligibility_precedes_provider_query() {
        struct UnexpectedRank(usize);
        impl LimitProvider for UnexpectedRank {
            fn lim_at(&self, p: usize) -> usize {
                self.0 - p
            }

            fn boundary_rank(&self) -> Option<BoundaryRank> {
                panic!("ineligible seed must not query boundary_rank")
            }
        }

        let text = [0u8, 1, 2, 3];
        let lp = UnexpectedRank(text.len());
        let enabled = ExtMemOpts::default();
        let disabled = enabled
            .clone()
            .packed_prefix_seed(PackedPrefixSeedPolicy::Disabled);
        assert!(packed_prefix_seed_params(&text, &lp, &disabled).is_none());

        let finite = enabled.clone().max_context(3);
        assert!(packed_prefix_seed_params(&text, &lp, &finite).is_none());

        let signed = [0i8, 1, 2, 3];
        assert!(packed_prefix_seed_params(&signed, &lp, &enabled).is_none());

        #[cfg(target_pointer_width = "64")]
        {
            // Exercise the eligibility check without allocating a 4 GiB text.
            let bounded = subset_opts(1usize << 32, &enabled);
            assert!(packed_prefix_seed_params(&text, &lp, &bounded).is_none());
            assert!(
                packed_prefix_seed_params(&text, &PlainText::new(text.len()), &enabled).is_some()
            );
        }

        struct NoRank(usize);
        impl LimitProvider for NoRank {
            fn lim_at(&self, p: usize) -> usize {
                self.0 - p
            }
        }
        assert!(packed_prefix_seed_params(&text, &NoRank(text.len()), &enabled).is_none());
    }

    #[test]
    fn from_env_parses_packed_seed_policy() {
        check_env_cases(
            "from_env_parses_packed_seed_policy",
            5,
            |child, case| {
                let (seed, budget) = [
                    ("true", None),
                    ("true", Some("12345")),
                    ("off", Some("0")),
                    ("off", None),
                    ("invalid", None),
                ][case];
                child.env("CAPS_SA_PACKED_PREFIX_SEED", seed);
                if let Some(budget) = budget {
                    child.env("CAPS_SA_PACKED_PREFIX_REMAP_BYTES", budget);
                }
            },
            |opts, case| {
                let expected = match case {
                    1 => PackedPrefixSeedPolicy::remap(12_345),
                    2 => PackedPrefixSeedPolicy::remap(0),
                    3 => PackedPrefixSeedPolicy::Disabled,
                    _ => PackedPrefixSeedPolicy::DenseAlphabetOnly,
                };
                assert_eq!(opts.packed_prefix_seed, expected);
            },
        );
    }

    #[test]
    fn phase4_reuses_long_interval_at_next_merge() {
        // The first pair proves A^n C < A^n G. The second pair starts one
        // symbol later on the same diagonal, before a second entry exists.
        fn check<I: Index>(profiled: bool) {
            let n = 1 << 20;
            let offset = n + 1;
            let mut text = vec![b'A'; 2 * offset];
            text[n] = b'C';
            text[offset + n] = b'G';
            let default = GeometricMemoizationConfig::default();
            let fixed = default.with_activate_after_entries(NonZeroUsize::new(64).unwrap());
            let small = default.with_max_entries_per_partition(NonZeroUsize::new(63).unwrap());
            let exact = default.with_max_entries_per_partition(NonZeroUsize::new(64).unwrap());
            for (config, early) in [
                (fixed, false),
                (small, false),
                (exact, true),
                (default, true),
            ] {
                let mut memo = GeometricMemo::new(config.into());
                let positions = [0, offset, 1, offset + 1].map(I::from_usize);
                let workspace = CascadeWorkspace::from_soa(positions.to_vec(), vec![I::zero(); 4]);
                let result = workspace.cascade_merge_impl(
                    &text,
                    &PlainText::new(text.len()),
                    &[0, 1, 2, 3, 4],
                    usize::MAX,
                    LcpDispatch::detect(),
                    Some(&mut memo),
                    profiled,
                );
                assert_eq!(result, [0, offset, 1, offset + 1].map(I::from_usize));
                assert_eq!(memo.is_active(), early);
                let stats = memo.finish();
                assert_eq!(stats.skipped_matches > 0, early);
                if profiled {
                    assert_eq!(stats.direct_hits > 0, early);
                }
            }
        }
        check::<u32>(true);
        check::<u64>(false);
    }

    #[test]
    fn geometric_policy_matches_direct_output() {
        let mut text = Vec::new();
        for i in 0..600 {
            text.extend_from_slice(b"ACGTACGTACGTACGTACGTACGTACGT");
            text.push((i % 5) as u8);
        }
        text.push(200);

        let direct = ext_mem_sa_with_policy(&text, 16, LcpMemoizationPolicy::Disabled);
        let config = GeometricMemoizationConfig::default()
            .with_probe_symbols(NonZeroUsize::new(8).unwrap())
            .with_min_lcp_symbols(NonZeroUsize::new(16).unwrap())
            .with_activate_after_entries(NonZeroUsize::new(1).unwrap())
            .with_max_entries_per_partition(NonZeroUsize::new(128).unwrap());
        let memoized = ext_mem_sa_with_policy(&text, 16, LcpMemoizationPolicy::Geometric(config));
        assert_eq!(memoized, direct);
    }

    #[test]
    fn phase1_switch_does_not_change_packing_or_phase4() {
        check_env_cases(
            "phase1_switch_does_not_change_packing_or_phase4",
            8,
            |child, bits| {
                let keys = [
                    "CAPS_SA_PHASE1_MEMO",
                    "CAPS_SA_GEOMETRIC_MEMO",
                    "CAPS_SA_PACKED_PREFIX_SEED",
                ];
                for (i, key) in keys.iter().enumerate() {
                    child.env(key, if bits & (1 << i) != 0 { "1" } else { "0" });
                }
            },
            |opts, bits| {
                assert_eq!(opts.phase1_memoization, bits & 1 != 0);
                assert_eq!(
                    opts.lcp_memoization != LcpMemoizationPolicy::Disabled,
                    bits & 2 != 0
                );
                assert_eq!(
                    opts.packed_prefix_seed != PackedPrefixSeedPolicy::Disabled,
                    bits & 4 != 0
                );
            },
        );
    }

    #[test]
    fn from_env_preserves_wgs_defaults_and_honors_opt_outs() {
        check_env_cases(
            "from_env_preserves_wgs_defaults_and_honors_opt_outs",
            5,
            |child, case| match case {
                0 => {}
                1 => {
                    child.env("CAPS_SA_PHASE1_MEMO", "off");
                }
                2 => {
                    child.env("CAPS_SA_GEOMETRIC_MEMO", "false");
                }
                3 => {
                    child.env("CAPS_SA_GEOMETRIC_MEMO", "invalid");
                    child.env("CAPS_SA_PHASE1_MEMO", "invalid");
                }
                _ => {
                    child.env("CAPS_SA_MEMO_PROBE", "32");
                }
            },
            |opts, case| {
                assert_eq!(opts.phase1_memoization, case != 1);
                let expected = match case {
                    2 => LcpMemoizationPolicy::Disabled,
                    4 => GeometricMemoizationConfig::default()
                        .with_probe_symbols(NonZeroUsize::new(32).unwrap())
                        .into(),
                    _ => LcpMemoizationPolicy::geometric(),
                };
                assert_eq!(opts.lcp_memoization, expected);
                assert_eq!(
                    opts.packed_prefix_seed,
                    PackedPrefixSeedPolicy::DenseAlphabetOnly
                );
            },
        );
    }

    #[test]
    fn from_env_parses_memoization_policy_and_rejects_zero_values() {
        check_env_cases(
            "from_env_parses_memoization_policy_and_rejects_zero_values",
            2,
            |child, case| {
                child.env("CAPS_SA_GEOMETRIC_MEMO", "true");
                child.env("CAPS_SA_MEMO_STATS", "yes");
                for (key, value) in [
                    ("CAPS_SA_MEMO_PROBE", "32"),
                    ("CAPS_SA_MEMO_MIN_LCP", "256"),
                    ("CAPS_SA_MEMO_ACTIVATE_ENTRIES", "8"),
                    ("CAPS_SA_MEMO_CAPACITY", "512"),
                ] {
                    child.env(key, if case == 0 { value } else { "0" });
                }
            },
            |opts, case| {
                let LcpMemoizationPolicy::Geometric(config) = opts.lcp_memoization else {
                    panic!("environment should enable geometric memoization");
                };
                assert!(opts.collect_lcp_memoization_stats);
                if case == 0 {
                    assert_eq!(config.probe_symbols(), 32);
                    assert_eq!(config.min_lcp_symbols(), 256);
                    assert_eq!(config.activate_after_entries(), 8);
                    assert_eq!(config.max_entries_per_partition(), 512);
                } else {
                    assert_eq!(config, GeometricMemoizationConfig::default());
                }
            },
        );
    }

    fn assert_matches_in_memory(text: &[u8], p: usize) {
        let want: Vec<u32> = build_in_memory(text);
        let want64: Vec<u64> = want.iter().map(|&x| x as u64).collect();
        let got = ext_mem_sa(text, p);
        assert_eq!(got, want64, "mismatch on text {text:?} with p={p}");
    }

    #[test]
    fn dispatch_checks_the_last_position() {
        assert!(positions_fit_u32(0));
        assert!(positions_fit_u32(u32::MAX as usize));
        #[cfg(target_pointer_width = "64")]
        {
            let n = 1usize << 32;
            assert!(positions_fit_u32(n));
            assert!(!positions_fit_u32(n + 1));
        }
    }

    #[test]
    fn ext_mem_empty() {
        let got = ext_mem_sa(b"", 4);
        assert!(got.is_empty());
    }

    #[test]
    fn physical_file_count_is_capped_at_partition_count() {
        let large = NonZeroUsize::new(usize::MAX);
        let small = NonZeroUsize::new(1);
        assert_eq!(effective_physical_file_count(usize::MAX, None, 1), 1);
        assert_eq!(effective_physical_file_count(1, large, 3), 3);
        assert_eq!(effective_physical_file_count(4, small, 3), 1);
        assert_eq!(effective_physical_file_count(2, None, 4), 2);
        assert_eq!(effective_physical_file_count(0, None, 1), 1);
    }

    #[test]
    fn ext_mem_single_partition() {
        assert_matches_in_memory(b"banana", 1);
    }

    #[test]
    fn ext_mem_p_greater_than_n() {
        assert_matches_in_memory(b"abc", 10);
    }

    #[test]
    fn ext_mem_banana_p4() {
        assert_matches_in_memory(b"banana", 4);
    }

    #[test]
    fn ext_mem_mississippi_p3() {
        assert_matches_in_memory(b"mississippi", 3);
    }

    #[test]
    fn ext_mem_random_byte_texts() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xCAFE);
        for &n in &[16usize, 100, 1000, 5000] {
            for &p in &[1usize, 2, 4, 16] {
                let text: Vec<u8> = (0..n).map(|_| rng.random_range(0..6u8)).collect();
                assert_matches_in_memory(&text, p);
            }
        }
    }

    #[test]
    fn ext_mem_with_unique_terminator() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xF00D);
        for &n in &[10usize, 200, 2000] {
            for &p in &[1usize, 3, 8] {
                let mut text: Vec<u8> = (0..n).map(|_| rng.random_range(0..5u8)).collect();
                text.push(200);
                assert_matches_in_memory(&text, p);
            }
        }
    }

    fn ext_mem_for_positions(text: &[u8], positions: Vec<u64>, p: usize) -> Vec<u64> {
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts {
            subproblem_count: p,
            physical_file_count: 1,
            work_dir: dir.path().to_path_buf(),
            ..ExtMemOpts::default()
        };
        let mut out: Vec<u64> = Vec::with_capacity(positions.len());
        build_ext_mem_for_positions(text, positions, &opts, |pos| {
            out.push(pos);
            Ok(())
        })
        .unwrap();
        out
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn subset_context_preserves_other_lengths_and_smaller_limits() {
        let n = 1usize << 32;
        let opts = ExtMemOpts::default();
        assert_eq!(subset_opts(n - 1, &opts).max_context, usize::MAX);
        assert_eq!(subset_opts(n + 1, &opts).max_context, usize::MAX);
        assert_eq!(subset_opts(n, &opts).max_context, n - 1);
        assert_eq!(subset_opts(n, &opts.max_context(3)).max_context, 3);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn duplicate_full_length_suffix_preserves_order_and_count() {
        // Zero-sized symbols exercise the real length without a 4 GiB allocation.
        // Longer suffixes sort first, so both copies of zero must precede one.
        struct LongerFirst(usize);
        impl LimitProvider for LongerFirst {
            fn lim_at(&self, p: usize) -> usize {
                self.0 - p
            }
            fn boundary_order(&self, _: usize, a: usize, _: usize, b: usize) -> Ordering {
                b.cmp(&a)
            }
        }

        let text = vec![[0u8; 0]; 1usize << 32];
        let lp = LongerFirst(text.len());
        let sorted = sample_sort::build_in_memory_for_positions_with(
            &text,
            vec![1u32, 0, 0],
            &lp,
            &sample_sort::Opts::default(),
        );
        assert_eq!(sorted, [0, 0, 1]);

        // The blocks at 0..64 and 32..65 sample the single zero twice.
        let mut positions: Vec<u64> = (0..65).collect();
        positions.swap(0, 48);
        let pivots = phase0_presample_pivots::<_, u32, _>(
            &text,
            &lp,
            &PositionSource::Subset(&positions),
            65,
            &subset_opts(text.len(), &ExtMemOpts::default()),
            LcpDispatch::detect(),
        )
        .unwrap();
        assert_eq!(pivots.len(), 64);
        assert!(pivots.is_sorted());

        let dir = tempdir().unwrap();
        for parts in [1, 3] {
            // One partition exercises the local merge. Three also exercise
            // pivot selection from the pooled in-memory samples.
            let opts = ExtMemOpts::default()
                .work_dir(dir.path())
                .physical_file_count(1)
                .subproblem_count(parts);
            let mut out = Vec::new();
            build_ext_mem_for_positions_with(&text, vec![1, 0, 0], &lp, &opts, |p| {
                out.push(p);
                Ok(())
            })
            .unwrap();
            assert_eq!(out, [0, 0, 1]);
            out.clear();
            build_in_memory_sample_sort_for_positions_with(&text, vec![1, 0, 0], &lp, &opts, |p| {
                out.push(p);
                Ok(())
            })
            .unwrap();
            assert_eq!(out, [0, 0, 1]);
        }
    }

    #[test]
    fn ext_mem_for_positions_full_set_matches_ext_mem() {
        let text = b"mississippi";
        let want = ext_mem_sa(text, 3);
        let positions: Vec<u64> = (0..text.len() as u64).collect();
        let got = ext_mem_for_positions(text, positions, 3);
        assert_eq!(got, want);
    }

    #[test]
    fn ext_mem_for_positions_subset_matches_brute_force() {
        let text = b"mississippi";
        let positions: Vec<u64> = (0..text.len() as u64).step_by(2).collect();
        let mut want = positions.clone();
        want.sort_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
        let got = ext_mem_for_positions(text, positions, 4);
        assert_eq!(got, want);
    }

    #[test]
    fn streaming_subsets_reject_invalid_starts_before_emission() {
        let dir = tempdir().unwrap();
        let mut late = vec![0u64; 131];
        late[130] = 1; // Outside the first 64 entries sampled with two partitions.
        for (text, starts, parts) in [
            (&b"a"[..], vec![1u64 << 32], 1),
            (b"a", vec![0, 2], 2),
            (b"a", late, 2),
            (b"", vec![0], 1),
        ] {
            let opts = ExtMemOpts::default()
                .work_dir(dir.path())
                .physical_file_count(1)
                .subproblem_count(parts);
            for external in [false, true] {
                let emit = |_| panic!("invalid subset reached the emitter");
                let result = if external {
                    build_ext_mem_for_positions(text, starts.clone(), &opts, emit)
                } else {
                    build_in_memory_sample_sort_for_positions(text, starts.clone(), &opts, emit)
                };
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
                assert!(dir.path().read_dir().unwrap().next().is_none());
            }
        }
    }

    #[test]
    fn ext_mem_for_positions_random_subsets() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0DE);
        for &n in &[50usize, 500, 2000] {
            for &p in &[1usize, 3, 8] {
                let text: Vec<u8> = (0..n).map(|_| rng.random_range(0..5u8)).collect();
                let mut positions: Vec<u64> = (0..n as u64).collect();
                positions.retain(|_| rng.random_range(0..10) < 7);
                let mut want = positions.clone();
                want.sort_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
                let got = ext_mem_for_positions(&text, positions, p);
                assert_eq!(got, want, "subset ext-mem mismatch n={n} p={p}");
            }
        }
    }

    fn in_memory_sample_sort(text: &[u8], p: usize) -> Vec<u64> {
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts {
            subproblem_count: p,
            physical_file_count: 1,
            work_dir: dir.path().to_path_buf(),
            ..ExtMemOpts::default()
        };
        let mut out: Vec<u64> = Vec::with_capacity(text.len());
        build_in_memory_sample_sort(text, &opts, |pos| {
            out.push(pos);
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn sample_ranks_preserve_large_products() {
        let p = 8192;
        let n = sample_target_total(1 << 24, p);
        assert_eq!(n, 548_864);
        assert_eq!(sample_rank(n, p - 1, p), 548_797);
        // Force overflow in the intermediate product on every target.
        assert_eq!(sample_rank(usize::MAX, 2, 3), usize::MAX / 3 * 2);
        assert_eq!(sample_rank(usize::MAX - 1, 2, 3), usize::MAX / 3 * 2 - 1);
    }

    #[test]
    fn sampling_paths_preserve_large_ranks() {
        // A multiple of the presample block size just above 2^16 makes
        // every position a sample, but the last products overflow u32.
        let n = 65_600;
        let text = vec![[0u8; 0]; n];
        let lp = PlainText::new(n);
        let dispatch = LcpDispatch::detect();
        let positions: Vec<u32> = (0..n as u32).collect();
        // Choose p so ranks have remainders. Since n = p + 2, the expected
        // floor(i * n / p) is i + floor(2 * i / p) without a large product.
        let p = n - 2;
        let ranks = (1..p).map(|i| (i + 2 * i / p) as u32);
        let midpoints = evenly_spaced(&positions, p / 2);
        assert!(midpoints.into_iter().eq(ranks.clone().step_by(2)));
        let presampled = phase0_presample_pivots::<_, u32, _>(
            &text,
            &lp,
            &PositionSource::Identity(n),
            p,
            &ExtMemOpts::default(),
            dispatch,
        )
        .unwrap();
        let pooled = phase2_select_pivots(&text, &lp, positions, p, usize::MAX, dispatch);
        // All symbols compare equal, so the shortest suffix sorts first.
        let expected = ranks.map(|rank| n as u32 - 1 - rank);
        assert!(presampled.into_iter().eq(expected.clone()));
        assert!(pooled.into_iter().eq(expected));
    }

    #[test]
    fn in_memory_sample_sort_matches_in_memory() {
        for text in [b"banana" as &[u8], b"mississippi", b"abracadabra"] {
            let want: Vec<u32> = build_in_memory(text);
            let want64: Vec<u64> = want.iter().map(|&x| x as u64).collect();
            let got = in_memory_sample_sort(text, 0);
            assert_eq!(got, want64, "in-mem sample-sort mismatch on {text:?}");
        }
    }

    #[test]
    fn in_memory_sample_sort_random_byte_texts() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0DE_C0DE);
        for &n in &[16usize, 200, 2000] {
            for &p in &[1usize, 4, 16] {
                let text: Vec<u8> = (0..n).map(|_| rng.random_range(0..6u8)).collect();
                let want: Vec<u32> = build_in_memory(&text);
                let want64: Vec<u64> = want.iter().map(|&x| x as u64).collect();
                let got = in_memory_sample_sort(&text, p);
                assert_eq!(got, want64, "in-mem ss mismatch n={n} p={p}");
            }
        }
    }

    /// Helper that drives [`build_ext_mem_for_filter`] and collects the
    /// emitted positions.
    fn ext_mem_for_filter<Pred>(text: &[u8], keep: Pred, p: usize) -> Vec<u64>
    where
        Pred: Fn(u64) -> bool + Send + Sync,
    {
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts {
            subproblem_count: p,
            physical_file_count: 1,
            work_dir: dir.path().to_path_buf(),
            ..ExtMemOpts::default()
        };
        let mut out: Vec<u64> = Vec::new();
        build_ext_mem_for_filter(text, keep, &opts, |pos| {
            out.push(pos);
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn last_filter_word_and_phase1_chunk_stay_in_range() {
        let n = usize::MAX;
        let last_word = n / 64;
        assert_eq!(filtered_word_bits(n, last_word), n % 64);
        assert_eq!(filtered_word_bits(n, last_word - 1), 64);

        for p in [2, 8192] {
            let size = n.div_ceil(p);
            assert_eq!(chunk_bounds(n, size, 0), (0, size));
            assert_eq!(chunk_bounds(n, size, p - 1), ((p - 1) * size, n));
            assert_eq!(chunk_bounds(n, size, p), (n, n));
        }
    }

    #[test]
    fn ext_mem_for_filter_matches_for_positions_on_full_set() {
        // Filter that accepts every position → must equal the
        // identity-positions ext-mem build.
        let text = b"mississippi";
        let want = ext_mem_sa(text, 3);
        let got = ext_mem_for_filter(text, |_p| true, 3);
        assert_eq!(got, want);
    }

    #[test]
    fn ext_mem_for_filter_matches_for_positions_on_dna_subset() {
        // STAR-style "keep ACGT (`< 4`), drop N (`4`)/spacer (`5`)"
        // filter. The filter API must produce exactly the same SA as
        // pre-materialising the kept positions and going through the
        // _for_positions path.
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xCA_755A);
        for &n in &[50usize, 500, 2000] {
            for &p in &[1usize, 3, 8] {
                let text: Vec<u8> = (0..n).map(|_| rng.random_range(0..6u8)).collect();
                let positions: Vec<u64> = (0..n as u64).filter(|&i| text[i as usize] < 4).collect();
                let want = ext_mem_for_positions(&text, positions, p);
                let got = ext_mem_for_filter(&text, |i| text[i as usize] < 4, p);
                assert_eq!(got, want, "filter vs positions mismatch n={n} p={p}");
            }
        }
    }

    #[test]
    fn ext_mem_for_filter_handles_block_aligned_boundaries() {
        // Exercise the bitmap word/block boundaries by using a text
        // longer than one popcount block (1024 × 64 bits = 64 K
        // positions) — but stay under that to keep the test fast.
        // 200 K positions touches the cumsum's second block too.
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xB10C_C0DE);
        let n = 200_000usize;
        let text: Vec<u8> = (0..n).map(|_| rng.random_range(0..6u8)).collect();
        let positions: Vec<u64> = (0..n as u64).filter(|&i| text[i as usize] < 4).collect();
        let want = ext_mem_for_positions(&text, positions, 8);
        let got = ext_mem_for_filter(&text, |i| text[i as usize] < 4, 8);
        assert_eq!(got, want, "filter API mismatch across block boundaries");
    }

    #[test]
    fn ext_mem_for_filter_sparse_predicate() {
        // ~5% acceptance — exercises long runs of zero-bits in the
        // bitmap (skip-loop across whole words).
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5_AA_55);
        let n = 50_000usize;
        let text: Vec<u8> = (0..n).map(|_| rng.random_range(0..20u8)).collect();
        let positions: Vec<u64> = (0..n as u64).filter(|&i| text[i as usize] < 1).collect();
        let want = ext_mem_for_positions(&text, positions, 4);
        let got = ext_mem_for_filter(&text, |i| text[i as usize] < 1, 4);
        assert_eq!(got, want, "filter API mismatch on sparse predicate");
    }

    #[derive(Default)]
    struct FailureGateState {
        started: bool,
        release: bool,
    }

    type FailureGate = std::sync::Arc<(std::sync::Mutex<FailureGateState>, std::sync::Condvar)>;

    #[derive(Debug, PartialEq, Eq)]
    struct MergePanic;

    struct FaultBucket {
        positions: Vec<u32>,
        lcps: Vec<u32>,
        boundaries: Vec<usize>,
        load_failure_count: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
        failure_gate: Option<FailureGate>,
        panic_on_load: bool,
    }

    impl FaultBucket {
        fn good(position: u32) -> Self {
            Self {
                positions: vec![position],
                lcps: vec![0],
                boundaries: vec![0, 1],
                load_failure_count: None,
                failure_gate: None,
                panic_on_load: false,
            }
        }

        fn failing(counter: std::sync::Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self {
                positions: Vec::new(),
                lcps: Vec::new(),
                boundaries: vec![0, 1],
                load_failure_count: Some(counter),
                failure_gate: None,
                panic_on_load: false,
            }
        }

        fn failing_after_signal(
            counter: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            gate: FailureGate,
        ) -> Self {
            Self {
                positions: Vec::new(),
                lcps: Vec::new(),
                boundaries: vec![0, 1],
                load_failure_count: Some(counter),
                failure_gate: Some(gate),
                panic_on_load: false,
            }
        }

        fn panicking() -> Self {
            Self {
                positions: Vec::new(),
                lcps: Vec::new(),
                boundaries: vec![0, 1],
                load_failure_count: None,
                failure_gate: None,
                panic_on_load: true,
            }
        }

        fn injected_load_error(&self) -> io::Error {
            if let Some(gate) = &self.failure_gate {
                let (state, condvar) = &**gate;
                let mut state = state.lock().expect("failure gate mutex poisoned");
                state.started = true;
                condvar.notify_all();
                let (state, timeout) = condvar
                    .wait_timeout_while(state, std::time::Duration::from_secs(5), |state| {
                        !state.release
                    })
                    .expect("failure gate mutex poisoned while waiting");
                assert!(
                    state.release && !timeout.timed_out(),
                    "callback did not release the injected load failure"
                );
            }
            if let Some(counter) = &self.load_failure_count {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            io::Error::other("injected phase4 load failure")
        }
    }

    impl crate::ext_bucket::BucketStore<SaLcp<u32>> for FaultBucket {
        fn add_slice(&mut self, _records: &[SaLcp<u32>]) -> io::Result<()> {
            unreachable!("phase4 fault bucket does not accept records")
        }

        fn mark_boundary(&mut self) {
            unreachable!("phase4 fault bucket does not accept boundaries")
        }

        fn total_records(&self) -> usize {
            if self.load_failure_count.is_some() || self.panic_on_load {
                1
            } else {
                self.positions.len()
            }
        }

        fn boundaries(&self) -> &[usize] {
            &self.boundaries
        }

        fn load_all(&mut self) -> io::Result<Vec<SaLcp<u32>>> {
            if self.panic_on_load {
                std::panic::panic_any(MergePanic);
            }
            if self.load_failure_count.is_some() {
                return Err(self.injected_load_error());
            }
            Ok(std::mem::take(&mut self.positions)
                .into_iter()
                .zip(std::mem::take(&mut self.lcps))
                .map(|(pos, lcp)| SaLcp { pos, lcp })
                .collect())
        }
    }

    impl SaLcpBucketStore<u32> for FaultBucket {
        fn add_soa(&mut self, _positions: &[u32], _lcps: &[u32]) -> io::Result<()> {
            unreachable!("phase4 fault bucket does not accept records")
        }

        fn add_soa_reset_first_lcp(&mut self, _positions: &[u32], _lcps: &[u32]) -> io::Result<()> {
            unreachable!("phase4 fault bucket does not accept records")
        }

        fn add_slice_reset_first_lcp(&mut self, _records: &[SaLcp<u32>]) -> io::Result<()> {
            unreachable!("phase4 fault bucket does not accept records")
        }

        fn load_all_soa(&mut self) -> io::Result<(Vec<u32>, Vec<u32>)> {
            if self.panic_on_load {
                std::panic::panic_any(MergePanic);
            }
            if self.load_failure_count.is_some() {
                return Err(self.injected_load_error());
            }
            Ok((
                std::mem::take(&mut self.positions),
                std::mem::take(&mut self.lcps),
            ))
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum EmitTestError {
        Stop,
    }

    #[test]
    fn try_ext_mem_returns_typed_emit_error() {
        let dir = tempdir().unwrap();
        let opts = ExtMemOpts {
            subproblem_count: 2,
            physical_file_count: 1,
            work_dir: dir.path().to_path_buf(),
            ..ExtMemOpts::default()
        };
        let mut seen = 0usize;
        let err = try_build_ext_mem(b"banana", &opts, |_pos| {
            seen += 1;
            if seen == 2 {
                Err(EmitTestError::Stop)
            } else {
                Ok(())
            }
        })
        .unwrap_err();

        assert!(matches!(err, BuildError::Emit(EmitTestError::Stop)));
    }

    #[test]
    fn ordered_phase4_helper_overlaps_emit_and_preserves_error_precedence() {
        assert!(rayon::current_thread_index().is_none());
        let text = b"a";
        let lp = PlainText::new(text.len());
        let failure_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let failure_gate: FailureGate = std::sync::Arc::new((
            std::sync::Mutex::new(FailureGateState::default()),
            std::sync::Condvar::new(),
        ));
        let mut buckets = vec![
            FaultBucket::good(0),
            FaultBucket::failing_after_signal(
                std::sync::Arc::clone(&failure_count),
                std::sync::Arc::clone(&failure_gate),
            ),
        ];
        let memo_stats = Mutex::new(MemoStats::default());
        let load_us = std::sync::atomic::AtomicU64::new(0);
        let merge_us = std::sync::atomic::AtomicU64::new(0);
        let mut emit_secs = 0.0;
        let mut calls = 0usize;

        let error = phase4_merge_chunk_ordered_emit(
            text,
            &lp,
            &mut buckets,
            usize::MAX,
            &mut |_position| {
                calls += 1;
                let (state, condvar) = &*failure_gate;
                let state = state.lock().expect("failure gate mutex poisoned");
                let (mut state, timeout) = condvar
                    .wait_timeout_while(state, std::time::Duration::from_secs(5), |state| {
                        !state.started
                    })
                    .expect("failure gate mutex poisoned while waiting for merge");
                assert!(
                    state.started && !timeout.timed_out(),
                    "later merge did not overlap caller emission"
                );
                state.release = true;
                condvar.notify_all();
                Err(EmitTestError::Stop)
            },
            LcpDispatch::detect(),
            None,
            &memo_stats,
            false,
            false,
            &load_us,
            &merge_us,
            &mut emit_secs,
        )
        .unwrap_err();

        assert!(matches!(error, BuildError::Io(_)));
        assert_eq!(calls, 1);
        assert_eq!(failure_count.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn ordered_result_channel_holds_one_publication_per_job() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            const N_JOBS: usize = 8;
            let (tx, rx) = ordered_result_channel(N_JOBS);

            for job in 0..N_JOBS {
                tx.try_send(job)
                    .expect("one publication slot should exist for every job");
            }
            assert!(matches!(
                tx.try_send(N_JOBS),
                Err(std::sync::mpsc::TrySendError::Full(N_JOBS))
            ));
            for expected in 0..N_JOBS {
                assert_eq!(rx.try_recv().unwrap(), expected);
            }
        });
    }

    fn trigger_ordered_merge_panic() {
        let text = b"a";
        let lp = PlainText::new(text.len());
        let mut buckets = vec![FaultBucket::panicking()];
        let memo_stats = Mutex::new(MemoStats::default());
        let load_us = std::sync::atomic::AtomicU64::new(0);
        let merge_us = std::sync::atomic::AtomicU64::new(0);
        let mut emit_secs = 0.0;

        let _ = phase4_merge_chunk_ordered_emit(
            text,
            &lp,
            &mut buckets,
            usize::MAX,
            &mut |_position| Ok::<(), ()>(()),
            LcpDispatch::detect(),
            None,
            &memo_stats,
            false,
            false,
            &load_us,
            &merge_us,
            &mut emit_secs,
        );
    }

    #[test]
    fn ordered_phase4_preserves_merge_panic_payload_on_both_paths() {
        assert!(rayon::current_thread_index().is_none());
        let helper_panic = std::panic::catch_unwind(trigger_ordered_merge_panic)
            .expect_err("helper merge should panic");
        assert_eq!(helper_panic.downcast_ref::<MergePanic>(), Some(&MergePanic));

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let caller_pool_panic = pool
            .install(|| std::panic::catch_unwind(trigger_ordered_merge_panic))
            .expect_err("caller-pool merge should panic");
        assert_eq!(
            caller_pool_panic.downcast_ref::<MergePanic>(),
            Some(&MergePanic)
        );
    }

    #[test]
    fn ordered_phase4_io_error_supersedes_earlier_emit_error_in_outer_chunk() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let text = b"a";
            let lp = PlainText::new(text.len());
            let failure_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut buckets = vec![
                FaultBucket::good(0),
                FaultBucket::failing(std::sync::Arc::clone(&failure_count)),
            ];
            let memo_stats = Mutex::new(MemoStats::default());
            let load_us = std::sync::atomic::AtomicU64::new(0);
            let merge_us = std::sync::atomic::AtomicU64::new(0);
            let mut emit_secs = 0.0;
            let mut calls = 0usize;

            let error = phase4_merge_chunk_ordered_emit(
                text,
                &lp,
                &mut buckets,
                usize::MAX,
                &mut |_position| {
                    calls += 1;
                    Err(EmitTestError::Stop)
                },
                LcpDispatch::detect(),
                None,
                &memo_stats,
                false,
                false,
                &load_us,
                &merge_us,
                &mut emit_secs,
            )
            .unwrap_err();

            assert!(matches!(error, BuildError::Io(_)));
            assert_eq!(calls, 1);
            assert_eq!(failure_count.load(std::sync::atomic::Ordering::Relaxed), 1);
        });
    }

    #[test]
    fn ordered_phase4_emit_error_stops_before_next_outer_chunk() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let text = b"a";
            let lp = PlainText::new(text.len());
            let failure_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut buckets = vec![
                FaultBucket::good(0),
                FaultBucket::good(0),
                FaultBucket::good(0),
                FaultBucket::good(0),
                FaultBucket::failing(std::sync::Arc::clone(&failure_count)),
            ];
            let mut calls = 0usize;

            let error = phase4_merge_and_emit(
                text,
                &lp,
                &mut buckets,
                usize::MAX,
                true,
                None,
                false,
                &mut |_position| {
                    calls += 1;
                    Err(EmitTestError::Stop)
                },
                LcpDispatch::detect(),
            )
            .unwrap_err();

            assert!(matches!(error, BuildError::Emit(EmitTestError::Stop)));
            assert_eq!(calls, 1);
            assert_eq!(failure_count.load(std::sync::atomic::Ordering::Relaxed), 0);
        });
    }

    #[test]
    fn ext_mem_repetitive_does_not_blow_up() {
        // Many copies of a long repeat — what killed the Phase 2 v1
        // linear-scan merge. The sample-sort + LCP-enhanced cascade
        // should handle it in proportional time.
        use std::time::Instant;
        let unit = b"ACGTACGTACGTACGTACGTACGTACGT"; // 28 bases
        let mut text: Vec<u8> = Vec::new();
        for _ in 0..100 {
            text.extend_from_slice(unit);
        }
        text.push(200);
        let start = Instant::now();
        let got = ext_mem_sa(&text, 8);
        let elapsed = start.elapsed();
        let want: Vec<u32> = build_in_memory(&text);
        let want64: Vec<u64> = want.iter().map(|&x| x as u64).collect();
        assert_eq!(got, want64);
        // Sanity: should finish in well under a second on this input.
        assert!(
            elapsed.as_secs() < 2,
            "ext-mem build on a tiny repetitive text took {elapsed:?}"
        );
    }
}
