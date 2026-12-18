---
title: Library API
description: The main public surface of the caps-sa crate — build entry points, options, traits, and limit providers.
---

The crate's surface is a family of `build_*` functions over two traits — [`Symbol`](#symbol) (the element type) and [`Index`](#index) (the SA index width) — plus option structs and a [`LimitProvider`](#segmented-texts) hook for segmented texts. This page covers the entry points you will reach for first; see [docs.rs/caps-sa](https://docs.rs/caps-sa) for the exhaustive list.

## In-memory builders

Return the suffix array as a `Vec<I>`.

```rust
pub fn build_in_memory<S, I>(text: &[S]) -> Vec<I>
where S: Symbol, I: Index;

pub fn build_in_memory_with_opts<S, I>(text: &[S], opts: &Opts) -> Vec<I>
where S: Symbol, I: Index;

pub fn build_in_memory_for_positions<S, I>(text: &[S], positions: Vec<I>) -> Vec<I>
where S: Symbol, I: Index;
```

- **`build_in_memory`** — parallel merge-sort; the simplest entry point. Pick `I` (`u32`/`u64`/`usize`) large enough to address `text`.
- **`build_in_memory_with_opts`** — same, with an [`Opts`](#opts) for tuning.
- **`build_in_memory_for_positions`** sorts the supplied starts in `0..text.len()` and retains duplicates. The output uses the input index type. For example, on a text longer than 2^32 symbols, two small `u32` starts can share more than `u32::MAX` symbols. If the prefix bound exceeds the index range, only the two prefix arrays widen to `usize`. For `u32` positions on a 64-bit target this increases the four arrays from 16 to 24 bytes per selected start.

## Streaming builders

Both sample-sort paths pass each position to a closure as a `u64` in lexicographic order. The caller can process the results without collecting them.

```rust
pub fn build_ext_mem<S, F>(text: &[S], opts: &ExtMemOpts, emit: F) -> io::Result<()>
where S: Symbol, F: FnMut(u64) -> io::Result<()>;

pub fn build_ext_mem_for_positions<S, F>(
    text: &[S], positions: Vec<u64>, opts: &ExtMemOpts, emit: F,
) -> io::Result<()>
where S: Symbol, F: FnMut(u64) -> io::Result<()>;

pub fn build_in_memory_sample_sort<S, F>(text: &[S], opts: &ExtMemOpts, emit: F) -> io::Result<()>
where S: Symbol, F: FnMut(u64) -> io::Result<()>;
```

- **`build_ext_mem`** spills buckets to disk. Each merge loads a full partition, which can hold all selected positions. See [partition sizes and concurrency](/caps-sa/concepts/algorithm/#3-external-memory).
- **`build_ext_mem_for_positions`** sorts only the supplied positions. Both streaming subset builders retain the input `Vec<u64>` through emission.
- **`build_in_memory_sample_sort`** — identical streaming interface with RAM-only buckets.

Each has a `_with` variant taking a [`LimitProvider`](#segmented-texts), and a `try_*` variant whose closure returns your own error type `E` (yielding `Result<(), BuildError<E>>`) instead of `io::Error`. For example: `build_ext_mem_with`, `try_build_ext_mem`, `build_ext_mem_for_filter`.

```rust
use caps_sa::build_ext_mem;

build_ext_mem(text, &Default::default(), |sa_pos| {
    writer.write_all(&sa_pos.to_le_bytes())
})?;
```

## Options

### `Opts`

In-memory tuning.

```rust
pub struct Opts {
    /// Bound on extension comparisons inside the merge.
    /// `usize::MAX` (default) is unbounded.
    pub max_context: usize,
}
```

### `ExtMemOpts`

Sample-sort / external-memory tuning. `Default::default()` is tuned for genome-scale runs.

| Field | Default | Meaning |
| --- | --- | --- |
| `max_context` | `usize::MAX` | Suffix-comparison context cap. Equal prefixes that exhaust it use `boundary_order`; `MAX` gives full ordering. |
| `subproblem_count` | `0` → auto | Number of subarrays `p`. `0` targets ~65,536 selected positions per subarray, clamped to `[rayon workers, 8,192]` and never above `n`. |
| `work_dir` | `std::env::temp_dir()` | Directory for the temporary bucket files. |
| `physical_file_count` | `0` → auto | Requests one file per Rayon worker by default. The pool uses at most one file per partition, including when `CAPS_SA_N_PHYS` overrides the option. |
| `ordered_phase4_emit` | `false` | Opt into ordered emission. Standalone callers overlap a helper merge of up to `4 × workers` partitions with caller-thread emission. Calls from a Rayon worker merge sub-batches of up to `workers` partitions on that worker's current pool. If a partition merge fails on the worker route, no positions from that sub-batch are emitted. A callback failure on either route may follow an emitted prefix. A standalone merge failure can also follow an already emitted prefix. |
| `packed_prefix_seed` | `DenseAlphabetOnly` | Pack eligible byte inputs in external phase 1 without a ranked copy. |
| `phase1_memoization` | `true` | Extend the selected geometric policy to task-local external phase 1. |
| `lcp_memoization` | `Geometric` | The geometric policy enables phase 4 reuse. `Disabled` turns off reuse in both phases. |

`ExtMemOpts` is non-exhaustive. Construct it with `default()` or `from_env()`
and use its builder methods rather than an external struct literal.

The `CAPS_SA_N_PHYS` environment variable overrides `physical_file_count` for one-off runs.

#### Packed-prefix phase-1 seed

WGS uses packed prefix keys by default in external phase 1 when the
observed bytes form a dense alphabet starting at zero. This avoids a
ranked copy of the text. To disable packing on the WGS branch, use

```rust
use caps_sa::{ExtMemOpts, PackedPrefixSeedPolicy};

let opts = ExtMemOpts::default()
    .packed_prefix_seed(PackedPrefixSeedPolicy::Disabled);
```

Each selected suffix receives a segment-bounded `u64` key. The key decides
order for prefixes that differ within its fixed depth; equal-key groups retain
the complete LCP merge comparator. The mode requires:

- symbol type exactly `u8`;
- `max_context == usize::MAX`;
- a `LimitProvider::boundary_rank()` declaration; and
- an alphabet with room for one reserved boundary code.

`PlainText` and `SegmentedText` declare `BoundaryRank::ShorterFirst`. A custom
STAR-compatible provider whose `boundary_order` places an ending suffix above
a continuing suffix declares `BoundaryRank::LongerFirst`:

```rust
fn boundary_rank(&self) -> Option<caps_sa::BoundaryRank> {
    Some(caps_sa::BoundaryRank::LongerFirst)
}
```

The sorter uses `boundary_rank()` to check eligibility for packed sorting.
Both paths require the comparator to keep suffixes sharing any prefix
up to `max_context` contiguous. The fallback preserves the requested
order and multiplicity. Equal suffixes may change places.

External builds with explicit positions also fall back at exactly 2^32
symbols, even for distinct input positions. Overlapping samples can repeat
the first suffix. Capping comparisons at 2^32 minus one keeps common prefix
lengths in range. The packed path requires an unbounded context.

For a gapped byte alphabet,
`PackedPrefixSeedPolicy::remap(max_extra_bytes)` permits an order-preserving
dense copy only if its exact text-length allocation fits the supplied budget.
Allocation failure or an insufficient budget falls back to comparison sort.
Dense inputs avoid the copy under both policies.

The alphabet check scans the whole text even for a subset. Each active
packed sort holds one `(u64, I)` record per selected suffix in its subarray.

For `ExtMemOpts::from_env()`, set `CAPS_SA_PACKED_PREFIX_SEED=0` and leave
`CAPS_SA_PACKED_PREFIX_REMAP_BYTES` unset to disable packing. A valid
remap budget always takes precedence. A zero budget still packs dense
alphabets. The `caps_sa` CLI example uses `ExtMemOpts::default()`.

#### Geometric LCP memoization

WGS enables geometric LCP memoization by default for task-local external
phase 1 sorts and phase 4 partition merges. Each eligible subarray shares
one table across its final merges, including across packed groups.
Dense packing is enabled independently. The examples below use
the WGS branch. The released 0.7.0 crate supports only opt-in phase 4
memoization and has no `phase1_memoization` method.

```rust
use caps_sa::{ExtMemOpts, LcpMemoizationPolicy};

let both = ExtMemOpts::default();
// WGS only. Uncomment to keep phase 4 alone.
// let phase4_only = ExtMemOpts::default().phase1_memoization(false);
let no_memo = ExtMemOpts::default().lcp_memoization(LcpMemoizationPolicy::Disabled);
```

With `ExtMemOpts::from_env()`, set `CAPS_SA_PHASE1_MEMO=0` to disable
phase 1 only or `CAPS_SA_GEOMETRIC_MEMO=0` to disable both phases.
The `caps_sa` CLI example uses `ExtMemOpts::default()` and does not
read these two environment variables.

External phase 1 uses one table per subarray when there are at least as
many subarrays as Rayon workers. The final merges
of equal packed-key groups share that table. With packing disabled, the
subarray's final merge uses it directly. Smaller recursive merges and
phase 1 of in-memory sample sort use direct comparisons.

Phase 4 uses one table per partition in both sample-sort builders.

For explicit tuning, pass a `GeometricMemoizationConfig` directly. The
configuration is opaque and non-exhaustive; use its getters and `with_*`
methods rather than relying on its layout:

```rust
use caps_sa::{ExtMemOpts, GeometricMemoizationConfig};
use std::num::NonZeroUsize;

let memo = GeometricMemoizationConfig::default()
    .with_probe_symbols(NonZeroUsize::new(512).unwrap())
    .with_min_lcp_symbols(NonZeroUsize::new(2048).unwrap());
let opts = ExtMemOpts::default().lcp_memoization(memo);
```

| Geometric setting | Default | Meaning |
| --- | ---: | --- |
| `probe_symbols` | 256 | Symbols compared normally before an active-table lookup. |
| `min_lcp_symbols` | 1,024 | Minimum exact LCP admitted to the table. |
| `activate_after_entries` | 64 | Phase 4 can start earlier for long exact matches. Phase 1 can reuse the first entry immediately. |
| `max_entries_per_partition` | 4,096 | Maximum entries per phase 1 task or phase 4 partition table. |

A growing phase 4 table can activate at a merge boundary after learning
a match of at least 1,048,576 symbols. Setting an explicit activation count
disables early lookup. The getter returns 64 for both the adaptive default
and a fixed count of 64.
Copy the configuration to preserve its activation policy.

Tuning variables include `CAPS_SA_MEMO_PROBE`,
`CAPS_SA_MEMO_MIN_LCP`, `CAPS_SA_MEMO_ACTIVATE_ENTRIES`, and
`CAPS_SA_MEMO_CAPACITY`. `ExtMemOpts::default()` never reads them.

## Traits

### `Symbol`

The text element type. Implemented for the primitive integers and fixed byte arrays out of the box.

```rust
pub unsafe trait Symbol: Ord + Copy + Send + Sync + 'static {}
// implemented for u8, u16, u32, u64, [u8; N], …
```

caps-sa is generic over the symbol width; the same byte-level SIMD LCP routine serves every `Symbol` via a byte-view dispatch.

### `Index`

For full-text construction, choose an index type that can represent the
last suffix start. For explicit subsets, every selected start must fit.
The generic subset builder compares the smaller of `max_context` and
`text.len().saturating_sub(1)` with `Index::MAX_STORED_LCP`. A custom index
can specify the largest prefix length it can store without loss. The
default of zero selects `usize` prefix arrays for nonzero bounds. The
sorter reorders the original index values, including any caller metadata.

```rust
pub trait Index: Copy + Eq + Ord + Send + Sync + /* … */ {
    const MAX_STORED_LCP: usize = 0;
    fn from_usize(v: usize) -> Self;
    fn to_usize(self) -> usize;
    fn zero() -> Self;
}
// implemented for u32, u64, usize
```

## Segmented texts

By default the SA is built over one contiguous text ([`PlainText`]). To build a **generalized** SA whose LCP scans stop at sequence boundaries — without inserting sentinel bytes — pass a `SegmentedText` to a `_with` builder.

```rust
use caps_sa::{SegmentedText, build_ext_mem_with};

// boundaries from per-sequence lengths …
let seg = SegmentedText::from_lengths(text.len(), &[100, 50, 220]);
// … or from cumulative ends (e.g. STAR's chr_start table)
let seg = SegmentedText::from_ends(text.len(), vec![100, 150, 370]);

build_ext_mem_with(text, &seg, &opts, |sa_pos| { Ok(()) })?;
```

`from_lengths` counts empty segments. Their cumulative ends can
repeat, while `from_ends` requires strictly increasing ends. Keep the original
lengths to reconstruct a table that contains repeated ends.

For large segment collections, `SegmentedText` automatically builds a bounded
coarse directory so each lookup searches only a local range of cumulative
ends. `PlainText` (the default `LimitProvider`) imposes no boundaries and
monomorphizes to the same code as the un-segmented path, so there is no cost
when you don't need segments.

`boundary_order` resolves ties when suffixes match up to a segment end
or the comparison cap. It receives their full logical lengths in both cases.
For every prefix up to `max_context` symbols long, a custom boundary
order must keep all suffixes sharing that prefix together.
For example, place an ending suffix consistently before all continuations
or after all continuations. A position tie-break can resolve equal lengths.

## Errors

The plain builders return `std::io::Result<()>`. The `try_*` builders return `Result<(), BuildError<E>>`, where `E` is the error type your `emit` closure produces — letting you abort a build with your own error rather than forcing it through `io::Error`.
