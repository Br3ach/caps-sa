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
- **`build_in_memory_for_positions`** sorts the supplied starts in `0..text.len()` and retains duplicates. The output uses the input index type. For example, on a text longer than 2^32 symbols, two small `u32` starts can share more than `u32::MAX` symbols. If the prefix bound exceeds the index range, the sorter uses `usize` working arrays. This can double the working array storage on 64-bit targets.

## Streaming builders

Both sample-sort paths pass each SA position to a closure as a `u64` in lexicographic order. The caller can consume the results without collecting them.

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

- **`build_ext_mem`** spills buckets to disk. A balanced merge handles about `n/p` records. Several partitions can be resident at once, and one skewed partition can hold all `n` records. See [external memory](/caps-sa/concepts/algorithm/#3-external-memory).
- **`build_ext_mem_for_positions`** sorts only the supplied positions. Both streaming subset builders retain the input `Vec<u64>` through emission, preserve duplicates and require starts in `0..text.len()`. An out-of-range start is detected before emission and returns `InvalidInput`. An earlier I/O failure can be reported first.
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
| `ordered_phase4_emit` | `false` | Opt into the bounded ordered emitter (lower transient residency on skewed inputs, slightly slower on balanced ones). |
| `packed_prefix_seed` | `Disabled` | Optional fixed-depth packed-key seed for external-memory phase 1. `DenseAlphabetOnly` adds no text-sized copy. |
| `lcp_memoization` | `Disabled` | Optional exact long-LCP reuse. `LcpMemoizationPolicy::geometric()` selects the GRCh38-tuned defaults. |

`ExtMemOpts` is non-exhaustive. Construct it with `default()` or `from_env()`
and use its builder methods rather than an external struct literal.

The `CAPS_SA_N_PHYS` environment variable overrides `physical_file_count` for one-off runs.

#### Packed-prefix phase-1 seed

Packed-prefix seeding is an external-memory-only, opt-in acceleration for byte
texts. The safe mode expects symbols already encoded as the dense range
`0..alphabet_size`:

```rust
use caps_sa::{ExtMemOpts, PackedPrefixSeedPolicy};

let opts = ExtMemOpts::default()
    .packed_prefix_seed(PackedPrefixSeedPolicy::DenseAlphabetOnly);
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

`boundary_rank()` describes comparator semantics; it does not activate the
optimization. The fallback preserves comparator order and multiplicity.
Suffixes that compare equal may appear in a different relative order.

External builds with explicit positions also fall back at exactly 2^32
symbols, even for distinct input positions. Overlapping samples can repeat
the first suffix. Capping comparisons at 2^32 minus one keeps common prefix
lengths in range. The packed path requires an unbounded context.

For a gapped byte alphabet,
`PackedPrefixSeedPolicy::remap(max_extra_bytes)` permits an order-preserving
dense copy only if its exact text-length allocation fits the supplied budget.
Allocation failure or an insufficient budget falls back to comparison sort.
Dense inputs avoid the copy under both policies.

Phase 1 additionally holds one `(u64, I)` record per selected suffix in each
active subarray. For the 6.18-billion-position ruSTAR `u64` construction at
8,192 partitions and 32 workers, that is about 11.5 MiB per active worker;
measured peak RSS increased by 366–376 MiB (about 4.1%).

`ExtMemOpts::from_env()` recognizes `CAPS_SA_PACKED_PREFIX_SEED` for the
dense-only policy and `CAPS_SA_PACKED_PREFIX_REMAP_BYTES` for an explicit
remap budget. The latter takes precedence when both are set.

#### Geometric LCP memoization

Memoization is opt-in and applies only to phase-4 partition merges:

```rust
use caps_sa::{ExtMemOpts, LcpMemoizationPolicy};

let opts = ExtMemOpts::default()
    .lcp_memoization(LcpMemoizationPolicy::geometric());
```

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
| `activate_after_entries` | 64 | Learned entries required before lookup begins. |
| `max_entries_per_partition` | 4,096 | Hard bound for one partition-local table. |

`ExtMemOpts::from_env()` additionally recognizes
`CAPS_SA_GEOMETRIC_MEMO`, `CAPS_SA_MEMO_PROBE`,
`CAPS_SA_MEMO_MIN_LCP`, `CAPS_SA_MEMO_ACTIVATE_ENTRIES`, and
`CAPS_SA_MEMO_CAPACITY`. `ExtMemOpts::default()` never reads them. See
[Geometric LCP memoization](/caps-sa/concepts/geometric-memoization/) for the
selection guidance and measured tradeoffs.

## Traits

### `Symbol`

The text element type. Implemented for the primitive integers and fixed byte arrays out of the box.

```rust
pub unsafe trait Symbol: Ord + Copy + Send + Sync + 'static {}
// implemented for u8, u16, u32, u64, [u8; N], …
```

For nonzero symbol widths, the kernel compares the underlying bytes. Zero-sized symbols use the remaining lengths and the comparison cap.

### `Index`

For full-text construction, choose an index type that can represent the
last suffix start. The generic builder rejects an undersized type before
allocating the suffix array. For explicit subsets, every selected start must
fit. The generic subset builder compares the smaller of `max_context` and
`text.len().saturating_sub(1)` with `Index::MAX_STORED_LCP`. A custom index
can specify the largest prefix length it can store without loss. The
default of zero selects `usize` working arrays for nonzero bounds. Each
selected index must round-trip through `to_usize` and `from_usize`.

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

The lengths constructor counts empty segments. Their cumulative ends can
repeat, while `from_ends` requires strictly increasing ends. Keep the original
lengths to reconstruct a table that contains repeated ends.

For large segment collections, `SegmentedText` automatically builds a bounded
coarse directory so each lookup searches only a local range of cumulative
ends. `PlainText` (the default `LimitProvider`) imposes no boundaries and
monomorphizes to the same code as the un-segmented path, so there is no cost
when you don't need segments.

The builder calls `boundary_order` when suffixes match up to a segment end
or the comparison cap. It passes their full logical lengths in both cases.
For every prefix up to `max_context` symbols long, a custom boundary
order must keep all suffixes sharing that prefix together.
For example, place an ending suffix consistently before all continuations
or after all continuations. A position tie-break can resolve equal lengths.

## Errors

Streaming builders return `std::io::Result<()>`. Their `try_*` variants
return `Result<(), BuildError<E>>`, preserving your callback's error
type `E` in `BuildError::Emit`. An out-of-range subset start produces an
`InvalidInput` I/O error, wrapped in `BuildError::Io` for `try_*` calls.
With ordered emission, a bucket I/O error takes precedence if a callback
also fails. Check the final flush separately when buffering output.
