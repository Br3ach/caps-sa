# caps-sa

A pure-Rust implementation of **CaPS-SA** (Khan et al., WABI 2023), a
cache-friendly, parallel, sample-sort-based suffix array constructor.

The crate is generic over the symbol type (`u8`, `u16`, `u32`, `u64`,
`[u8; N]`, … — anything implementing the [`Symbol`] trait) and the
index type (`u32`, `u64`, `usize`), produces a standard lexicographic
suffix array, and supports genome-scale inputs through an external-memory
sample sort that streams sorted positions to the caller.

📖 **Documentation:** <https://combine-lab.github.io/caps-sa/>

## Status

Both the in-memory and external-memory paths are implemented, tested,
and benchmarked. 43 unit tests pass and the SA output is differentially
verified against a brute-force reference on small and random inputs.

On the human genome (GRCh38, 32 threads on AMD EPYC 9575F), caps-sa is
**7% faster than upstream CaPS-SA's ext-mem path** and uses **23% less
RAM**, while beating upstream's in-mem wall time by 3% at 1/10 of the
RAM. See [`bench/README.md`](bench/README.md) for the full methodology
and the optimisation ladder that got us there.

The crate ships four entry points sharing one LCP-enhanced merge
kernel:

| Path                                                  | API                                  |
| ----------------------------------------------------- | ------------------------------------ |
| In-memory, parallel merge-sort                        | `build_in_memory`                    |
| In-memory, sample-sort (alternative for huge `n`)     | `build_in_memory_sample_sort`        |
| External-memory, disk-spilling sample-sort            | `build_ext_mem`                      |
| Any of the three above, restricted to a subset        | `*_for_positions`                    |

All four paths select the SIMD LCP routine outside the comparison loop
(AVX-512BW hybrid → AVX2 → NEON → scalar). On AVX-512BW CPUs, external
phase 1 uses masked loads for short tails, even with memoization off.
The same byte-level SIMD function backs **every symbol width** via a byte-view dispatch in
`LcpDispatch::lcp<S: Symbol>`: a single AVX-512 byte-compare followed
by `byte_lcp / size_of::<S>()` recovers the symbol-LCP for `u16`,
`u32`, `[u8; 3]`, `u64`, and any other `Symbol`. Measured on a Zen 5
host this lifts the LCP function from ~200 ms scalar to 4–29 ms SIMD
across widths (7× on `u64` to 45× on `u8` for a 1 M-symbol long-LCP
microbench).

## Example

```rust
use caps_sa::build_in_memory;

let text = b"banana";
let sa: Vec<u32> = build_in_memory(text);
assert_eq!(sa, [5, 3, 1, 0, 4, 2]);
// `sa` is the standard lexicographic suffix array of `text`. The
// index type is generic — pick `u32`, `u64`, or `usize` for your input.
```

The external builder emits one position at a time. For large inputs, write
each position as it arrives. The examples using `?` assume a function
returning `std::io::Result<()>`.

```rust
use caps_sa::{ExtMemOpts, build_ext_mem};

let opts = ExtMemOpts::default();
let mut sa = Vec::new();
build_ext_mem(b"banana", &opts, |p| {
    sa.push(p);
    Ok(())
})?;
assert_eq!(sa, [5, 3, 1, 0, 4, 2]);
```

WGS uses packed prefix keys by default in external phase 1 when the
observed bytes form a dense alphabet starting at zero. This avoids a
ranked copy of the text. To disable packing on the WGS branch, use

```rust
use caps_sa::{ExtMemOpts, PackedPrefixSeedPolicy};

let opts = ExtMemOpts::default()
    .packed_prefix_seed(PackedPrefixSeedPolicy::Disabled);
```

The seed requires unbounded comparisons and a `LimitProvider` whose
`boundary_rank()` describes how segment ends sort. `PlainText` and
`SegmentedText` provide the standard shorter-first declaration; custom
comparators such as STAR's longer-first convention declare their own. Other
symbol types, finite contexts, unsupported boundary semantics, and ineligible
alphabets fall back to the comparison sort. External builds with explicit
positions also use comparison sort at exactly 2^32 symbols. This keeps
common prefix lengths representable even when sampling repeats a position.

The alphabet check scans the whole text even for a subset. Each active task holds
one `(u64, I)` key record per selected suffix in its subarray. A gapped byte
alphabet can use `PackedPrefixSeedPolicy::remap(max_extra_bytes)`, which makes
the possible text-sized ranked copy explicit and declines it when the budget
is insufficient.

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

See
[`docs/geometric-memoization.md`](docs/geometric-memoization.md) for the policy
fields, ownership model, and measured workloads.

Pass only the desired suffix starts to `build_ext_mem_for_positions`.
Here A, C, G, T and N have codes 0 through 4. Skipping the start at N
leaves N in the text, so `ATA` sorts before `ANATA`. For ASCII input,
match the letters directly. ASCII puts N before T, reversing that order.

```rust
use caps_sa::{ExtMemOpts, build_ext_mem_for_positions};

let text = [0u8, 4, 0, 3, 0]; // A N A T A
let positions: Vec<u64> = (0..text.len() as u64)
    .filter(|&p| text[p as usize] < 4)
    .collect();
let mut sorted = Vec::new();
build_ext_mem_for_positions(&text, positions, &ExtMemOpts::default(), |p| {
    sorted.push(p);
    Ok(())
})?;
assert_eq!(sorted, [4, 2, 0, 3]); // A, ATA, ANATA, TA
```

## Algorithm

The in-memory kernel is a parallel merge-sort whose two-way merge uses
an **LCP-enhanced comparison**: an LCP array travels alongside each
sorted run, so the merge decides the order of two candidates in `O(1)`
in two of three cases and only falls back to a symbol-by-symbol scan
when the carried LCP equals the current boundary. The three-case
analysis is in `src/sample_sort.rs::merge`.

The external-memory path wraps that kernel in a sample-sort:

1. **Sort + sample + spill.** Split positions into `p` subarrays, sort
   each with the in-memory kernel in parallel, sample `~c·ln n`
   suffixes uniformly, spill each sorted subarray to a disk-spilling
   bucket.
2. **Select pivots.** Sort the pooled samples and pick `p − 1` evenly-
   spaced pivots, defining `p` partition ranges over the global SA.
3. **Distribute.** Binary-search each sorted subarray against the
   pivots and route sub-subarrays into the corresponding partition's
   bucket.
4. **Per-partition merge.** Load each partition's bucket into RAM,
   cascade 2-way LCP-enhanced merges over its sub-subarrays, emit the
   resulting sorted positions via the caller-supplied closure.

For `n` selected positions split evenly across `p` partitions, each merge
handles about `n/p` records. A single partition can hold all `n` records.
Several merges and completed results can occupy RAM at the same time.
Include the text, position source and working buffers in the memory budget.

## Performance — short version

(See [`bench/README.md`](bench/README.md) for the full numbers.)

| Input                        | Threads | caps-sa ext-mem | upstream ext-mem |
| ---------------------------- | ------- | --------------- | ---------------- |
| Yeast (12 MB)                | 4       | **0.99 s**      | 3.94 s           |
| Random DNA 100 MB            | 4       | **11.39 s**     | 12.17 s          |
| Human genome GRCh38 (3.1 GB) | 32      | **10.47 min / 5.03 GB** | 10.93 min / 6.46 GB |

The in-memory sample-sort path (`build_in_memory_sample_sort`) is
available for hosts with enough RAM to skip disk entirely; on the
human genome it benches at 11.64 min / 55 GB — same wall, ~10× the
RAM, useful only when disk is the constraint.

## Reference

- Upstream reference C++ implementation:
  <https://github.com/jamshed/CaPS-SA>
- Paper: Khan et al., *CaPS-SA: A Practical Algorithm for Parallel
  Suffix Array Construction.* Workshop on Algorithms in Bioinformatics
  (WABI 2023). <https://doi.org/10.4230/LIPIcs.WABI.2023.16>

## License

MIT, matching upstream CaPS-SA. See [`LICENSE`](LICENSE).
