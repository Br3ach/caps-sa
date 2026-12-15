# caps-sa

A pure-Rust implementation of **CaPS-SA** (Khan et al., WABI 2023), a
cache-friendly, parallel, sample-sort-based suffix array constructor.

The crate is generic over the symbol type (`u8`, `u16`, `u32`, `u64`,
`[u8; N]`, … — anything implementing the [`Symbol`] trait) and the
index type (`u32`, `u64`, `usize`), produces a standard lexicographic
suffix array, and scales to human-genome inputs (≈ 6 × 10⁹ symbols) on
commodity hardware via an external-memory sample-sort path that
streams the SA out as positions are emitted.

📖 **Documentation:** <https://combine-lab.github.io/caps-sa/>

## Status

Both the in-memory and external-memory paths are implemented, tested on
Linux, macOS, and Windows, and differentially verified against direct suffix
comparison on small, random, segmented, filtered, and finite-context inputs.

On the complete ruSTAR-shaped GENCODE Human v50 input (6.56 billion text
symbols, 6.18 billion retained suffixes, and 1.40 million segments), caps-sa
0.7.0 builds the generalized, filtered suffix array in **172.953 s** at 32
physical cores with **8.75 GiB peak RSS**. That is 35.4% faster and 12.8% less
memory than the pre-pass 0.7 baseline, with identical output. See the
[performance guide](https://combine-lab.github.io/caps-sa/reference/performance/)
for the production-shaped and upstream-comparison results.

The crate ships four entry points sharing one LCP-enhanced merge
kernel:

| Path                                                  | API                                  |
| ----------------------------------------------------- | ------------------------------------ |
| In-memory, parallel merge-sort                        | `build_in_memory`                    |
| In-memory, sample-sort (alternative for huge `n`)     | `build_in_memory_sample_sort`        |
| External-memory, disk-spilling sample-sort            | `build_ext_mem`                      |
| Any of the three above, restricted to a subset        | `*_for_positions`                    |

Each build selects an LCP kernel once through `LcpDispatch::detect()`.
For nonzero symbol widths, the kernel compares bytes and divides the
matching byte count by the symbol size. A Zen 5 microbenchmark on one
million symbols measured about 200 ms with scalar code and 4 to 29 ms
with SIMD across the tested widths. Zero-sized symbols need only a
comparison of the remaining lengths and the context limit.

## Example

```rust
use caps_sa::build_in_memory;

let text = b"banana";
let sa: Vec<u32> = build_in_memory(text);
assert_eq!(sa, [5, 3, 1, 0, 4, 2]);
// `sa` is the standard lexicographic suffix array of `text`. The
// index type is generic — pick `u32`, `u64`, or `usize` for your input.
```

The external builder emits one position at a time. This small example
collects the results to check their order. For large inputs, write each
position as it arrives to avoid storing another eight bytes per suffix.

```rust
use caps_sa::{ExtMemOpts, build_ext_mem};

let text = b"banana";
let opts = ExtMemOpts::default();
let mut output = Vec::new();
build_ext_mem(text, &opts, |sa_pos| {
    output.push(sa_pos);
    Ok(())
})?;
assert_eq!(output, [5, 3, 1, 0, 4, 2]);
```

Byte-valued workloads can optionally seed each external-memory phase-1 sort
with a fixed-depth packed prefix key. Pre-encoded dense alphabets use no
text-sized copy:

```rust
use caps_sa::{ExtMemOpts, PackedPrefixSeedPolicy};

let opts = ExtMemOpts::default()
    .packed_prefix_seed(PackedPrefixSeedPolicy::DenseAlphabetOnly);
```

The seed requires unbounded comparisons and a `LimitProvider` whose
`boundary_rank()` describes how segment ends sort. `PlainText` and
`SegmentedText` provide the standard shorter-first declaration; custom
comparators such as STAR's longer-first convention declare their own. Other
symbol types, finite contexts, unsupported boundary semantics, and ineligible
alphabets fall back to the comparison sort. External builds with explicit
positions also use comparison sort at exactly 2^32 symbols. This keeps
common prefix lengths representable even when sampling repeats a position.

The policy is disabled by default because each active task additionally holds
one `(u64, I)` key record per selected suffix in its subarray. A gapped byte
alphabet can use `PackedPrefixSeedPolicy::remap(max_extra_bytes)`, which makes
the possible text-sized ranked copy explicit and declines it when the budget
is insufficient.

Inputs with many repeated long contexts can opt into bounded geometric LCP
memoization during the final partition merges:

```rust
use caps_sa::{ExtMemOpts, LcpMemoizationPolicy, PackedPrefixSeedPolicy};

let opts = ExtMemOpts::default()
    .packed_prefix_seed(PackedPrefixSeedPolicy::DenseAlphabetOnly)
    .lcp_memoization(LcpMemoizationPolicy::geometric());
```

The two policies act on different phases and compose on the ruSTAR workload:
the current 32-core GRCh38 + GENCODE v50 A/B measured 171.205 seconds with
memoization alone and 134.618 seconds with both enabled (21.4% faster), with
identical output.

The direct path remains the default: memoization pays only when the workload
contains enough repeated long contexts. See the
[user guide](https://combine-lab.github.io/caps-sa/concepts/geometric-memoization/)
for when to enable it and how to tune it, and
[`docs/geometric-memoization.md`](docs/geometric-memoization.md) for the full
design and measurement record.

A subset limits which suffixes can **start** at a position. It does not stop
comparisons at omitted positions. To keep comparisons within each sequence,
use `build_ext_mem_for_positions_with` and a `SegmentedText` provider.

This example uses numeric codes 0 through 3 for A, C, G and T, and 4 for N.
For ASCII sequence bytes, match the letters directly.

```rust
use caps_sa::{ExtMemOpts, build_ext_mem_for_positions};

let text = [3u8, 4, 0, 2, 1]; // T N A G C
let positions: Vec<u64> = (0..text.len() as u64)
    .filter(|&p| text[p as usize] < 4)
    .collect();
let mut sorted = Vec::new();
build_ext_mem_for_positions(&text, positions, &ExtMemOpts::default(), |p| {
    sorted.push(p);
    Ok(())
})?;
assert_eq!(sorted, [2, 4, 3, 0]);
```

## Algorithm

The in-memory kernel is a parallel merge-sort whose two-way merge uses
an **LCP-enhanced comparison**: an LCP array travels alongside each
sorted run, so the merge decides the order of two candidates in `O(1)`
in two of three cases and only falls back to a symbol-by-symbol scan
when the carried LCP equals the current boundary. The three-case
analysis is in `src/sample_sort.rs::merge`.

The external-memory path wraps that kernel in a sample-sort:

1. **Presample pivots.** Sort a small deterministic position sample and pick
   `p - 1` evenly-spaced pivots, defining the final partition ranges.
2. **Sort + distribute.** Split positions into `p` subarrays, sort each in an
   outer Rayon task, and write its pivot-delimited slices directly to their
   final disk-spilling partition buckets.
3. **Per-partition merge.** Load each partition's bucket into RAM,
   cascade 2-way LCP-enhanced merges over its sub-subarrays, emit the
   resulting sorted positions via the caller-supplied closure.

With `n` selected positions and `p` balanced partitions, each merge handles
about `n/p` records. Several partitions can be in memory at once, and
equal suffixes can put all `n` records in one partition. Budget for the
text, working buffers and any explicit `Vec<u64>` of starts as well.

## Performance — short version

(See the [performance guide](https://combine-lab.github.io/caps-sa/reference/performance/)
for definitions and the full measurement context.)

Current production-shaped measurement:

| Input | Threads | Wall | Peak RSS | Output |
| --- | ---:| ---:| ---:| ---:|
| ruSTAR-shaped GRCh38 + GENCODE v50, `u64`, segmented + ACGT-filtered | 32 physical | **172.953 s** | **8.75 GiB** | 6,176,694,310 suffixes |

Earlier standard, unsegmented suffix-array comparison against upstream C++:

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
