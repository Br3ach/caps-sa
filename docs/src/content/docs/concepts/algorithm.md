---
title: The algorithm
description: How CaPS-SA builds a suffix array — LCP-enhanced merge, sample sort, and the external-memory pipeline.
---

caps-sa is a Rust port of **CaPS-SA** (Khan et al., WABI 2023). This page sketches the three ideas that make it fast: an LCP-enhanced merge, a sample-sort wrapper, and an external-memory pipeline that streams the result.

## 1. LCP-enhanced merge

The in-memory kernel is a **parallel merge-sort** over suffix positions. The trick is in the two-way merge: an **LCP array** travels alongside each sorted run, recording the longest common prefix between each suffix and its predecessor in that run.

When the carried LCPs differ, the merge can choose the next suffix in
constant time. When they match, it may need to scan more symbols.
See `merge` in `src/sample_sort.rs`.

Long repeats can still require quadratic work. For a text of `n` identical
bytes, with `n ≥ 2` a power of two, the first round of ordinary merge sort
compares adjacent suffixes. Without a comparison cap, the matching lengths
are `n - 1, n - 3, …, 1`. They sum to `n² / 4` in that round alone.

When a fallback scan *is* needed, it runs through the **SIMD LCP fast path** (see below).

## 2. Sample sort

For inputs too large for a single merge-sort pass, caps-sa wraps the kernel in a **sample sort**. The in-memory path uses the conventional four stages; the external path fuses the first three to avoid a complete intermediate spill. With `p` subproblems:

1. **Presample pivots.** Sort a small deterministic position sample and pick `p − 1` evenly-spaced pivots. These define `p` partition ranges that together cover the whole SA.
2. **Sort + distribute.** Split positions into `p` subarrays. Sort each in an outer Rayon task, binary-search its pivot splits, and write each sorted slice directly to its final partition bucket. WGS uses a segment-bounded packed-prefix seed by default for eligible dense byte texts: keys decide short prefixes, while equal-key groups retain the complete LCP merge-sort.
3. **Per-partition merge.** Load each partition's bucket, cascade 2-way LCP-enhanced merges over its sub-slices, and emit the resulting sorted positions through the caller's closure.

Emitting partitions in sequence produces the suffix array in lexicographic order.

## 3. External memory

`build_ext_mem` spills partition buckets to disk. Each merge loads one whole partition. With `n` selected positions and `p` balanced partitions, that is about `n/p` records per merge. If all selected suffixes compare equal, they can land in a single partition.

For a partition of `m` records, the merge workspace holds two position arrays and two LCP arrays of `m` entries each. A completed merge retains one position array until emission. Several merges can run at once.

With `T` Rayon workers, the default emitter collects up to `4 × T` partition results before calling the output callback. If `p ≤ 4 × T`, all sorted positions can be in memory together, even with balanced partitions. Ordered emission can release results earlier, but later partitions may still wait for earlier ones.

Also budget for the text, bucket metadata and phase-specific working buffers. Both streaming builders that accept explicit positions retain the input `Vec<u64>` through emission. The external filter builder keeps a bitmap and cumulative counts until the partition buckets are filled.

The bucket pool collapses the `p` logical partition buckets onto a small set of physical temp files (one per worker by default, capped at `p`) to keep kernel-level write contention bounded. Tuning knobs—subproblem count, working directory, physical file count, and LCP memoization policy—are on [`ExtMemOpts`](/caps-sa/reference/api/#extmemopts).

:::note[Positioned I/O]
The pooled bucket path uses positioned reads/writes (`pread`/`pwrite` on Unix, `seek_read`/`seek_write` on Windows) so many workers can share one file handle without a shared cursor. It is portable across Unix and Windows as of v0.6.1.
:::

## Geometric LCP memoization

Task-local external phase-1 sorts and phase-4 merges can remember exact long-LCP
intervals. A comparison between positions `a < b` lies on diagonal `b - a`.
Once a comparison proves that an interval on that diagonal matches and then
ends at a real mismatch, a later comparison starting inside the interval can
jump directly to its known endpoint.

The implementation keeps this optimization out of ordinary short comparisons:

1. Compare 256 symbols normally before consulting a table.
2. Admit only exact LCPs of at least 1,024 symbols.
3. Reuse intervals immediately in phase 1. Phase 4 starts lookup after 64
   entries or earlier for very long exact matches.
4. Cap each table at 4,096 entries.

Each eligible subarray shares one table across its final merges, including
those of separate packed groups. Phase 4 gives each partition its own
table. Each task or partition owns its writes and releases its table when
it finishes.

See [the API](/caps-sa/reference/api/#geometric-lcp-memoization) for settings.

## The SIMD LCP kernel

The sorter selects an LCP function pointer outside the comparison loop. On AVX-512BW CPUs, external phase 1 uses masked loads for the remaining bytes during sorting and pivot searches. Presampling and phase 4 keep the original tail routine. The dispatch ladder is **AVX-512BW hybrid → AVX2 → NEON → scalar**.

A single byte-level SIMD compare backs **every symbol width**: an AVX-512 byte-compare followed by `byte_lcp / size_of::<S>()` recovers the symbol-LCP for `u16`, `u32`, `[u8; 3]`, `u64`, and any other `Symbol`. Measured on a Zen 5 host this lifts the LCP function from ~200 ms scalar to **4–29 ms** across widths (7× on `u64` up to 45× on `u8` for a 1 M-symbol long-LCP microbenchmark).

## Generalized suffix arrays

To build a **generalized** SA over many sequences, concatenate the sequences and
provide a [`LimitProvider`](/caps-sa/reference/api/#limitprovider) that stops
comparisons at their boundaries. `SegmentedText` implements the common case;
custom providers can also define boundary ordering. This avoids widening the
alphabet with a distinct sentinel for every sequence.

For callers that can't afford the sentinel bytes, a [`LimitProvider`](/caps-sa/reference/api/#segmented-texts) lets the merge **stop LCP scans at segment boundaries** directly. `SegmentedText` carries the cumulative segment ends and automatically adds a compact coarse lookup directory for large segment collections; `PlainText` (the default) imposes no boundaries and monomorphizes to the same assembly as the un-segmented path.

## Reference

- Upstream C++ implementation: <https://github.com/jamshed/CaPS-SA>
- Paper: Khan et al., *CaPS-SA: A Practical Algorithm for Parallel Suffix Array Construction.* WABI 2023. <https://doi.org/10.4230/LIPIcs.WABI.2023.16>
