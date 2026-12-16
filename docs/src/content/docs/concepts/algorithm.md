---
title: The algorithm
description: How CaPS-SA builds a suffix array — LCP-enhanced merge, sample sort, and the external-memory pipeline.
---

caps-sa is a Rust port of **CaPS-SA** (Khan et al., WABI 2023). This page sketches the LCP-enhanced merge, sample-sort wrapper, streaming external-memory pipeline, and optional reuse of exact long-LCP intervals.

## 1. LCP-enhanced merge

The in-memory kernel is a **parallel merge-sort** over suffix positions. The trick is in the two-way merge: an **LCP array** travels alongside each sorted run, recording the longest common prefix between each suffix and its predecessor in that run.

When merging two runs, the carried LCPs let the merge decide the order of the two front candidates in **`O(1)` in two of three cases**, falling back to a symbol-by-symbol scan only when the carried LCP exactly equals the current boundary. This is what avoids the `O(n²)` blow-up of a naive suffix comparison sort on repetitive text. The three-case analysis lives in `src/sample_sort.rs::merge`.

When a fallback scan *is* needed, it runs through the **SIMD LCP fast path** (see below).

## 2. Sample sort

For inputs too large for a single merge-sort pass, caps-sa wraps the kernel in a **sample sort**. The in-memory path uses the conventional four stages; the external path fuses the first three to avoid a complete intermediate spill. With `p` subproblems:

1. **Presample pivots.** Sort a small deterministic position sample and pick `p − 1` evenly-spaced pivots. These define `p` partition ranges that together cover the whole SA.
2. **Sort + distribute.** Split positions into `p` subarrays. Sort each in an outer Rayon task, binary-search its pivot splits, and write each sorted slice directly to its final partition bucket. Eligible byte texts may opt into a segment-bounded packed-prefix seed: keys decide short prefixes, while equal-key groups retain the complete LCP merge-sort.
3. **Per-partition merge.** Load each partition's bucket, cascade 2-way LCP-enhanced merges over its sub-slices, and emit the resulting sorted positions through the caller's closure.

Emitting partitions in sequence produces the suffix array in lexicographic order.

## 3. External memory

`build_ext_mem` spills partition buckets to disk. Each merge loads one whole partition. With `n` selected positions and `p` balanced partitions, that is about `n/p` records per merge. If all selected suffixes compare equal, they can land in a single partition.

For a partition of `m` records, the merge workspace holds two position arrays and two LCP arrays of `m` entries each. A completed merge retains one position array until emission. Several merges can run at once.

With `T` Rayon workers, the default emitter collects up to `4 × T` partition results before calling the output callback. If `p ≤ 4 × T`, all sorted positions can be in memory together, even with balanced partitions. Ordered emission can release results earlier, but later partitions may still wait for earlier ones.

Also budget for the text, bucket metadata and phase-specific working buffers. Both streaming builders that accept explicit positions retain the input `Vec<u64>` through emission. The external filter builder keeps a bitmap and cumulative counts until the partition buckets are filled.

The bucket pool collapses the `p` logical partition buckets onto a small set of physical temp files (one per worker by default) to keep kernel-level write contention bounded. Tuning knobs—subproblem count, working directory, physical file count, packed-prefix seed, and LCP memoization policy—are on [`ExtMemOpts`](/caps-sa/reference/api/#extmemopts).

:::note[Positioned I/O]
The pooled bucket path uses positioned reads/writes (`pread`/`pwrite` on Unix, `seek_read`/`seek_write` on Windows) so many workers can share one file handle without a shared cursor. It is portable across Unix and Windows as of v0.6.1.
:::

## Geometric LCP memoization

The external-memory phase-4 merge can optionally remember exact long-LCP
intervals. A comparison between positions `a < b` lies on diagonal `b - a`.
Once a comparison proves that an interval on that diagonal matches and then
ends at a real mismatch, a later comparison starting inside the interval can
jump directly to its known endpoint.

The implementation keeps this optimization out of ordinary short comparisons:

1. compare 256 symbols normally before consulting a table;
2. admit only exact LCPs of at least 1,024 symbols;
3. activate lookup only after a partition has learned 64 entries; and
4. cap each partition-local table at 4,096 entries.

Tables belong to individual partition cascades, so there is no cross-thread
write contention and their lifetime is naturally bounded. The policy is off by
default because its value depends on the input's repeated-context structure.
See [Geometric LCP memoization](/caps-sa/concepts/geometric-memoization/) for
the API, evidence, and selection guidance.

## The SIMD LCP kernel

Every path shares one LCP routine, selected once per build via `LcpDispatch::detect()` and threaded into the inner loop as a function pointer — no per-call feature detection. The dispatch ladder is **AVX-512BW hybrid → AVX2 → NEON → scalar**.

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
