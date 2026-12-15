---
title: The algorithm
description: How CaPS-SA builds a suffix array — LCP-enhanced merge, sample sort, and the external-memory pipeline.
---

caps-sa is a Rust port of **CaPS-SA** (Khan et al., WABI 2023). This page sketches the LCP-enhanced merge, sample-sort wrapper, streaming external-memory pipeline, and optional reuse of exact long-LCP intervals.

## 1. LCP-enhanced merge

The in-memory kernel is a **parallel merge-sort** over suffix positions. The trick is in the two-way merge: an **LCP array** travels alongside each sorted run, recording the longest common prefix between each suffix and its predecessor in that run.

The merge compares two LCP lengths. When they differ, it can choose the next suffix in constant time. When they match, the kernel may need to scan more symbols. See `merge` in `src/sample_sort.rs`.

Long repeats can still require quadratic work. Consider a text of identical bytes with power-of-two length `n ≥ 2`. With default, unbounded comparisons, the first round of ordinary merge sort alone compares `n/2` pairs with matching lengths `n−1, n−3, …, 1`. That adds up to `n²/4` matching symbols.

## 2. Sample sort

For inputs too large for a single merge-sort pass, caps-sa wraps the kernel in a **sample sort**. The in-memory path uses the conventional four stages; the external path fuses the first three to avoid a complete intermediate spill. With `p` subproblems:

1. **Presample pivots.** Sort a small deterministic position sample and pick `p − 1` evenly-spaced pivots. These define `p` partition ranges that together cover the whole SA.
2. **Sort + distribute.** Split positions into `p` subarrays. Sort each in an outer Rayon task, binary-search its pivot splits, and write each sorted slice directly to its final partition bucket. Eligible byte texts may opt into a segment-bounded packed-prefix seed: keys decide short prefixes, while equal-key groups retain the complete LCP merge-sort.
3. **Per-partition merge.** Load each partition's bucket, cascade 2-way LCP-enhanced merges over its sub-slices, and emit the resulting sorted positions through the caller's closure.

Emitting the partitions in order yields the full SA in lexicographic order.

## 3. External memory

The external-memory path (`build_ext_mem`) spills partition buckets to disk. Each merge loads one partition into memory. For `n` selected positions and `p` balanced partitions, that is about `n/p` records per merge. Equal suffixes can put all `n` records in one partition.

Several merges can run at once. Completed partitions can also wait in memory for earlier ones to be emitted. With few partitions, even a balanced build can hold all results at once. When sizing a build, include the text, the position source, bucket metadata and the working buffers for each phase. The explicit subset builders retain the input `Vec<u64>` through emission, including duplicates. The filter builder uses a bitmap and a rank index instead.

The bucket pool maps the `p` partitions to temporary files. By default it opens one file per worker, up to `p` files. Smaller pools can reduce file descriptor usage. See [`ExtMemOpts`](/caps-sa/reference/api/#extmemopts).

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

For symbols of nonzero size, divide the matching byte count by the symbol size to recover the number of complete matching symbols. Zero-sized symbols have no bytes to compare. The kernel uses the shorter remaining length, bounded by the context limit.

## Generalized suffix arrays

To build a **generalized** SA, concatenate the sequences and provide a [`LimitProvider`](/caps-sa/reference/api/#segmented-texts) that stops comparisons at their boundaries. `SegmentedText` uses cumulative ends and adds a coarse directory for large collections. Custom providers can also define how segment ends sort.

## Reference

- Upstream C++ implementation: <https://github.com/jamshed/CaPS-SA>
- Paper: Khan et al., *CaPS-SA: A Practical Algorithm for Parallel Suffix Array Construction.* WABI 2023. <https://doi.org/10.4230/LIPIcs.WABI.2023.16>
