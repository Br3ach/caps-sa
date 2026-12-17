---
title: Quick start
description: Build your first suffix array with the caps-sa library and the caps_sa CLI.
---

## Library: in-memory

The simplest entry point. Pass a byte slice, get back its lexicographic suffix array. The index type is generic — pick `u32`, `u64`, or `usize`:

```rust
use caps_sa::build_in_memory;

let text = b"banana";
let sa: Vec<u32> = build_in_memory(text);

assert_eq!(sa, vec![5, 3, 1, 0, 4, 2]);
// suffixes in lex order: "a", "ana", "anana", "banana", "na", "nana"
```

The result is a *standard* lexicographic suffix array with the "shorter suffix sorts first" tie-break (as if `text` is followed by a symbol smaller than every other).

## Library: external-memory, streaming

The external builder emits positions in lexicographic order. This example
requires a fresh `sa.bin` and checks the final buffered write with `flush()`.
A build or flush error can leave the new file incomplete. Examples using
`?` assume a function returning `std::io::Result<()>`.

```rust
use caps_sa::{ExtMemOpts, build_ext_mem};
use std::io::Write;

let text = std::fs::read("genome.bin")?;
let opts = ExtMemOpts::default();

let mut out = std::io::BufWriter::new(std::fs::File::create_new("sa.bin")?);
build_ext_mem(&text, &opts, |sa_pos| {
    out.write_all(&sa_pos.to_le_bytes())   // u64, little-endian
})?;
out.flush()?;
```

### Optional: reuse repeated long contexts

For inputs with many long repeated contexts, opt into geometric LCP
memoization for phase 4 merges. Development builds can also reuse matches
in task-local external phase 1 sorts.

```rust
use caps_sa::{ExtMemOpts, LcpMemoizationPolicy};

let opts = ExtMemOpts::default()
    .lcp_memoization(LcpMemoizationPolicy::geometric());

// Optional on the development branch. Unavailable in 0.7.0.
// let opts = opts.phase1_memoization(true);
```

Phase 1 reuse is off by default and requires the geometric policy. Packing
is independent. A task can reuse the first exact interval across packed
groups. Phase 4 waits for each partition to learn enough intervals. See
[the API](/caps-sa/reference/api/#geometric-lcp-memoization) for settings.

## Library: sort only a subset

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

## CLI

Build the example binary and choose a fresh output path for each run.
The CLI writes little-endian suffix positions and reports timings on stderr.

```bash
cargo build --release --example caps_sa

# in-memory (default) — good for small/medium inputs
./target/release/examples/caps_sa input.bin input.sa

# external-memory, 16 threads — for genome-scale inputs
./target/release/examples/caps_sa input.bin input.ext.sa --ext-mem --threads 16
```

See the [CLI parameters](/caps-sa/reference/cli/) and the [Library API](/caps-sa/reference/api/) for the complete surface.
