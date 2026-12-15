---
title: CLI parameters
description: Every flag accepted by the caps_sa command-line example.
---

The `caps_sa` example reads a file as raw bytes, builds its suffix array, and writes the result to disk. Build it with `cargo build --release --example caps_sa`.

## Usage

```text
caps_sa <input> <output> [--ext-mem | --in-mem-ss] [--subproblem-count N] [--threads N]
```

Two positional arguments are required.

The output must be a different file from the input. Existing output files are truncated. An I/O error can leave a partial output.
Both count options require a nonnegative integer. A missing, malformed or out-of-range value exits with status 2. Thread counts above the Rayon limit are rejected. If the system cannot start the requested workers, the CLI exits with status 1.

## Positional arguments

| Argument | Description |
| --- | --- |
| `<input>` | Path to the input file, read as a raw byte string (each byte is one `u8` symbol). |
| `<output>` | Path the suffix array is written to, as a packed little-endian integer array. |

The default in-memory merge sort writes `u32[]` for inputs up to and including 4 GiB and `u64[]` for larger inputs. Both sample-sort modes always write `u64[]`.

## Options

| Flag | Default | Description |
| --- | --- | --- |
| `--ext-mem` | off | Use the **external-memory** sample-sort: working buckets spill to disk, the SA streams to `<output>`, peak RAM stays bounded. Best for genome-scale inputs. |
| `--in-mem-ss` | off | Use the **in-memory sample-sort**: same streaming shape as `--ext-mem`, but buckets stay in RAM. Useful when disk is the bottleneck and you have the memory. |
| `--subproblem-count N` | `0` (auto) | Number of subproblems `p` for the sample-sort paths. `0` targets ~65,536 positions per subarray, bounded by the worker count and 8,192. Only meaningful with `--ext-mem` / `--in-mem-ss`. |
| `--threads N` | Rayon default | Set the worker count. Omit this flag or pass `0` to let Rayon choose, respecting `RAYON_NUM_THREADS`. |
| `-h`, `--help` | — | Print usage and exit. |

The default is an in-memory parallel merge sort. If both sample-sort flags are supplied, `--ext-mem` takes precedence.

## Examples

```bash
# In-memory, default worker count
./target/release/examples/caps_sa reads.bin reads.sa

# External-memory, 32 threads, explicit subproblem count
./target/release/examples/caps_sa hg38.bin hg38.sa --ext-mem --threads 32 --subproblem-count 128

# In-memory sample-sort on a RAM-rich host
./target/release/examples/caps_sa reads.bin reads.ss.sa --in-mem-ss --threads 16
```

## Output on stderr

Each input byte contributes one suffix position. The default mode times
sorting and writing separately, including the final flush in write time.
Both streaming modes include buffered writes in build time and report
zero write time. Their build timer excludes opening the output file and the
final flush.

```text
read: n=60 bytes in 0.000s
build: mode=ext-mem(u64,stream) n=60 entries in 0.001s
write: 0.000s
```

For programmatic use, the library entry points behind these flags are documented in the [Library API](/caps-sa/reference/api/).
