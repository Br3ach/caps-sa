//! Minimal CLI for benchmarking `caps-sa` against the upstream C++
//! reference. Matches a subset of `caps_sa <input> <output> [flags]`:
//!
//! ```text
//! caps_sa <input> <output> [--ext-mem | --in-mem-ss] [--subproblem-count N] [--threads N]
//! ```
//!
//! `<input>` is read as raw bytes. The output contains little-endian positions.
//! In-memory merge sort writes `u32` when all offsets fit and `u64` otherwise.
//! Both streaming modes write `u64` and include buffered writes in the build time.
//!
//! Build with `cargo build --release --example caps_sa`.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use caps_sa::{ExtMemOpts, build_ext_mem, build_in_memory, build_in_memory_sample_sort};

struct Args {
    input: PathBuf,
    output: PathBuf,
    ext_mem: bool,
    in_mem_ss: bool,
    subproblem_count: usize,
    threads: Option<usize>,
}

fn parse_args(mut argv: impl Iterator<Item = OsString>) -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut ext_mem = false;
    let mut in_mem_ss = false;
    let mut subproblem_count = 0;
    let mut threads = None;
    while let Some(arg) = argv.next() {
        match arg.to_str() {
            Some("--ext-mem") => ext_mem = true,
            Some("--in-mem-ss") => in_mem_ss = true,
            Some(flag @ ("--subproblem-count" | "--threads")) => {
                let n = argv
                    .next()
                    .and_then(|v| v.to_str()?.parse::<usize>().ok())
                    .ok_or_else(|| format!("{flag} expects a nonnegative integer"))?;
                if flag == "--threads" {
                    if n > rayon::max_num_threads() {
                        return Err(format!(
                            "--threads cannot exceed {}",
                            rayon::max_num_threads()
                        ));
                    }
                    threads = Some(n);
                } else {
                    subproblem_count = n;
                }
            }
            Some("--help" | "-h") => {
                let _ = writeln!(
                    io::stderr(),
                    "usage: caps_sa <input> <output> [--ext-mem | --in-mem-ss] \
                     [--subproblem-count N] [--threads N]"
                );
                process::exit(0);
            }
            _ => positional.push(arg),
        }
    }
    if positional.len() != 2 {
        return Err(format!(
            "expected 2 positional args (input, output), got {}",
            positional.len()
        ));
    }
    Ok(Args {
        input: PathBuf::from(&positional[0]),
        output: PathBuf::from(&positional[1]),
        ext_mem,
        in_mem_ss,
        subproblem_count,
        threads,
    })
}

fn open_input(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Keep the input handle live while opening the output. Deny only
        // write sharing, including writes through a different name.
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_DELETE: u32 = 4;
        options.share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
    }
    options.open(path)
}

// Consume the input handle so it closes before external sorting opens spill files.
#[cfg(windows)]
fn create_output(_input: fs::File, path: &Path) -> io::Result<fs::File> {
    // The input handle's sharing mode rejects aliases before truncation.
    fs::File::create(path)
}

#[cfg(unix)]
fn create_output(input: fs::File, path: &Path) -> io::Result<fs::File> {
    use std::os::unix::fs::MetadataExt;
    // Defer truncation until we have checked the actual open handles.
    let output = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    let dest = output.metadata()?;
    let src = input.metadata()?;
    if (src.dev(), src.ino()) == (dest.dev(), dest.ino()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "input and output refer to the same file",
        ));
    }
    if dest.is_file() {
        output.set_len(0)?;
    }
    Ok(output)
}

fn main() -> io::Result<()> {
    let args = parse_args(env::args_os().skip(1)).unwrap_or_else(|message| {
        let _ = writeln!(io::stderr(), "error: {message}");
        process::exit(2);
    });

    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .map_err(io::Error::other)?;
    }

    let read_start = Instant::now();
    let mut input = open_input(&args.input)?;
    let mut text = Vec::new();
    io::Read::read_to_end(&mut input, &mut text)?;
    let read_elapsed = read_start.elapsed();
    eprintln!(
        "read: n={} bytes in {:.3}s",
        text.len(),
        read_elapsed.as_secs_f64()
    );

    // Pick the narrowest index type that can address `text`. The
    // sample-sort paths (ext-mem and in-mem-ss) handle the u32/u64
    // dispatch internally and always emit u64; only the plain in-mem
    // merge-sort path needs to be widened/narrowed at this CLI layer.
    let use_u32 =
        u32::try_from(text.len().saturating_sub(1)).is_ok() && !args.ext_mem && !args.in_mem_ss;
    let n_entries: usize;
    let build_elapsed;
    let write_elapsed = if use_u32 {
        let build_start = Instant::now();
        let sa: Vec<u32> = build_in_memory(&text);
        build_elapsed = build_start.elapsed();
        n_entries = sa.len();
        eprintln!(
            "build: mode=in-mem(u32) n={n_entries} entries in {:.3}s",
            build_elapsed.as_secs_f64()
        );
        let write_start = Instant::now();
        let mut writer = BufWriter::new(create_output(input, &args.output)?);
        let mut buf = [0u8; 4];
        for v in &sa {
            buf.copy_from_slice(&v.to_le_bytes());
            writer.write_all(&buf)?;
        }
        writer.flush()?;
        write_start.elapsed()
    } else if args.ext_mem || args.in_mem_ss {
        // Stream the SA straight from caps-sa's emit closure to the
        // output file. Both sample-sort paths share this streaming
        // shape; the only difference is whether the working buckets
        // are disk-backed (ext-mem) or RAM-only (in-mem-ss).
        let opts = ExtMemOpts::default().subproblem_count(args.subproblem_count);
        let writer = std::cell::RefCell::new(BufWriter::new(create_output(input, &args.output)?));
        let mut count = 0usize;
        let mode_label = if args.ext_mem { "ext-mem" } else { "in-mem-ss" };
        let build_start = Instant::now();
        if args.ext_mem {
            build_ext_mem(&text, &opts, |pos| {
                count += 1;
                writer.borrow_mut().write_all(&pos.to_le_bytes())?;
                Ok(())
            })?;
        } else {
            build_in_memory_sample_sort(&text, &opts, |pos| {
                count += 1;
                writer.borrow_mut().write_all(&pos.to_le_bytes())?;
                Ok(())
            })?;
        }
        build_elapsed = build_start.elapsed();
        writer.borrow_mut().flush()?;
        n_entries = count;
        eprintln!(
            "build: mode={mode_label}(u64,stream) n={n_entries} entries in {:.3}s",
            build_elapsed.as_secs_f64()
        );
        std::time::Duration::ZERO
    } else {
        let _ = args.subproblem_count;
        let build_start = Instant::now();
        let sa: Vec<u64> = build_in_memory(&text);
        build_elapsed = build_start.elapsed();
        n_entries = sa.len();
        eprintln!(
            "build: mode=in-mem(u64) n={n_entries} entries in {:.3}s",
            build_elapsed.as_secs_f64()
        );
        let write_start = Instant::now();
        let mut writer = BufWriter::new(create_output(input, &args.output)?);
        let mut buf = [0u8; 8];
        for v in &sa {
            buf.copy_from_slice(&v.to_le_bytes());
            writer.write_all(&buf)?;
        }
        writer.flush()?;
        write_start.elapsed()
    };

    eprintln!("write: {:.3}s", write_elapsed.as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_counts() {
        let parse = |flag: &str, value: Option<OsString>| {
            let args = ["in", "out", flag].map(OsString::from);
            parse_args(args.into_iter().chain(value))
        };
        for flag in ["--threads", "--subproblem-count"] {
            assert!(parse(flag, None).is_err());
            for value in ["", "-1", "abc", &format!("{}0", usize::MAX)] {
                assert!(parse(flag, Some(value.into())).is_err());
            }
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStringExt;
                assert!(parse(flag, Some(OsString::from_vec(vec![0xff]))).is_err());
            }
        }
        let over = (rayon::max_num_threads() + 1).to_string();
        assert!(parse("--threads", Some(over.into())).is_err());
        let args = ["in", "out", "--threads", "0", "--subproblem-count", "2"];
        let args = parse_args(args.into_iter().map(OsString::from)).unwrap();
        assert_eq!(args.threads, Some(0));
        assert_eq!(args.subproblem_count, 2);
    }

    #[test]
    fn refuses_input_aliases_and_truncates_distinct_outputs() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("input");
        let alias = dir.path().join("alias");
        let distinct = dir.path().join("output");
        fs::write(&source, b"banana")?;
        fs::hard_link(&source, &alias)?;
        fs::write(&distinct, b"old content")?;
        assert!(create_output(open_input(&source)?, &source).is_err());
        assert!(create_output(open_input(&source)?, &alias).is_err());
        #[cfg(unix)]
        {
            let link = dir.path().join("link");
            std::os::unix::fs::symlink(&source, &link)?;
            assert!(create_output(open_input(&source)?, &link).is_err());
        }
        assert_eq!(fs::read(&source)?, b"banana");
        let output = create_output(open_input(&source)?, &distinct)?;
        assert_eq!(output.metadata()?.len(), 0);
        Ok(())
    }
}
