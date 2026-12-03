#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]

use caps_sa::{ExtMemOpts, build_ext_mem_for_positions};
use std::ffi::c_void;
use std::fs;
use std::io;
use std::path::Path;
use std::ptr;
use std::slice;
use std::thread;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 2;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_NORESERVE: i32 = 0x4000;
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

struct SparseMapping {
    ptr: *mut u8,
    len: usize,
}

impl SparseMapping {
    fn new(len: usize) -> io::Result<Self> {
        // SAFETY: these constants are the Linux x86-64 ABI values selected by
        // the crate-level cfg. The anonymous mapping is demand-paged and this
        // owner keeps it alive until `munmap` in `Drop`.
        let mapped = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                -1,
                0,
            )
        };
        if mapped == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        if mapped.is_null() {
            // SAFETY: a null pointer can still be a successful POSIX mapping,
            // but Rust slices require a non-null pointer even when mapped.
            let _ = unsafe { munmap(mapped, len) };
            return Err(io::Error::other("mmap returned a null address"));
        }
        Ok(Self {
            ptr: mapped.cast(),
            len,
        })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the successful anonymous mapping covers exactly `self.len`
        // zero-initialized bytes and remains exclusively borrowed here.
        unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: the successful mapping covers exactly `self.len` initialized
        // bytes and remains valid for the returned shared borrow.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for SparseMapping {
    fn drop(&mut self) {
        // SAFETY: this is the exact pointer and length returned by `mmap`, and
        // `SparseMapping` owns the mapping and unmaps it exactly once.
        let result = unsafe { munmap(self.ptr.cast(), self.len) };
        assert_eq!(result, 0, "munmap failed: {}", io::Error::last_os_error());
    }
}

fn assert_empty(path: &Path) {
    assert!(
        fs::read_dir(path)
            .expect("read work directory")
            .next()
            .is_none(),
        "work directory was not cleaned: {}",
        path.display()
    );
}

fn collect(text: &[u8], positions: &[u64], work_dir: &Path, ordered: bool) -> Vec<u64> {
    let options = ExtMemOpts::with_work_dir(work_dir)
        .max_context(4)
        .subproblem_count(4)
        .physical_file_count(2)
        .ordered_phase4_emit(ordered);
    let caller = thread::current().id();
    let mut callback_thread_ok = true;
    let mut output = Vec::with_capacity(positions.len());
    build_ext_mem_for_positions(text, positions.to_vec(), &options, |position| {
        callback_thread_ok &= thread::current().id() == caller;
        output.push(position);
        Ok(())
    })
    .expect("build sparse u64 suffix subset");
    assert!(callback_thread_ok, "callback moved off the caller thread");
    assert_empty(work_dir);
    output
}

#[test]
fn positions_above_u32_round_trip_on_all_emission_routes() {
    const TOTAL: usize = 64;
    const PER_REGION: usize = TOTAL / 2;
    const STRIDE: u64 = 8;
    const RANK_MULTIPLIER: u32 = 61;

    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("initialize two-worker global Rayon pool");

    let fixture = tempfile::tempdir().expect("create sparse fixture directory");
    let default_work = fixture.path().join("default");
    let helper_work = fixture.path().join("helper");
    let caller_work = fixture.path().join("caller");
    for path in [&default_work, &helper_work, &caller_work] {
        fs::create_dir(path).expect("create work directory");
    }

    let two_pow_32 = u32::MAX as u64 + 1;
    let high_base = two_pow_32 + 17;
    let text_len_u64 = high_base + (PER_REGION as u64 - 1) * STRIDE + 4;
    let text_len = usize::try_from(text_len_u64).expect("64-bit usize");
    assert!(text_len > u32::MAX as usize + 1);

    let mut positions = Vec::with_capacity(TOTAL);
    positions.extend((0..PER_REGION).map(|index| index as u64 * STRIDE));
    positions.extend((0..PER_REGION).map(|index| high_base + index as u64 * STRIDE));

    let mut ranked = Vec::with_capacity(TOTAL);
    let mut mapping = match SparseMapping::new(text_len) {
        Ok(mapping) => mapping,
        Err(error) if error.raw_os_error() == Some(12) => {
            eprintln!("skipping u64 position regression: insufficient virtual address space");
            return;
        }
        Err(error) => panic!("map sparse text: {error}"),
    };
    {
        let text = mapping.as_mut_slice();
        for (index, &position) in positions.iter().enumerate() {
            let rank = (index as u32 * RANK_MULTIPLIER) % TOTAL as u32;
            text[position as usize..position as usize + 4].copy_from_slice(&rank.to_be_bytes());
            ranked.push((rank, position));
        }
    }

    ranked.sort_unstable_by_key(|&(rank, _)| rank);
    assert!(ranked.windows(2).all(|pair| pair[0].0 < pair[1].0));
    let expected: Vec<u64> = ranked.iter().map(|&(_, position)| position).collect();

    let text = mapping.as_slice();
    assert_eq!(
        collect(text, &positions, &default_work, false),
        expected,
        "default emission truncated or reordered a u64 position"
    );
    assert_eq!(
        collect(text, &positions, &helper_work, true),
        expected,
        "ordered helper truncated or reordered a u64 position"
    );

    let caller_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("create caller Rayon pool");
    let caller_output = caller_pool.install(|| collect(text, &positions, &caller_work, true));
    assert_eq!(
        caller_output, expected,
        "ordered caller pool truncated or reordered a u64 position"
    );
    assert!(
        expected.iter().any(|&position| position > two_pow_32),
        "fixture did not include a position strictly above 2^32"
    );
}
