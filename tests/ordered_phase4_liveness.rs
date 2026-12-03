use caps_sa::{
    BuildError, ExtMemOpts, build_ext_mem, build_in_memory_sample_sort, try_build_ext_mem,
};
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::tempdir;

const CHILD_CASE: &str = "CAPS_SA_ORDERED_LIVENESS_CHILD";
const CHILD_WORK_DIR: &str = "CAPS_SA_ORDERED_LIVENESS_WORK_DIR";
const POOL_TEST: &str = "ordered_emit_completes_in_saturated_global_pool";
const PANIC_TEST: &str = "ordered_emit_propagates_callback_panic_without_hanging";
const HELPER_REENTRY_TEST: &str = "ordered_helper_allows_callback_to_reenter_rayon";

fn deterministic_text(len: usize) -> Vec<u8> {
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0x0f) as u8
        })
        .collect()
}

fn brute_force_sa(text: &[u8]) -> Vec<u64> {
    let mut sa: Vec<u64> = (0..text.len() as u64).collect();
    sa.sort_unstable_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
    sa
}

fn ordered_options(work_dir: &Path, subproblems: usize) -> ExtMemOpts {
    ExtMemOpts::default()
        .subproblem_count(subproblems)
        .physical_file_count(1)
        .work_dir(work_dir)
        .ordered_phase4_emit(true)
}

fn run_isolated(test_name: &str, case: &str) {
    let work_dir = tempdir().expect("parent-owned child work directory");
    let completion = work_dir.path().join("completed");
    let mut child = Command::new(std::env::current_exe().expect("test executable path"))
        .args(["--exact", test_name, "--nocapture"])
        .env(CHILD_CASE, case)
        .env(CHILD_WORK_DIR, work_dir.path())
        .env("RUST_TEST_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn isolated liveness test");

    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(status) = child.try_wait().expect("poll isolated liveness test") {
            assert!(
                status.success(),
                "isolated {case} case failed with {status}"
            );
            let acknowledged = fs::read_to_string(&completion)
                .expect("isolated child did not acknowledge completion");
            assert_eq!(acknowledged, case, "isolated child acknowledged wrong case");
            return;
        }
        if Instant::now() >= deadline {
            child.kill().expect("kill hung isolated liveness test");
            let _ = child.wait();
            panic!("isolated {case} case exceeded 20 seconds");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn child_work_dir() -> PathBuf {
    std::env::var_os(CHILD_WORK_DIR)
        .map(PathBuf::from)
        .expect("parent-owned child work directory")
}

fn acknowledge_child(case: &str) {
    fs::write(child_work_dir().join("completed"), case)
        .expect("write isolated child completion acknowledgement");
}

fn run_saturated_pool_case(worker_count: usize) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(worker_count)
        .build_global()
        .expect("initialize isolated global Rayon pool");

    let text = deterministic_text(4096);
    let expected = brute_force_sa(&text);
    let barrier = Arc::new(Barrier::new(worker_count));
    let (done_tx, done_rx) = mpsc::channel();

    for worker_index in 0..worker_count {
        let text = text.clone();
        let expected = expected.clone();
        let barrier = Arc::clone(&barrier);
        let done_tx = done_tx.clone();
        let work_dir = child_work_dir().join(format!("pool-worker-{worker_index}"));
        fs::create_dir(&work_dir).expect("create child worker directory");
        rayon::spawn(move || {
            let opts = ordered_options(&work_dir, 32);
            let mut observed = Vec::with_capacity(text.len());
            let initiating_thread = thread::current().id();
            let mut callback_thread_ok = true;
            let mut reentered_rayon = false;
            barrier.wait();
            let result = build_ext_mem(&text, &opts, |pos| {
                callback_thread_ok &= thread::current().id() == initiating_thread;
                if !reentered_rayon {
                    let (left, right) = rayon::join(|| 1usize, || 2usize);
                    reentered_rayon = left + right == 3;
                }
                observed.push(pos);
                Ok(())
            });
            let outcome = match result {
                Ok(()) if observed != expected => {
                    Err("ordered suffix stream differed from brute force".to_owned())
                }
                Ok(()) if !callback_thread_ok => {
                    Err("callback moved off the initiating thread".to_owned())
                }
                Ok(()) if !reentered_rayon => {
                    Err("callback could not re-enter the initiating Rayon pool".to_owned())
                }
                Ok(()) => Ok(()),
                Err(err) => Err(format!("ordered build failed: {err}")),
            };
            let _ = done_tx.send(outcome);
        });
    }
    drop(done_tx);

    for _ in 0..worker_count {
        let outcome = done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("ordered build did not complete from saturated Rayon pool");
        outcome.expect("ordered build result");
    }
}

#[test]
fn ordered_emit_completes_in_saturated_global_pool() {
    match std::env::var(CHILD_CASE).ok().as_deref() {
        Some("pool-one") => {
            run_saturated_pool_case(1);
            acknowledge_child("pool-one");
        }
        Some("pool-two") => {
            run_saturated_pool_case(2);
            acknowledge_child("pool-two");
        }
        Some(other) => panic!("unexpected isolated case {other}"),
        None => {
            run_isolated(POOL_TEST, "pool-one");
            run_isolated(POOL_TEST, "pool-two");
        }
    }
}

fn run_helper_reentry_case() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("initialize isolated global Rayon pool");

    let text = deterministic_text(200_000);
    let expected = brute_force_sa(&text);
    let opts = ordered_options(&child_work_dir(), 32);
    let initiating_thread = thread::current().id();
    let mut callback_thread_ok = true;
    let mut reentered_rayon = false;
    let mut observed = Vec::with_capacity(text.len());

    build_ext_mem(&text, &opts, |position| {
        callback_thread_ok &= thread::current().id() == initiating_thread;
        if !reentered_rayon {
            let (left, right) = rayon::join(|| 1usize, || 2usize);
            reentered_rayon = left + right == 3;
        }
        observed.push(position);
        Ok(())
    })
    .expect("standalone ordered build");

    assert!(
        callback_thread_ok,
        "callback moved off the initiating thread"
    );
    assert!(reentered_rayon, "callback could not re-enter Rayon");
    assert_eq!(observed, expected, "ordered suffix stream differed");
}

#[test]
fn ordered_helper_allows_callback_to_reenter_rayon() {
    match std::env::var(CHILD_CASE).ok().as_deref() {
        Some("helper-reentry") => {
            run_helper_reentry_case();
            acknowledge_child("helper-reentry");
        }
        Some(other) => panic!("unexpected isolated case {other}"),
        None => run_isolated(HELPER_REENTRY_TEST, "helper-reentry"),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CallbackPanic;

fn run_callback_panic_case() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("initialize isolated global Rayon pool");

    let text = deterministic_text(200_000);
    let opts = ordered_options(&child_work_dir(), 32);
    let calls = Rc::new(Cell::new(0usize));
    let callback_calls = Rc::clone(&calls);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = build_ext_mem(&text, &opts, |_pos| -> std::io::Result<()> {
            callback_calls.set(callback_calls.get() + 1);
            std::panic::panic_any(CallbackPanic);
        });
    }))
    .expect_err("callback panic should leave the builder");

    assert_eq!(calls.get(), 1, "callback ran again after panicking");
    assert_eq!(panic.downcast_ref::<CallbackPanic>(), Some(&CallbackPanic));
}

fn run_callback_panic_from_worker_case() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("initialize isolated global Rayon pool");

    let text = deterministic_text(200_000);
    let work_dir = child_work_dir();
    let (done_tx, done_rx) = mpsc::channel();
    rayon::spawn(move || {
        let opts = ordered_options(&work_dir, 32);
        let calls = Rc::new(Cell::new(0usize));
        let callback_calls = Rc::clone(&calls);
        let initiating_thread = thread::current().id();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = build_ext_mem(&text, &opts, |_pos| -> std::io::Result<()> {
                assert_eq!(thread::current().id(), initiating_thread);
                callback_calls.set(callback_calls.get() + 1);
                std::panic::panic_any(CallbackPanic);
            });
        }))
        .expect_err("callback panic should leave the builder");
        let outcome =
            calls.get() == 1 && panic.downcast_ref::<CallbackPanic>() == Some(&CallbackPanic);
        let _ = done_tx.send(outcome);
    });

    assert!(
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("worker callback panic did not complete"),
        "worker callback panic payload or call count changed"
    );
}

#[test]
fn ordered_emit_propagates_callback_panic_without_hanging() {
    match std::env::var(CHILD_CASE).ok().as_deref() {
        Some("callback-panic") => {
            run_callback_panic_case();
            acknowledge_child("callback-panic");
        }
        Some("callback-panic-worker") => {
            run_callback_panic_from_worker_case();
            acknowledge_child("callback-panic-worker");
        }
        Some(other) => panic!("unexpected isolated case {other}"),
        None => {
            run_isolated(PANIC_TEST, "callback-panic");
            run_isolated(PANIC_TEST, "callback-panic-worker");
        }
    }
}

fn collect_ext_mem(text: &[u8], ordered: bool, subproblems: usize) -> Vec<u64> {
    let dir = tempdir().expect("temporary build directory");
    let opts = ExtMemOpts::default()
        .subproblem_count(subproblems)
        .physical_file_count(1)
        .work_dir(dir.path())
        .ordered_phase4_emit(ordered);
    let mut observed = Vec::with_capacity(text.len());
    build_ext_mem(text, &opts, |pos| {
        observed.push(pos);
        Ok(())
    })
    .expect("external-memory suffix array");
    observed
}

fn collect_in_memory_sample_sort(text: &[u8], ordered: bool, subproblems: usize) -> Vec<u64> {
    let opts = ExtMemOpts::default()
        .subproblem_count(subproblems)
        .ordered_phase4_emit(ordered);
    let mut observed = Vec::with_capacity(text.len());
    build_in_memory_sample_sort(text, &opts, |pos| {
        observed.push(pos);
        Ok(())
    })
    .expect("in-memory sample-sort suffix array");
    observed
}

#[test]
fn ordered_emit_matches_default_and_brute_force() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .expect("local Rayon pool");
    pool.install(|| {
        let repetitive: Vec<u8> = (0..4096)
            .map(|i| b"ACGTACGTACGTN"[(i * 7 + i / 31) % 13])
            .collect();
        for text in [b"".as_slice(), b"G".as_slice(), repetitive.as_slice()] {
            let expected = brute_force_sa(text);
            let default = collect_ext_mem(text, false, 17);
            let ordered = collect_ext_mem(text, true, 17);
            assert_eq!(default, expected);
            assert_eq!(ordered, expected);
        }

        let text = b"mississippi_mississippi";
        let expected = brute_force_sa(text);
        let default = collect_in_memory_sample_sort(text, false, 11);
        let ordered = collect_in_memory_sample_sort(text, true, 11);
        assert_eq!(default, expected);
        assert_eq!(ordered, expected);
    });
}

#[derive(Debug, PartialEq, Eq)]
struct EmitError {
    position: u64,
    marker: Rc<()>,
}

#[test]
fn ordered_emit_preserves_non_send_error_and_stops_callbacks() {
    let text = deterministic_text(4096);
    let dir = tempdir().expect("temporary build directory");
    let opts = ordered_options(dir.path(), 32);
    let calls = Rc::new(Cell::new(0usize));
    let callback_calls = Rc::clone(&calls);
    let marker = Rc::new(());
    let expected_marker = Rc::clone(&marker);

    let error = try_build_ext_mem(&text, &opts, |position| {
        callback_calls.set(callback_calls.get() + 1);
        Err(EmitError {
            position,
            marker: Rc::clone(&marker),
        })
    })
    .expect_err("callback error should leave the builder");

    let BuildError::Emit(error) = error else {
        panic!("expected callback error");
    };
    assert_eq!(
        calls.get(),
        1,
        "callback ran again after returning an error"
    );
    assert!(Rc::ptr_eq(&error.marker, &expected_marker));
}
