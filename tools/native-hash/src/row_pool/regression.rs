use super::{NativeRowPool, tests::wait_for_idle_workers};
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::PoisonError;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const CHILD_TEST: &str = "row_pool::regression::row_pool_watchdog_child";
const CHILD_MODE: &str = "PRISM_ROW_POOL_WATCHDOG_CHILD_MODE";
const COMPLETED: &str = "row pool generations and parked shutdown completed";
const WAKE_SUPPRESSED: &str =
    "row pool dispatch reached its caller with the worker wake suppressed";
const CHILD_ALLOWANCE: Duration = Duration::from_secs(15);
const MISSED_WAKE_OBSERVATION: Duration = Duration::from_secs(1);
const GENERATIONS: usize = 128;
const SLOTS: usize = 32;
const POISON: usize = usize::MAX;

#[test]
fn alternating_generations_detect_late_writes_and_missed_wakes() -> io::Result<()> {
    check_child(false)?;
    check_child(true)
}

#[test]
#[ignore = "run by the external row pool watchdog"]
fn row_pool_watchdog_child() -> io::Result<()> {
    match std::env::var(CHILD_MODE).as_deref() {
        Ok("generations") => {
            exercise_generations(NativeRowPool::new(4)?);
            exercise_generations(NativeRowPool::new_with_early_park(4)?);
            write_marker(COMPLETED)
        }
        Ok("missed-wake") => exercise_missed_wake(),
        _ => Ok(()),
    }
}

fn exercise_generations(pool: NativeRowPool) {
    let buffers: [[AtomicUsize; SLOTS]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| AtomicUsize::new(POISON)));
    let task_counts = [2, 4, 13, SLOTS];
    let task_count = |generation: usize| task_counts[(generation - 1) % task_counts.len()];
    for generation in 1..=GENERATIONS {
        if generation % 16 == 1 {
            wait_for_idle_workers(&pool);
        }
        let tasks = task_count(generation);
        let current = &buffers[generation % 2];
        for slot in current {
            slot.store(POISON, Ordering::Relaxed);
        }
        // Atomic slots let the test observe duplicate / late writes without
        // adding unsynchronized access to the fixture's output buffers.
        pool.dispatch(tasks, |index| {
            let value = generation * SLOTS + index;
            assert_eq!(
                current[index].swap(value, Ordering::Relaxed),
                POISON,
                "generation {generation}, task {index} wrote an already populated slot"
            );
        });
        check_buffer(current, generation, tasks);
        if generation > 1 {
            let previous = generation - 1;
            check_buffer(&buffers[previous % 2], previous, task_count(previous));
        }
    }
    wait_for_idle_workers(&pool);
    drop(pool);
    for generation in (GENERATIONS - 1)..=GENERATIONS {
        check_buffer(&buffers[generation % 2], generation, task_count(generation));
    }
}

fn check_buffer(buffer: &[AtomicUsize; SLOTS], generation: usize, tasks: usize) {
    for (index, slot) in buffer.iter().enumerate() {
        let expected = if index < tasks {
            generation * SLOTS + index
        } else {
            POISON
        };
        assert_eq!(
            slot.load(Ordering::Relaxed),
            expected,
            "generation {generation}, slot {index}"
        );
    }
}

fn exercise_missed_wake() -> io::Result<()> {
    let pool = NativeRowPool::new_with_early_park(2)?;
    wait_for_idle_workers(&pool);
    let worker = &pool.shared.worker_sleeps[0];
    {
        // Idle registration happens under this mutex. Acquiring it confirms
        // that the worker has released it to wait on its condition variable.
        let _guard = worker.lock.lock().unwrap_or_else(PoisonError::into_inner);
        assert!(worker.sleeping.load(Ordering::Acquire));
        worker.suppress_wake.store(true, Ordering::Relaxed);
    }
    pool.dispatch(2, |index| {
        assert_eq!(index, 1, "the worker with the omitted wake ran a task");
        assert!(write_marker(WAKE_SUPPRESSED).is_ok());
    });
    Err(io::Error::other(
        "dispatch completed with a worker wake suppressed",
    ))
}

fn write_marker(marker: &str) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "\n{marker}")?;
    stdout.flush()
}

fn check_child(suppress_wake: bool) -> io::Result<()> {
    let deadline = Instant::now() + CHILD_ALLOWANCE;
    let mode = if suppress_wake {
        "missed-wake"
    } else {
        "generations"
    };
    let mut child = SupervisedChild(
        Command::new(std::env::current_exe()?)
            .args(["--ignored", "--exact", CHILD_TEST, "--nocapture"])
            .env(CHILD_MODE, mode)
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let stdout = child
        .0
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("missing child stdout"))?;
    let (armed, confirmation) = mpsc::channel();
    let output_reader = thread::Builder::new().spawn(move || -> io::Result<String> {
        let mut output = String::new();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        while reader.read_line(&mut line)? != 0 {
            if line.trim_end() == WAKE_SUPPRESSED {
                let _ = armed.send(());
            }
            output.push_str(&line);
            line.clear();
        }
        Ok(output)
    })?;

    let mut observed_suppression = false;
    let wait_until = if suppress_wake {
        // Leave room for the full observation interval within the same deadline.
        let startup_allowance = deadline
            .saturating_duration_since(Instant::now())
            .saturating_sub(MISSED_WAKE_OBSERVATION);
        observed_suppression = confirmation.recv_timeout(startup_allowance).is_ok();
        if observed_suppression {
            (Instant::now() + MISSED_WAKE_OBSERVATION).min(deadline)
        } else {
            Instant::now()
        }
    } else {
        deadline
    };

    let (status, timed_out) = wait_for_child(&mut child.0, wait_until)?;
    let output = output_reader
        .join()
        .map_err(|_| io::Error::other("row pool child output reader panicked"))??;
    if suppress_wake {
        assert!(
            observed_suppression && timed_out && !status.success(),
            "expected the watchdog to stop an armed missed wake, got {status} (confirmed: {observed_suppression}, timed out: {timed_out})\n{output}"
        );
    } else {
        assert!(
            !timed_out && status.success() && output.lines().any(|line| line == COMPLETED),
            "row pool child did not finish its dispatch and shutdown checks, got {status} (timed out: {timed_out})\n{output}"
        );
    }
    Ok(())
}

fn wait_for_child(child: &mut Child, deadline: Instant) -> io::Result<(ExitStatus, bool)> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok((status, false));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            // Terminate and reap the process from outside. No action in this
            // watchdog can release the worker's wait and hide the regression.
            child.kill()?;
            return child.wait().map(|status| (status, true));
        }
        thread::sleep(remaining.min(Duration::from_millis(10)));
    }
}

struct SupervisedChild(Child);

impl Drop for SupervisedChild {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
        }
        let _ = self.0.wait();
    }
}
