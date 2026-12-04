//! Foundation's bounded, Rust-only source regression controller.

#![forbid(unsafe_code)]

#[path = "../hosted_source.rs"]
mod hosted_source;

use std::env;
use std::error::Error;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const CASES: &[&str] = &[
    "tests/test-pq2-row-shapes.cpp",
    "tests/test-ptq1_0-element-map.cpp",
    "tests/test-col2im-1d.cpp",
    "tests/test-dfly-fusion.cpp",
    "tests/test-rope.cpp",
    "tests/test-moe-weighted-reduce.cpp",
    "tests/test-unicode.cpp",
    "tests/test-mtp-catchup-batch.cpp",
    "tests/test-sampling.cpp",
    "tests/test-grammar-parser.cpp",
    "tests/test-llama-grammar.cpp",
    "tests/test-grammar-integration.cpp",
    "tests/test-jinja.cpp",
    "tests/test-chat-template.cpp",
    "tests/test-reasoning-budget.cpp",
    "tests/test-gguf.cpp",
    "tests/test-alloc.cpp",
    "tests/test-batch-alloc.cpp",
    "tests/peg-parser/test-basic.cpp",
    "tests/peg-parser/test-gbnf-generation.cpp",
    "tests/peg-parser/test-json-parser.cpp",
    "tests/peg-parser/test-python-dict-parser.cpp",
    "tests/peg-parser/test-unicode.cpp",
];
const REPORT_LIMIT: u64 = 1024 * 1024;
const CASE_LIMIT: Duration = Duration::from_secs(30);
const WORKLOAD_LIMIT: Duration = Duration::from_secs(120);
const MAX_CASE_WORKERS: usize = 4;

struct Run<'a> {
    harness: &'a Path,
    evidence: &'a Path,
    revision: &'a str,
    upstream: &'a str,
    workflow_id: Option<&'a str>,
}

fn git_oid(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate(mut report: Value, source: &str, upstream: &str) -> Result<Value> {
    if report["SchemaVersion"].as_u64() != Some(1)
        || report["Target"].as_str() != Some("rust")
        || report["UpstreamCommit"].as_str() != Some(upstream)
        || report["Measure"].as_str() != Some("upstream-source-files")
    {
        return Err("Regression report identity differs".into());
    }
    report["Cases"]
        .as_array_mut()
        .filter(|cases| cases.len() == 1)
        .and_then(Vec::pop)
        .filter(|case| {
            case["Id"].as_str() == Some(source) && case["Status"].as_str() == Some("pass")
        })
        .ok_or_else(|| format!("Required regression did not pass: {source}").into())
}

fn read_report(path: &Path) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(REPORT_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len())? > REPORT_LIMIT {
        return Err("Regression report exceeds 1 MiB".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut scratch = vec![0; 64 * 1024];
    let digest = bonsai_native_hash::hash_reader(&mut file, length, &mut scratch, &mut || Ok(()))?;
    Ok(const_hex::encode(digest))
}

type CaseOutcome = (usize, std::result::Result<Value, String>);

fn case_results(
    run: &Run<'_>,
    cases: &[&str],
    deadline: Instant,
    worker_count: usize,
    execute: impl Fn(&Run<'_>, usize, &str, &Path, Instant) -> Result<()> + Sync,
) -> Result<Vec<CaseOutcome>> {
    // Advancing to the end closes dispatch while existing case owners drain.
    let next_case = AtomicUsize::new(0);
    let stop_dispatch = || next_case.store(cases.len(), Ordering::Relaxed);
    let worker = || {
        let mut outcomes = Vec::new();
        loop {
            let ordinal = next_case.fetch_add(1, Ordering::Relaxed);
            let Some(&source) = cases.get(ordinal) else {
                break;
            };
            let now = Instant::now();
            if now >= deadline {
                stop_dispatch();
                break;
            }
            let output = run.evidence.join(format!("case-{ordinal:02}.json"));
            let outcome = execute(
                run,
                ordinal,
                source,
                &output,
                deadline.min(now + CASE_LIMIT),
            )
            .and_then(|()| validate(read_report(&output)?, source, run.upstream));
            if outcome.is_err() {
                stop_dispatch();
            }
            outcomes.push((ordinal, outcome.map_err(|error| error.to_string())));
        }
        outcomes
    };
    let mut outcomes = thread::scope(|scope| -> Result<_> {
        let workers = (0..worker_count.min(cases.len()))
            .map(|_| {
                thread::Builder::new()
                    .spawn_scoped(scope, worker)
                    .inspect_err(|_| stop_dispatch())
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut outcomes = Vec::with_capacity(cases.len());
        for worker in workers {
            outcomes.extend(worker.join().map_err(|_| "Regression worker panicked")?);
        }
        Ok(outcomes)
    })?;
    outcomes.sort_unstable_by_key(|(ordinal, _)| *ordinal);
    Ok(outcomes)
}

fn run_corpus(
    run: &Run<'_>,
    cases: &[&str],
    summary: Option<&Path>,
    worker_count: usize,
    execute: impl Fn(&Run<'_>, usize, &str, &Path, Instant) -> Result<()> + Sync,
) -> Result<()> {
    let harness_hash = sha256(run.harness)?;
    if let Some(parent) = run.evidence.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(run.evidence)?;
    let started = Instant::now();
    let deadline = started + WORKLOAD_LIMIT;
    let mut results = Vec::with_capacity(cases.len());
    let mut failures = Vec::new();
    let outcome = case_results(run, cases, deadline, worker_count, execute).and_then(|outcomes| {
        for (ordinal, outcome) in outcomes {
            match outcome {
                Ok(result) => results.push(result),
                Err(error) => failures.push((cases[ordinal], error)),
            }
        }
        if let Some((_, error)) = failures.first() {
            return Err(error.clone().into());
        }
        if results.len() != cases.len() || Instant::now() > deadline {
            return Err("The aggregate regression workload exceeded 120 seconds".into());
        }
        Ok(())
    });
    let status = if outcome.is_ok() { "pass" } else { "fail" };
    let mut receipt = json!({
        "SchemaVersion": 1,
        "Measure": "runtime-regression",
        "FullSourceGate": false,
        "NativeReferenceReplay": false,
        "ProjectRevision": run.revision,
        "UpstreamCommit": run.upstream,
        "HarnessSha256": harness_hash,
        "RunId": run.workflow_id,
        "ExpectedIds": cases,
        "Status": status,
        "Cases": results,
        "ElapsedSeconds": started.elapsed().as_secs_f64(),
    });
    if let Err(error) = &outcome {
        receipt["Error"] = json!(error.to_string());
    }
    if !failures.is_empty() {
        receipt["CaseFailures"] = json!(
            failures
                .iter()
                .map(|(source, error)| json!({ "Id": source, "Error": error }))
                .collect::<Vec<_>>()
        );
    }
    let mut file = File::create_new(run.evidence.join("regression.json"))?;
    serde_json::to_writer_pretty(&mut file, &receipt)?;
    writeln!(file)?;
    if let Some(path) = summary {
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        writeln!(
            file,
            "Runtime regression: {status}; {}/{} selected Rust contracts.",
            results.len(),
            cases.len(),
        )?;
        writeln!(
            file,
            "FullSourceGate=false; no C++ reference replay. Dispatch Runtime conformance for complete release qualification."
        )?;
    }
    outcome
}

#[cfg(windows)]
fn execute_case(
    run: &Run<'_>,
    ordinal: usize,
    source: &str,
    output: &Path,
    deadline: Instant,
) -> Result<()> {
    use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};

    const CLEANUP_RESERVE: Duration = Duration::from_secs(1);
    if deadline.saturating_duration_since(Instant::now()) <= CLEANUP_RESERVE {
        return Err(format!("Regression workload deadline reached before {source}").into());
    }
    let stdout = run.evidence.join(format!("case-{ordinal:02}.stdout"));
    let stderr = run.evidence.join(format!("case-{ordinal:02}.stderr"));
    let child = OwnedProcess::start_tool(&ToolProcessSpec {
        executable: run.harness.to_path_buf(),
        working_directory: run.evidence.to_path_buf(),
        arguments: vec![
            "--target".into(),
            "rust".into(),
            "--case".into(),
            source.into(),
            "--output".into(),
            output.as_os_str().into(),
        ],
        stdout: stdout.clone(),
        stderr: stderr.clone(),
        environment: std::collections::BTreeMap::new(),
    })?;
    let status = child.wait_for_exit(
        deadline
            .saturating_duration_since(Instant::now())
            .saturating_sub(CLEANUP_RESERVE),
    );
    let cleanup = child.stop(
        deadline
            .saturating_duration_since(Instant::now())
            .clamp(Duration::from_millis(1), CLEANUP_RESERVE),
    );
    drop(child);
    for path in [stdout, stderr] {
        if fs::metadata(&path)?.len() == 0 {
            fs::remove_file(path)?;
        }
    }
    cleanup?;
    match status? {
        Some(0) => Ok(()),
        Some(code) => Err(format!("Required regression {source} exited with status {code}").into()),
        None => Err(format!("Required regression {source} timed out").into()),
    }
}

#[cfg(not(windows))]
fn execute_case(_: &Run<'_>, _: usize, _: &str, _: &Path, _: Instant) -> Result<()> {
    Err("The hosted runtime regression controller requires Windows".into())
}

fn arguments(args: &[OsString]) -> Result<(&Path, &Path)> {
    match args {
        [a, harness, b, evidence] if a == "--harness" && b == "--evidence" => {
            Ok((Path::new(harness), Path::new(evidence)))
        }
        [a, evidence, b, harness] if a == "--evidence" && b == "--harness" => {
            Ok((Path::new(harness), Path::new(evidence)))
        }
        _ => Err("Usage: prism-runtime-regression --harness PATH --evidence PATH".into()),
    }
}

fn executable_path(path: &Path) -> Result<PathBuf> {
    let path = fs::canonicalize(path)?;
    #[cfg(windows)]
    {
        // ToolProcessSpec requires ordinary Win32 paths, while canonicalize
        // emits an extended-length prefix even for ordinary drive paths.
        let text = path.to_str().ok_or("Harness path must be UTF-8")?;
        if let Some(suffix) = text.strip_prefix(r"\\?\UNC\") {
            return Ok(PathBuf::from(format!(r"\\{suffix}")));
        }
        if let Some(suffix) = text.strip_prefix(r"\\?\") {
            return Ok(PathBuf::from(suffix));
        }
    }
    Ok(path)
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (harness, evidence) = arguments(&args)?;
    if !hosted_source::admitted() {
        return Err(
            "The regression corpus requires hosted CI on main or a manually dispatched branch"
                .into(),
        );
    }
    let revision = env::var("GITHUB_SHA")?;
    if !git_oid(&revision) {
        return Err("A complete project revision is required".into());
    }
    let root = PathBuf::from(env::var_os("GITHUB_WORKSPACE").ok_or("Missing GITHUB_WORKSPACE")?);
    let source_lock = read_report(&root.join("tools/prism/source.lock.json"))?;
    let upstream = source_lock["Commit"]
        .as_str()
        .filter(|commit| git_oid(commit))
        .ok_or("Missing or invalid locked upstream commit")?;
    let harness = executable_path(harness)?;
    let evidence = std::path::absolute(evidence)?;
    let workflow_id = env::var("GITHUB_RUN_ID").ok();
    let summary = env::var_os("GITHUB_STEP_SUMMARY").filter(|path| !path.is_empty());
    run_corpus(
        &Run {
            harness: &harness,
            evidence: &evidence,
            revision: &revision,
            upstream,
            workflow_id: workflow_id.as_deref(),
        },
        CASES,
        summary.as_deref().map(Path::new),
        thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(MAX_CASE_WORKERS),
        execute_case,
    )
}

fn main() -> ExitCode {
    if let Err(error) = run() {
        let _ = writeln!(io::stderr().lock(), "{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, mpsc};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn report(upstream: &str, id: &str, status: &str) -> Value {
        json!({
            "SchemaVersion": 1,
            "Target": "rust",
            "Measure": "upstream-source-files",
            "UpstreamCommit": upstream,
            "Cases": [{"Id": id, "Status": status}],
        })
    }

    #[test]
    fn report_must_pass_the_exact_source_and_identity() -> Result<()> {
        let upstream = "a".repeat(40);
        let valid = report(&upstream, "source", "pass");
        assert_eq!(
            validate(valid.clone(), "source", &upstream)?,
            valid["Cases"][0]
        );
        for invalid in [Value::Null, json!([]), json!({})] {
            assert!(validate(invalid, "source", &upstream).is_err());
        }
        for (field, value) in [
            ("SchemaVersion", json!(2)),
            ("Target", json!("cpp")),
            ("Measure", json!("benchmark-workloads")),
            ("UpstreamCommit", json!("b".repeat(40))),
            ("Cases", json!([])),
            ("Cases", json!([valid["Cases"][0], valid["Cases"][0]])),
            ("Cases", json!([{"Id": "other", "Status": "pass"}])),
        ] {
            let mut invalid = valid.clone();
            invalid[field] = value;
            assert!(validate(invalid, "source", &upstream).is_err());
        }
        for status in [
            json!("fail"),
            json!("unsupported"),
            json!("skip"),
            Value::Null,
        ] {
            let mut invalid = valid.clone();
            invalid["Cases"][0]["Status"] = status;
            assert!(validate(invalid, "source", &upstream).is_err());
        }
        Ok(())
    }

    fn with_run(inspect: impl FnOnce(&Run<'_>) -> Result<()>) -> Result<()> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let directory =
            env::temp_dir().join(format!("prism-regression-{}-{nonce}", std::process::id()));
        fs::create_dir(&directory)?;
        let result = (|| {
            let harness = directory.join("harness.exe");
            fs::write(&harness, b"abc")?;
            let evidence = directory.join("evidence");
            let upstream = "a".repeat(40);
            let revision = "c".repeat(40);
            inspect(&Run {
                harness: &harness,
                evidence: &evidence,
                revision: &revision,
                upstream: &upstream,
                workflow_id: Some("42"),
            })
        })();
        fs::remove_dir_all(directory)?;
        result
    }

    fn with_receipt(status: &str, timeout: bool, inspect: impl FnOnce(Value, usize)) -> Result<()> {
        with_run(|run| {
            let calls = AtomicUsize::new(0);
            let result = run_corpus(
                run,
                &["source", "another"],
                None,
                1,
                |run, ordinal, source, output, deadline| {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    assert!(!remaining.is_zero() && remaining <= CASE_LIMIT);
                    assert_eq!(ordinal, calls.fetch_add(1, Ordering::Relaxed));
                    if timeout {
                        return Err("synthetic owner timeout".into());
                    }
                    fs::write(
                        output,
                        serde_json::to_vec(&report(run.upstream, source, status))?,
                    )?;
                    Ok(())
                },
            );
            assert_eq!(result.is_ok(), status == "pass" && !timeout);
            inspect(
                read_report(&run.evidence.join("regression.json"))?,
                calls.load(Ordering::Relaxed),
            );
            Ok(())
        })
    }

    #[test]
    fn success_binds_revision_binary_and_all_selected_cases() -> Result<()> {
        with_receipt("pass", false, |receipt, calls| {
            assert_eq!(receipt["Status"], "pass");
            assert_eq!(receipt["FullSourceGate"], false);
            assert_eq!(receipt["NativeReferenceReplay"], false);
            assert_eq!(receipt["ProjectRevision"], "c".repeat(40));
            assert_eq!(
                receipt["HarnessSha256"],
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            );
            assert_eq!(receipt["RunId"], "42");
            assert_eq!(receipt["ExpectedIds"], json!(["source", "another"]));
            assert_eq!(receipt["Cases"][0]["Id"], receipt["ExpectedIds"][0]);
            assert_eq!(receipt["Cases"][1]["Id"], receipt["ExpectedIds"][1]);
            assert_eq!(calls, 2);
        })
    }

    #[test]
    fn failed_assertions_and_timeouts_retain_failed_receipts() -> Result<()> {
        for (status, timeout) in [("fail", false), ("unsupported", false), ("pass", true)] {
            with_receipt(status, timeout, |receipt, calls| {
                assert_eq!(receipt["Status"], "fail");
                assert!(receipt["Error"].is_string());
                assert_eq!(receipt["FullSourceGate"], false);
                assert_eq!(receipt["NativeReferenceReplay"], false);
                assert_eq!(receipt["Cases"], json!([]));
                assert_eq!(receipt["CaseFailures"][0]["Id"], "source");
                assert_eq!(receipt["CaseFailures"][0]["Error"], receipt["Error"]);
                assert_eq!(calls, 1);
            })?;
        }
        Ok(())
    }

    #[test]
    fn overlapping_cases_keep_catalog_order_and_stop_after_failure() -> Result<()> {
        with_run(|run| {
            let (signal, wait) = mpsc::channel();
            let wait = Mutex::new(wait);
            let result = run_corpus(
                run,
                &["first", "second", "third", "unstarted"],
                None,
                2,
                |run, ordinal, source, output, _| match ordinal {
                    0 => {
                        wait.lock()
                            .map_err(|_| "Regression test rendezvous was poisoned")?
                            .recv_timeout(Duration::from_secs(5))?;
                        Err("first error".into())
                    }
                    1 => {
                        fs::write(
                            output,
                            serde_json::to_vec(&report(run.upstream, source, "pass"))?,
                        )?;
                        Ok(())
                    }
                    2 => {
                        signal.send(())?;
                        Err("third error".into())
                    }
                    _ => Err("A case started after both workers reported failures".into()),
                },
            );
            assert!(result.is_err());
            let receipt = read_report(&run.evidence.join("regression.json"))?;
            assert_eq!(receipt["Status"], "fail");
            assert_eq!(receipt["Error"], "first error");
            assert_eq!(
                receipt["Cases"],
                json!([{"Id": "second", "Status": "pass"}])
            );
            assert_eq!(
                receipt["CaseFailures"],
                json!([
                    {"Id": "first", "Error": "first error"},
                    {"Id": "third", "Error": "third error"},
                ])
            );
            Ok(())
        })
    }

    #[test]
    fn expired_aggregate_deadline_starts_no_cases() -> Result<()> {
        with_run(|run| {
            let outcomes =
                case_results(run, &["unstarted"], Instant::now(), 2, |_, _, _, _, _| {
                    Err("A case started after the aggregate deadline".into())
                })?;
            let expected: [CaseOutcome; 0] = [];
            assert_eq!(outcomes, expected);
            Ok(())
        })
    }
}
