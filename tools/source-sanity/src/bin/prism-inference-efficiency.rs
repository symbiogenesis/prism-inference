//! Run the fixed model-free CPU efficiency controls on an owning hosted runner.

#[path = "inference_efficiency/controls.rs"]
#[expect(
    clippy::redundant_pub_crate,
    reason = "The control catalog is private to this binary."
)]
mod controls;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus};

use controls::GROUPS;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TOOLCHAIN: &str = "+nightly-2026-11-09";
const USAGE: &str = "Usage: prism-inference-efficiency --manifest PATH --evidence PATH";

#[expect(
    clippy::print_stdout,
    reason = "The hosted command exposes its usage on stdout"
)]
fn arguments() -> Result<Option<(PathBuf, PathBuf)>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if let [flag] = args.as_slice()
        && (flag == "-h" || flag == "--help")
    {
        println!("{USAGE}");
        return Ok(None);
    }
    let [first, one, second, two] = args.as_slice() else {
        return Err(USAGE.into());
    };
    if first == "--manifest" && second == "--evidence" {
        Ok(Some((PathBuf::from(one), PathBuf::from(two))))
    } else if first == "--evidence" && second == "--manifest" {
        Ok(Some((PathBuf::from(two), PathBuf::from(one))))
    } else {
        Err(USAGE.into())
    }
}

fn hosted_revision() -> Result<String> {
    let revision = env::var("GITHUB_SHA").unwrap_or_default();
    if env::var("GITHUB_ACTIONS").as_deref() != Ok("true")
        || env::var("GITHUB_REF").as_deref() != Ok("refs/heads/main")
        || env::var("RUNNER_ENVIRONMENT").as_deref() != Ok("github-hosted")
        || revision.len() != 40
        || !revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return Err("Efficiency qualification requires an owning hosted main runner".into());
    }
    Ok(revision)
}

fn create_external_evidence(path: &Path, root: &Path) -> Result<PathBuf> {
    const REQUIREMENT: &str = "Efficiency receipts require external absolute evidence storage";
    if !path.is_absolute() {
        return Err(REQUIREMENT.into());
    }
    let mut missing = Vec::new();
    let mut existing = path;
    let mut resolved = loop {
        match existing.canonicalize() {
            Ok(path) => break path,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                missing.push(existing.file_name().ok_or(REQUIREMENT)?);
                existing = existing.parent().ok_or(REQUIREMENT)?;
            }
            Err(error) => return Err(error.into()),
        }
    };
    for component in missing.into_iter().rev() {
        resolved.push(component);
    }
    if resolved.starts_with(root) {
        return Err(REQUIREMENT.into());
    }
    fs::create_dir_all(resolved.parent().ok_or(REQUIREMENT)?)?;
    fs::create_dir(&resolved)?;
    Ok(resolved)
}

fn successful_exact_control(output: &str, name: &str) -> bool {
    let expected = format!("test {name} ... ok");
    let is_result = |line: &str| {
        line.strip_prefix("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; ")
            .and_then(|rest| rest.split_once(" filtered out; finished in "))
            .is_some_and(|(filtered, time)| {
                !filtered.is_empty()
                    && filtered.bytes().all(|b| b.is_ascii_digit())
                    && !time.is_empty()
            })
    };
    output
        .lines()
        .filter(|&line| line == "running 1 test")
        .count()
        == 1
        && output.lines().filter(|&line| line == expected).count() == 1
        && output.lines().filter(|line| is_result(line)).count() == 1
}

fn test_artifacts(output: &str) -> Result<BTreeMap<&'static str, PathBuf>> {
    let mut selected = BTreeMap::new();
    for line in output.lines() {
        let Ok(record) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if record["reason"] != "compiler-artifact" || record["profile"]["test"] != true {
            continue;
        }
        let Some(executable) = record["executable"]
            .as_str()
            .filter(|path| !path.is_empty())
        else {
            continue;
        };
        let target = &record["target"];
        let Some(group) = GROUPS.iter().find(|group| {
            target["name"] == group.cargo_name
                && target["kind"].as_array().is_some_and(
                    |kind| matches!(kind.as_slice(), [only] if only == group.cargo_kind),
                )
        }) else {
            continue;
        };
        if selected
            .insert(group.scope, PathBuf::from(executable))
            .is_some()
        {
            return Err(format!("Duplicate test executable for {}", group.scope).into());
        }
    }
    if selected.len() != GROUPS.len() {
        return Err("Cargo did not retain every fixed efficiency test executable".into());
    }
    Ok(selected)
}

fn collect_files(
    directory: &Path,
    extension: Option<&OsStr>,
    files: &mut BTreeSet<PathBuf>,
) -> io::Result<()> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect_files(&path, extension, files)?;
        } else if extension.is_none_or(|expected| path.extension() == Some(expected))
            && path.is_file()
        {
            files.insert(path);
        }
    }
    Ok(())
}

fn source_inputs(root: &Path) -> io::Result<BTreeSet<PathBuf>> {
    let mut files = [
        ".cargo/config.toml",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "clippy.toml",
        "rustfmt.toml",
        "tests/graph.rs",
        "tests/runtime.rs",
        "tests/tokenizer.rs",
        "tests/swift.rs",
        "tools/source-sanity/Cargo.toml",
        "tools/source-sanity/src/bin/prism-inference-efficiency.rs",
        "tools/source-sanity/src/bin/inference_efficiency/controls.rs",
        "tools/source-sanity/src/bin/inference_efficiency/tests.rs",
        ".github/workflows/source-checks.yml",
    ]
    .into_iter()
    .map(|path| root.join(path))
    .collect();

    let rust = Some(OsStr::new("rs"));
    for path in [
        "src",
        "tests/graph",
        "tests/runtime",
        "tests/swift",
        "tests/tokenizer",
        "tools/adreno-vulkan/tests",
    ] {
        collect_files(&root.join(path), rust, &mut files)?;
    }
    for path in [
        "server",
        "tools/adreno-vulkan",
        "tools/ternary",
        "tools/gguf",
        "tools/native-hash",
        "tools/prism",
        "tools/hexagon-native",
        "tools/hexagon-runtime",
        "tools/neon-dot",
    ] {
        let package = root.join(path);
        files.insert(package.join("Cargo.toml"));
        let build_script = package.join("build.rs");
        if build_script.is_file() {
            files.insert(build_script);
        }
        collect_files(&package.join("src"), rust, &mut files)?;
    }
    collect_files(&root.join("tests/fixtures"), None, &mut files)?;
    Ok(files)
}

fn file_sha256(path: &Path, buffer: &mut [u8]) -> Result<String> {
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(format!("Efficiency hash input is not a file: {}", path.display()).into());
    }
    let digest =
        bonsai_native_hash::hash_reader(&mut file, metadata.len(), buffer, &mut || Ok(()))?;
    Ok(const_hex::encode(digest))
}

fn source_hashes(root: &Path) -> Result<BTreeMap<String, String>> {
    let mut hashes = BTreeMap::new();
    let mut buffer = vec![0; 64 * 1024];
    for path in source_inputs(root)? {
        let relative = path
            .strip_prefix(root)?
            .to_str()
            .ok_or("Efficiency source path is not Unicode")?
            .replace('\\', "/");
        hashes.insert(relative, file_sha256(&path, &mut buffer)?);
    }
    Ok(hashes)
}

fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    if let Some(signal) = status.signal() {
        return -signal;
    }
    status.code().unwrap_or(1)
}

fn output_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .replace("\r\n", "\n")
        .replace('\r', "\n")
}

fn compile_command(root: &Path) -> Vec<OsString> {
    let mut command: Vec<_> = ["cargo", TOOLCHAIN, "test", "--manifest-path"]
        .into_iter()
        .map(OsString::from)
        .collect();
    command.push(root.join("Cargo.toml").into_os_string());
    command.extend(
        [
            "--locked",
            "--release",
            "--package",
            "prism-inference",
            "--package",
            "prism-inference-server",
            "--package",
            "bonsai-hexagon-native",
            "--package",
            "bonsai-hexagon-runtime",
            "--features",
            "prism-inference/parallel-rows,prism-inference-server/parallel-rows",
            "--lib",
            "--test",
            "graph",
            "--test",
            "runtime",
            "--test",
            "tokenizer",
            "--test",
            "swift",
            "--no-run",
            "--message-format=json",
        ]
        .into_iter()
        .map(OsString::from),
    );
    command
}

fn qualify(
    root: &Path,
    evidence: &Path,
    target: &str,
    initial_hashes: &BTreeMap<String, String>,
    receipt: &mut Value,
) -> Result<()> {
    let compiler = Command::new("rustc").args([TOOLCHAIN, "-vV"]).output()?;
    let compiler_identity = output_text(&compiler.stdout);
    receipt["compiler"] = json!({
        "exitCode": exit_code(compiler.status),
        "identity": compiler_identity,
    });
    let host = format!("host: {target}");
    if !compiler.status.success() || !compiler_identity.lines().any(|line| line == host) {
        return Err("Efficiency compiler host differs from the selected target".into());
    }

    let command = compile_command(root);
    let build = Command::new(&command[0]).args(&command[1..]).output()?;
    let stdout = output_text(&build.stdout);
    receipt["compile"] = json!({
        "arguments": command.iter().map(|argument| argument.to_string_lossy()).collect::<Vec<_>>(),
        "exitCode": exit_code(build.status),
    });
    let artifacts = if build.status.success() {
        test_artifacts(&stdout)
    } else {
        Err("Efficiency control compilation failed".into())
    };
    if artifacts.is_err() {
        let diagnostics = format!("{stdout}{}", output_text(&build.stderr));
        if !diagnostics.trim().is_empty() {
            fs::write(evidence.join("compile.log"), diagnostics)?;
        }
    }

    let artifacts = artifacts?;
    let controls = receipt["controls"]
        .as_array_mut()
        .ok_or("Efficiency receipt lacks controls")?;
    let mut buffer = vec![0; 64 * 1024];
    for group in GROUPS {
        let executable = artifacts[group.scope].canonicalize()?;
        let digest = file_sha256(&executable, &mut buffer)?;
        for name in group.controls(target) {
            let result = Command::new(&executable)
                .args(["--exact", name, "--nocapture"])
                .output()?;
            let output = output_text(&result.stdout) + &output_text(&result.stderr);
            let log = format!("{}-{}.log", group.scope, name.replace("::", "-"));
            fs::write(evidence.join(&log), &output)?;
            let passed = result.status.success() && successful_exact_control(&output, name);
            controls.push(json!({
                "name": name,
                "target": group.scope,
                "executableSha256": digest,
                "exitCode": exit_code(result.status),
                "status": if passed { "passed" } else { "failed" },
                "log": log,
            }));
            if !passed {
                return Err(
                    format!("Exact efficiency control failed or was absent: {name}").into(),
                );
            }
        }
    }
    if &source_hashes(root)? != initial_hashes {
        return Err("Efficiency sources changed during qualification".into());
    }
    receipt["status"] = "passed".into();
    Ok(())
}

fn run() -> Result<()> {
    let Some((manifest, evidence)) = arguments()? else {
        return Ok(());
    };
    let revision = hosted_revision()?;
    let manifest = manifest.canonicalize()?;
    let root = manifest
        .parent()
        .ok_or("Manifest has no workspace directory")?;
    let evidence = create_external_evidence(&evidence, root)?;
    let initial_hashes = source_hashes(root)?;
    let target = env::var("EFFICIENCY_TARGET").unwrap_or_else(|_| "unknown".to_owned());
    let mut receipt = json!({
        "schemaVersion": 1,
        "kind": "hosted-model-free-inference-efficiency",
        "sourceCommit": revision,
        "toolchain": &TOOLCHAIN[1..],
        "target": target,
        "sourceSha256": initial_hashes,
        "controls": [],
        "status": "failed",
        "modelsExecuted": 0,
        "benchmarksExecuted": 0,
        "performanceQualified": false,
        "deviceAcceptanceQualified": false,
    });
    let result = qualify(root, &evidence, &target, &initial_hashes, &mut receipt);
    let mut document = serde_json::to_string_pretty(&receipt)?;
    document.push('\n');
    fs::write(evidence.join("receipt.json"), document)?;
    result
}

#[expect(
    clippy::print_stderr,
    reason = "The hosted command reports failures on stderr"
)]
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[path = "inference_efficiency/tests.rs"]
mod tests;
