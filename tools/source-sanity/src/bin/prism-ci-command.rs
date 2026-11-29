//! Stream hosted CI diagnostics and retain one command ledger with failure output.
#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
enum Control<'a> {
    Exact(&'a str),
    Count(usize),
}

struct Options<'a> {
    label: &'a str,
    workspace: Option<&'a Path>,
    control: Option<Control<'a>>,
    command: &'a [OsString],
}

fn options(arguments: &[OsString]) -> Result<Options<'_>> {
    let delimiter = arguments
        .iter()
        .position(|arg| arg == "--")
        .ok_or("Missing command delimiter.")?;
    let (switches, command) = arguments.split_at(delimiter);
    let command = &command[1..];
    let mut values = switches.chunks_exact(2);
    if command.is_empty() || !values.remainder().is_empty() {
        return Err("A command and values for all options are required.".into());
    }
    let mut label = None;
    let mut workspace = None;
    let mut control = None;
    for pair in &mut values {
        let value = &pair[1];
        match pair[0].to_str() {
            Some("--label") if label.is_none() => {
                let name = value
                    .to_str()
                    .filter(|value| !value.is_empty() && !value.contains(['\r', '\n']))
                    .ok_or("A nonempty CI command label is required.")?;
                label = Some(name);
            }
            Some("--workspace") if workspace.is_none() => workspace = Some(Path::new(value)),
            Some("--expect-rust-test") if control.is_none() => {
                let name = value
                    .to_str()
                    .filter(|value| !value.is_empty())
                    .ok_or("Invalid Rust control name.")?;
                control = Some(Control::Exact(name));
            }
            Some("--expect-rust-test-count") if control.is_none() => {
                let count = value
                    .to_str()
                    .and_then(|value| value.parse().ok())
                    .filter(|&count| count > 0)
                    .ok_or("Expected Rust control count must be positive.")?;
                control = Some(Control::Count(count));
            }
            _ => return Err("Unknown or duplicate CI command option.".into()),
        }
    }
    Ok(Options {
        label: label.ok_or("A nonempty CI command label is required.")?,
        workspace,
        control,
        command,
    })
}

struct OutputCheck<'a> {
    control: Control<'a>,
    pending: Vec<u8>,
    long_line: bool,
    running: usize,
    success: usize,
    named: usize,
}

impl<'a> OutputCheck<'a> {
    const fn new(control: Control<'a>) -> Self {
        Self {
            control,
            pending: Vec::new(),
            long_line: false,
            running: 0,
            success: 0,
            named: 0,
        }
    }

    fn record(&mut self) {
        if let Ok(line) = std::str::from_utf8(&self.pending) {
            let line = line.trim_end_matches('\r');
            let expected = match self.control {
                Control::Exact(name) => {
                    if line
                        .strip_prefix("test ")
                        .and_then(|tail| tail.strip_suffix(" ... ok"))
                        == Some(name)
                    {
                        self.named += 1;
                    }
                    1
                }
                Control::Count(count) => count,
            };
            if line
                .strip_prefix("running ")
                .and_then(|tail| tail.strip_suffix(if expected == 1 { " test" } else { " tests" }))
                .and_then(|count| count.parse::<usize>().ok())
                == Some(expected)
            {
                self.running += 1;
            }
            if let Some((count, tail)) = line
                .strip_prefix("test result: ok. ")
                .and_then(|tail| tail.split_once(" passed; 0 failed; 0 ignored; 0 measured; "))
                && count.parse::<usize>() == Ok(expected)
                && let Some((filtered, time)) = tail.split_once(" filtered out; finished in ")
                && filtered.parse::<usize>().is_ok()
                && !time.is_empty()
            {
                self.success += 1;
            }
        }
    }

    fn observe(&mut self, bytes: &[u8]) {
        const MAX_CONTROL_LINE: usize = 16 * 1024;
        for fragment in bytes.split_inclusive(|&byte| byte == b'\n') {
            let line = fragment.strip_suffix(b"\n");
            let piece = line.unwrap_or(fragment);
            if !self.long_line && self.pending.len() + piece.len() <= MAX_CONTROL_LINE {
                self.pending.extend_from_slice(piece);
            } else {
                self.long_line = true;
            }
            if line.is_some() {
                if !self.long_line {
                    self.record();
                }
                self.pending.clear();
                self.long_line = false;
            }
        }
    }

    fn failure(mut self) -> Option<String> {
        if !self.long_line && !self.pending.is_empty() {
            self.record();
        }
        match self.control {
            Control::Exact(name) if self.running != 1 || self.success != 1 || self.named != 1 => {
                Some(format!(
                    "The exact Rust control must pass exactly once: {name}"
                ))
            }
            Control::Count(count) if self.running != 1 || self.success != 1 => {
                Some(format!("Expected exactly {count} passing Rust controls."))
            }
            _ => None,
        }
    }
}

struct Evidence {
    directory: PathBuf,
    data: Value,
    file: File,
    spool: PathBuf,
}

impl Evidence {
    fn prepare(directory: &Path, workspace: &Path) -> Result<Self> {
        let outside_error =
            "CI command evidence requires an absolute directory outside the workspace.";
        if !directory.is_absolute()
            || directory
                .components()
                .any(|component| component == Component::ParentDir)
        {
            return Err(outside_error.into());
        }
        let workspace = workspace.canonicalize()?;
        let parent = directory
            .ancestors()
            .find(|path| path.exists())
            .ok_or(outside_error)?;
        if parent
            .canonicalize()?
            .join(directory.strip_prefix(parent)?)
            .starts_with(&workspace)
        {
            return Err(outside_error.into());
        }
        fs::create_dir_all(directory)?;
        let directory = directory.canonicalize()?;
        if directory.starts_with(workspace) {
            return Err(outside_error.into());
        }
        let ledger = directory.join("command-results.json");
        let data: Value = match fs::read(ledger) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                json!({"schema_version": 1, "commands": []})
            }
            Err(error) => return Err(error.into()),
        };
        if data["schema_version"] != 1 || !data["commands"].is_array() {
            return Err("Unsupported CI command ledger.".into());
        }
        let spool = directory.join(format!(".command-{}.tmp", std::process::id()));
        let file = File::create_new(&spool)?;
        Ok(Self {
            directory,
            data,
            file,
            spool,
        })
    }

    fn record(mut self, result: &mut Value, label: &str, output: bool) -> Result<()> {
        let entries = self.data["commands"]
            .as_array_mut()
            .ok_or("Unsupported CI command ledger.")?;
        self.file.flush()?;
        drop(self.file);
        if !result["failure"].is_null() && output {
            let slug: String = label
                .chars()
                .take(60)
                .map(|ch| {
                    if ch.is_ascii_alphanumeric() || "_-".contains(ch) {
                        ch
                    } else {
                        '-'
                    }
                })
                .collect();
            let name = format!("{:02}-{slug}.failure.log", entries.len() + 1);
            fs::rename(&self.spool, self.directory.join(&name))?;
            result["failure_log"] = json!(name);
        } else {
            fs::remove_file(&self.spool)?;
        }
        entries.push(result.clone());
        let temporary = self.directory.join("command-results.tmp");
        {
            let mut file = File::create_new(&temporary)?;
            serde_json::to_writer_pretty(&mut file, &self.data)?;
            file.write_all(b"\n")?;
        }
        fs::rename(temporary, self.directory.join("command-results.json"))?;
        Ok(())
    }
}

fn utc(duration: Duration) -> Option<String> {
    let seconds = duration.as_secs();
    let mut days = seconds / 86_400;
    let mut year = 1970_u32;
    let leap = |year: u32| {
        year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400))
    };
    while year <= 9999 {
        let length = if leap(year) { 366 } else { 365 };
        if days < length {
            break;
        }
        days -= length;
        year += 1;
    }
    if year > 9999 {
        return None;
    }
    for (index, length) in [
        31,
        if leap(year) { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ]
    .into_iter()
    .enumerate()
    {
        if days < length {
            let (month, day) = (index + 1, days + 1);
            let (hour, minute, second) = (seconds / 3600 % 24, seconds / 60 % 60, seconds % 60);
            let ms = duration.subsec_millis();
            return Some(format!(
                "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{ms:03}+00:00"
            ));
        }
        days -= length;
    }
    None
}

fn timestamp() -> Option<String> {
    utc(SystemTime::now().duration_since(UNIX_EPOCH).ok()?)
}

fn context(label: &str, command: &[OsString]) -> Value {
    let command: Vec<_> = command
        .iter()
        .map(|value| value.to_string_lossy())
        .collect();
    let value = |name| env::var(name).ok().filter(|value| !value.is_empty());
    let toolchain = command
        .iter()
        .skip(1)
        .find_map(|arg| arg.strip_prefix('+').map(str::to_owned));
    json!({
        "label": label, "command": command,
        "source_revision": value("GITHUB_SHA"),
        "run_id": value("GITHUB_RUN_ID"), "run_attempt": value("GITHUB_RUN_ATTEMPT"), "job": value("GITHUB_JOB"),
        "runner_os": value("RUNNER_OS"), "runner_arch": value("RUNNER_ARCH"),
        "image_os": value("ImageOS"), "image_version": value("ImageVersion"),
        "lane": value("PRISM_LANE"), "selected_packages": value("PRISM_PACKAGES"),
        "target": value("PRISM_CI_TARGET").or_else(|| value("CARGO_BUILD_TARGET")).or_else(|| value("EXPECTED_TARGET")),
        "toolchain": toolchain.or_else(|| value("PRISM_CI_TOOLCHAIN")),
        "scope": value("PRISM_CI_SCOPE").unwrap_or_else(|| String::from("This command only; no inference or performance qualification")),
        "started_at": timestamp()
    })
}

fn failure_summary(result: &Value) -> Result<()> {
    let Some(path) = env::var_os("GITHUB_STEP_SUMMARY").filter(|path| !path.is_empty()) else {
        return Ok(());
    };
    let mut summary = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(summary, "\n### Failed CI command\n")?;
    for name in [
        "label",
        "command",
        "source_revision",
        "run_id",
        "run_attempt",
        "job",
        "runner_os",
        "runner_arch",
        "image_os",
        "image_version",
        "lane",
        "selected_packages",
        "target",
        "toolchain",
        "exit_code",
        "failure",
        "scope",
    ] {
        let value = match &result[name] {
            Value::Null => String::from("unknown"),
            Value::String(value) => value.clone(),
            value => value.to_string(),
        };
        writeln!(
            summary,
            "- {}: {}",
            name.replace('_', " "),
            value.replace(['\r', '\n'], " ")
        )?;
    }
    writeln!(
        summary,
        "\nCommand diagnostics were streamed above. The failure remains required; this summary grants no acceptance."
    )?;
    Ok(())
}

struct Stream {
    bytes: u64,
    nonempty: bool,
    error: Option<io::Error>,
}

fn stream_command(
    command: &[OsString],
    stream: &mut Stream,
    output: &mut impl io::Write,
    mut capture: Option<&mut File>,
    mut control: Option<&mut OutputCheck<'_>>,
) -> io::Result<ExitStatus> {
    let (mut pipe, writer) = io::pipe()?;
    let mut child = Command::new(&command[0])
        .args(&command[1..])
        .stdout(writer.try_clone()?)
        .stderr(writer)
        .spawn()?;
    let mut buffer = [0; 8192];
    loop {
        let count = match pipe.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                stream.error.get_or_insert(error);
                break;
            }
        };
        let bytes = &buffer[..count];
        stream.bytes = stream
            .bytes
            .saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
        stream.nonempty |= bytes.iter().any(|byte| !byte.is_ascii_whitespace());
        if let Some(check) = control.as_deref_mut() {
            check.observe(bytes);
        }
        let write = output.write_all(bytes).and_then(|()| output.flush());
        let capture = capture
            .as_deref_mut()
            .map_or(Ok(()), |file| file.write_all(bytes));
        if let Err(error) = write.and(capture) {
            stream.error.get_or_insert(error);
        }
    }
    drop(pipe);
    child.wait()
}

fn run() -> Result<ExitCode> {
    let arguments = env::args_os().skip(1).collect::<Vec<_>>();
    let Options {
        label,
        workspace,
        control,
        command,
    } = options(&arguments)?;
    let mut result = context(label, command);
    let workspace_env = env::var_os("GITHUB_WORKSPACE");
    let workspace = workspace.or_else(|| workspace_env.as_deref().map(Path::new));
    let mut evidence = env::var_os("PRISM_CHECK_EVIDENCE")
        .filter(|value| !value.is_empty())
        .map(|directory| {
            Evidence::prepare(
                Path::new(&directory),
                workspace.ok_or("Missing evidence workspace.")?,
            )
        })
        .transpose()?;
    let mut output = io::stdout().lock();
    writeln!(output, "Running {label}: {}", result["command"])?;
    output.flush()?;
    let mut check = control.map(OutputCheck::new);
    let mut streamed = Stream {
        bytes: 0,
        nonempty: false,
        error: None,
    };
    let status = stream_command(
        command,
        &mut streamed,
        &mut output,
        evidence.as_mut().map(|item| &mut item.file),
        check.as_mut(),
    );
    let (code, failure) = match status {
        Ok(status) if !status.success() => {
            let code = status.code();
            let description = code.map_or_else(|| status.to_string(), |code| code.to_string());
            (
                code,
                Some(format!("Command exited with status {description}")),
            )
        }
        Ok(status) if streamed.error.is_some() => (
            status.code(),
            streamed
                .error
                .map(|error| format!("Could not stream command diagnostics: {error}")),
        ),
        Ok(status) => (status.code(), check.and_then(OutputCheck::failure)),
        Err(error) => (None, Some(format!("Could not run command: {error}"))),
    };
    result["exit_code"] = json!(code);
    result["failure"] = json!(failure);
    result["output_bytes"] = json!(streamed.bytes);
    result["finished_at"] = json!(timestamp());
    if let Some(evidence) = evidence {
        evidence.record(&mut result, label, streamed.nonempty)?;
    }
    if let Some(failure) = failure {
        let _ = writeln!(io::stderr().lock(), "{label}: {failure}");
        failure_summary(&result)?;
    }
    Ok(if result["failure"].is_null() {
        ExitCode::SUCCESS
    } else {
        code.and_then(|code| u8::try_from(code).ok())
            .filter(|&code| code != 0)
            .map_or(ExitCode::FAILURE, ExitCode::from)
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(status) => status,
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PASS: &str = "running 1 test\ntest module::exact ... ok\n\n\
        test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 99 filtered out; finished in 0.00s\n";

    fn failure(control: Control<'_>, output: &str) -> Option<String> {
        let mut check = OutputCheck::new(control);
        for block in output.as_bytes().chunks(7) {
            check.observe(block);
        }
        check.failure()
    }

    #[test]
    fn exact_control_accepts_chunked_lf_and_crlf() {
        for output in [PASS.to_owned(), PASS.replace('\n', "\r\n")] {
            assert_eq!(failure(Control::Exact("module::exact"), &output), None);
        }
    }

    #[test]
    fn exact_control_rejects_wrong_repeats_skips_and_failed_tests() {
        for output in [
            String::new(),
            PASS.replace("exact", "other"),
            PASS.repeat(2),
            PASS.replace("... ok", "... ignored"),
            PASS.replace("0 failed", "1 failed"),
            PASS.replace("running 1 test", "running 2 tests"),
            PASS.replace("1 passed", "0 passed"),
        ] {
            assert!(failure(Control::Exact("module::exact"), &output).is_some());
        }
    }

    #[test]
    fn counted_controls_require_the_full_test_result() {
        let output = PASS
            .replace("running 1 test", "running 3 tests")
            .replace("1 passed", "3 passed");
        assert!(failure(Control::Count(3), &output).is_none());
        assert!(failure(Control::Count(2), &output).is_some());
        assert!(failure(Control::Count(3), &output.repeat(2)).is_some());
        assert!(failure(Control::Count(3), &output.replace("0 ignored", "1 ignored")).is_some());
    }

    #[test]
    fn ledger_retains_only_nonblank_failure_logs_outside_the_workspace() -> Result<()> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let scratch = env::temp_dir()
            .canonicalize()?
            .join(format!("prism-ci-command-{}-{nonce}", std::process::id()));
        fs::create_dir(&scratch)?;
        let workspace = scratch.join("checkout");
        let directory = scratch.join("evidence");
        fs::create_dir(&workspace)?;
        assert!(Evidence::prepare(Path::new("relative-evidence"), &workspace).is_err());
        assert!(Evidence::prepare(&workspace.join("inside"), &workspace).is_err());
        assert!(!workspace.join("inside").exists());

        for (code, output) in [(0, "successful build\n"), (23, PASS), (4, "  \r\n")] {
            let mut evidence = Evidence::prepare(&directory, &workspace)?;
            evidence.file.write_all(output.as_bytes())?;
            let failure = (code != 0).then(|| format!("Command exited with status {code}"));
            let mut result = json!({
                "exit_code": code,
                "failure": failure,
                "source_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "run_attempt": "2"
            });
            evidence.record(&mut result, "synthetic compiler", !output.trim().is_empty())?;
            if code == 23 {
                let log = result["failure_log"]
                    .as_str()
                    .ok_or("Missing failed command log.")?;
                assert_eq!(fs::read_to_string(directory.join(log))?, PASS);
            } else {
                assert!(result.get("failure_log").is_none());
            }
        }
        let ledger: Value =
            serde_json::from_slice(&fs::read(directory.join("command-results.json"))?)?;
        assert_eq!(ledger["schema_version"], 1);
        assert_eq!(ledger["commands"][1]["exit_code"], 23);
        assert_eq!(ledger["commands"][1]["run_attempt"], "2");
        assert_eq!(fs::read_dir(&directory)?.count(), 2);
        fs::remove_dir_all(scratch)?;
        Ok(())
    }

    #[test]
    fn utc_retains_ledger_timestamp_format() {
        assert_eq!(
            utc(Duration::from_millis(123)).as_deref(),
            Some("1970-01-01T00:00:00.123+00:00")
        );
        assert_eq!(
            utc(Duration::from_secs(951_782_400)).as_deref(),
            Some("2000-02-29T00:00:00.000+00:00")
        );
    }
}
