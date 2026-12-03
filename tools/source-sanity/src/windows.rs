//! Windows Job supervision, temporary-index checkout and trusted snapshot checks.

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::ffi::OsString;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};

use super::{RefUpdate, Result, release_bundle_contract};

const WORK_LIMIT: Duration = Duration::from_secs(270);
const OUTPUT_LIMIT: u64 = 4 * 1024 * 1024;
const OUTPUT_CHECK_INTERVAL: Duration = Duration::from_millis(20);
const RELEASE_BUNDLE_WORKFLOW: &str = ".github/workflows/foundation-bundle.yml";
const RELEASE_BUNDLE_INPUT_LIMIT: u64 = 1024 * 1024;
const REMOVED_GIT_ENVIRONMENT: &[&str] = &[
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_SHALLOW_FILE",
];

struct CheckSession {
    directory: PathBuf,
    started: Instant,
    sequence: usize,
}

struct CommandOutput {
    code: u32,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl CommandOutput {
    fn into_stdout(self, program: &str) -> Result<Vec<u8>> {
        if self.code == 0 {
            return Ok(self.stdout);
        }
        let mut detail = self.stdout;
        detail.extend(self.stderr);
        let excerpt = String::from_utf8_lossy(&detail[detail.len().saturating_sub(8192)..]);
        Err(format!(
            "Push blocked: {program} exited {}.\n{excerpt}",
            self.code
        ))
    }
}

impl CheckSession {
    fn run_powershell(
        &mut self,
        root: &Path,
        arguments: &[OsString],
        environment: BTreeMap<String, String>,
    ) -> Result<CommandOutput> {
        // Packaged PowerShell cannot be created suspended directly. Start
        // its ordinary launcher inside the already-owned, non-breakaway Job.
        let mut words =
            vec![std::env::var_os("PRISM_PUSH_PWSH_PATH").unwrap_or_else(|| "pwsh.exe".into())];
        words.extend_from_slice(arguments);
        let words = words
            .into_iter()
            .map(|word| {
                let word = word
                    .to_str()
                    .ok_or("PowerShell startup paths must be UTF-8.")?;
                if word.contains(['\"', '\r', '\n', '\0']) {
                    return Err("Unsupported PowerShell startup argument.".into());
                }
                Ok(format!("\"{}\"", word.replace('%', "%%")))
            })
            .collect::<Result<Vec<_>>>()?;
        let batch = self.directory.join(format!("shell-{}.cmd", self.sequence));
        fs::write(&batch, format!(
            "@echo off\r\nchcp 65001 >nul\r\nset \"ERRORLEVEL=\"\r\n{}\r\nexit /b %errorlevel%\r\n",
            words.join(" ")
        )).map_err(|error| error.to_string())?;
        self.run_command(
            root,
            "cmd.exe",
            &["/d".into(), "/c".into(), batch.into_os_string()],
            environment,
        )
    }

    fn run_command(
        &mut self,
        root: &Path,
        program: &str,
        arguments: &[OsString],
        mut environment: BTreeMap<String, String>,
    ) -> Result<CommandOutput> {
        if self.started.elapsed() >= WORK_LIMIT {
            return Err("Push sanity aggregate allowance exhausted; push blocked.".into());
        }
        if program == "pwsh.exe" {
            return self.run_powershell(root, arguments, environment);
        }
        if program == "git.exe" {
            // Repository-local replacement refs must never substitute repaired
            // bytes for the immutable outgoing object actually supplied by Git.
            environment.insert("GIT_NO_REPLACE_OBJECTS".into(), "1".into());
        }
        let executable = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|directory| directory.join(program))
            .find(|path| path.is_absolute() && path.is_file())
            .ok_or_else(|| format!("Push sanity requires {program} on PATH."))?;
        let sequence = self.sequence;
        self.sequence += 1;
        let stdout = self.directory.join(format!("{sequence}.stdout"));
        let stderr = self.directory.join(format!("{sequence}.stderr"));
        let removed = REMOVED_GIT_ENVIRONMENT
            .iter()
            .filter(|name| !environment.contains_key(**name))
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>();
        let child = OwnedProcess::start_tool_with_removed(
            &ToolProcessSpec {
                executable,
                arguments: arguments.into(),
                working_directory: root.into(),
                stdout: stdout.clone(),
                stderr: stderr.clone(),
                environment,
            },
            &removed,
        )
        .map_err(|error| format!("Cannot start {program}: {error}"))?;
        let exceeded_output = || {
            [&stdout, &stderr]
                .into_iter()
                .any(|path| fs::metadata(path).is_ok_and(|metadata| metadata.len() > OUTPUT_LIMIT))
        };
        let code = loop {
            if self.started.elapsed() >= WORK_LIMIT || exceeded_output() {
                child
                    .stop(Duration::from_secs(5))
                    .map_err(|error| error.to_string())?;
                return Err(
                    "Push sanity exceeded its shared allowance or output bound; push blocked."
                        .into(),
                );
            }
            let wait = WORK_LIMIT
                .saturating_sub(self.started.elapsed())
                .min(OUTPUT_CHECK_INTERVAL);
            if let Some(code) = child
                .wait_for_exit(wait)
                .map_err(|error| error.to_string())?
            {
                break code;
            }
        };
        child
            .stop(Duration::from_secs(5))
            .map_err(|error| error.to_string())?;
        drop(child);
        if exceeded_output() {
            return Err("Push command output exceeded its final byte bound; push blocked.".into());
        }
        Ok(CommandOutput {
            code,
            stdout: fs::read(stdout).map_err(|error| error.to_string())?,
            stderr: fs::read(stderr).map_err(|error| error.to_string())?,
        })
    }

    fn run_git(&mut self, root: &Path, arguments: &[&str]) -> Result<Vec<u8>> {
        self.run_command(
            root,
            "git.exe",
            &arguments.iter().map(OsString::from).collect::<Vec<_>>(),
            BTreeMap::new(),
        )?
        .into_stdout("git")
    }

    fn resolve_commit(&mut self, root: &Path, oid: &str, optional: bool) -> Result<Option<String>> {
        let output = self.run_command(
            root,
            "git.exe",
            &[
                "rev-parse".into(),
                "--verify".into(),
                "--quiet".into(),
                format!("{oid}^{{commit}}").into(),
            ],
            BTreeMap::new(),
        )?;
        if optional && output.code == 1 {
            return Ok(None);
        }
        let raw = output.into_stdout("git rev-parse")?;
        let commit = std::str::from_utf8(&raw)
            .map_err(|error| error.to_string())?
            .trim();
        if !super::is_git_oid(commit) {
            return Err("Git returned an invalid commit identity.".into());
        }
        Ok(Some(commit.to_owned()))
    }

    fn changed_paths_by_commit(
        &mut self,
        root: &Path,
        updates: &[RefUpdate],
    ) -> Result<BTreeMap<String, BTreeSet<String>>> {
        let mut commits = BTreeMap::<String, BTreeSet<String>>::new();
        let mut resolved = BTreeMap::new();
        let mut compared = BTreeSet::new();
        for update in updates {
            for oid in [&update.local_oid, &update.remote_oid] {
                if !oid.bytes().all(|byte| byte == b'0')
                    && let Entry::Vacant(vacant) = resolved.entry(oid)
                {
                    vacant.insert(self.resolve_commit(root, oid, true)?);
                }
            }
            let commit = resolved
                .get(&update.local_oid)
                .and_then(Option::as_ref)
                .ok_or("Missing outgoing commit.")?;
            let base = resolved.get(&update.remote_oid).and_then(Option::as_ref);
            if !compared.insert((commit.clone(), base.cloned())) {
                continue;
            }
            let changed = if let Some(base) = base {
                self.run_git(
                    root,
                    &[
                        "diff",
                        "--no-ext-diff",
                        "--no-renames",
                        "--name-only",
                        "-z",
                        base,
                        commit,
                        "--",
                    ],
                )?
            } else {
                self.run_git(root, &["ls-tree", "-r", "--name-only", "-z", commit])?
            };
            commits
                .entry(commit.clone())
                .or_default()
                .extend(parse_git_paths(&changed)?);
        }
        Ok(commits)
    }

    fn checkout_snapshot(&mut self, root: &Path, commit: &str, number: usize) -> Result<PathBuf> {
        let source = self.directory.join(format!("source-{number}"));
        fs::create_dir(&source).map_err(|error| error.to_string())?;
        let environment = BTreeMap::from([(
            "GIT_INDEX_FILE".into(),
            self.directory
                .join(format!("index-{number}"))
                .to_string_lossy()
                .into_owned(),
        )]);
        // An empty private index and worktree let Git read and check out the
        // commit in one pass without touching the owner's index or source.
        self.run_command(
            root,
            "git.exe",
            &[
                format!("--work-tree={}", source.display()).into(),
                "read-tree".into(),
                "--reset".into(),
                "-u".into(),
                "--no-sparse-checkout".into(),
                "--no-recurse-submodules".into(),
                commit.into(),
            ],
            environment,
        )?
        .into_stdout("git read-tree --reset -u")?;
        // actionlint discovers local composite-action inputs only in a repository.
        // No live Git metadata is copied into this immutable source snapshot.
        fs::create_dir(source.join(".git")).map_err(|error| error.to_string())?;
        Ok(source)
    }

    fn check_snapshot(
        &mut self,
        source: &Path,
        policy: &Path,
        paths: &BTreeSet<String>,
    ) -> Result<()> {
        let shell = ShellChecks::select(paths)?;
        check_release_bundle(source, paths)?;
        // Check formatting before calling any interpreter. The candidate contributes
        // source and configuration, while checking scripts come from trusted HEAD.
        if super::should_check_rust_formatting(paths) {
            let pin = super::parse_pinned_arm64_toolchain(
                &fs::read_to_string(source.join("rust-toolchain.toml"))
                    .map_err(|error| error.to_string())?,
            )?;
            let environment = BTreeMap::from([
                ("CARGO_NET_OFFLINE".into(), "true".into()),
                ("RUSTUP_AUTO_INSTALL".into(), "0".into()),
            ]);
            let image = self
                .run_command(
                    source,
                    "rustup.exe",
                    &[
                        "which".into(),
                        "--toolchain".into(),
                        pin.clone().into(),
                        "rustfmt".into(),
                    ],
                    environment.clone(),
                )?
                .into_stdout("rustup which rustfmt")?;
            let image = std::str::from_utf8(&image)
                .map_err(|error| error.to_string())?
                .trim();
            if !Path::new(image).is_absolute() || !Path::new(image).is_file() {
                return Err("Pinned rustfmt image is unavailable; push blocked.".into());
            }
            let mut environment = environment;
            environment.insert("RUSTFMT".into(), image.into());
            self.run_command(
                source,
                "cargo.exe",
                &[
                    format!("+{pin}").into(),
                    "fmt".into(),
                    "--all".into(),
                    "--manifest-path".into(),
                    source.join("Cargo.toml").into_os_string(),
                    "--".into(),
                    "--check".into(),
                ],
                environment,
            )?
            .into_stdout("cargo fmt --all --check")?;
        }
        if shell.scripts.is_empty() && !shell.workflows {
            return Ok(());
        }
        let paths_file = self.directory.join("script-paths.json");
        fs::write(
            &paths_file,
            serde_json::to_vec(&shell.scripts).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let mut arguments = vec![
            "-NoLogo".into(),
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-File".into(),
            policy
                .join(".github/ci/Check-SourceSnapshot.ps1")
                .into_os_string(),
            "-Root".into(),
            source.as_os_str().into(),
            "-PathsFile".into(),
            paths_file.into_os_string(),
        ];
        if shell.workflows {
            arguments.push("-CheckWorkflows".into());
        }
        self.run_command(source, "pwsh.exe", &arguments, BTreeMap::new())?
            .into_stdout("trusted Check-SourceSnapshot.ps1")?;
        Ok(())
    }
}

fn check_release_bundle(source: &Path, paths: &BTreeSet<String>) -> Result<()> {
    let workflow = source.join(RELEASE_BUNDLE_WORKFLOW);
    let checker_changed = paths
        .iter()
        .any(|path| path == "Cargo.toml" || path.starts_with("tools/source-sanity/"));
    let check = paths.contains(RELEASE_BUNDLE_WORKFLOW)
        || (checker_changed && workflow.try_exists().map_err(|error| error.to_string())?);
    if !check {
        return Ok(());
    }

    let read = |path: &Path| -> Result<String> {
        let mut text = String::new();
        fs::File::open(path)
            .and_then(|file| {
                file.take(RELEASE_BUNDLE_INPUT_LIMIT + 1)
                    .read_to_string(&mut text)
            })
            .map_err(|error| format!("Push blocked: {}: {error}", path.display()))?;
        if u64::try_from(text.len()).map_err(|error| error.to_string())?
            > RELEASE_BUNDLE_INPUT_LIMIT
        {
            return Err(format!(
                "Push blocked: {} exceeds the bundle policy input bound.",
                path.display()
            ));
        }
        Ok(text)
    };
    let workflow = read(&workflow)?;
    let manifest = read(&source.join("Cargo.toml"))?;
    release_bundle_contract::verify(&workflow, &manifest)
        .map_err(|error| format!("Push blocked: {RELEASE_BUNDLE_WORKFLOW}: {error}"))
}

#[derive(Default)]
struct ShellChecks<'a> {
    scripts: Vec<&'a str>,
    workflows: bool,
}

impl<'a> ShellChecks<'a> {
    fn select(paths: impl IntoIterator<Item = &'a String>) -> Result<Self> {
        let mut checks = Self::default();
        for path in paths {
            let relative = Path::new(path);
            if path.is_empty()
                || !relative
                    .components()
                    .all(|part| matches!(part, Component::Normal(_)))
            {
                return Err(format!("Invalid snapshot source path: {path:?}."));
            }
            let extension = relative
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.rsplit_once('.').map(|(_, extension)| extension));
            // Leave Unicode and control characters to PowerShell's comparisons.
            if path.bytes().any(|byte| !matches!(byte, b' '..=b'~'))
                || extension.is_some_and(|extension| {
                    ["ps1", "psm1", "psd1"]
                        .iter()
                        .any(|pattern| extension.eq_ignore_ascii_case(pattern))
                })
            {
                checks.scripts.push(path);
            }
            checks.workflows |= matches!(
                path.as_str(),
                ".github/ci/Test-Workflow.ps1" | ".github/ci/Check-SourceSnapshot.ps1"
            ) || path
                .strip_suffix('\n')
                .unwrap_or(path)
                .rsplit_once('.')
                .is_some_and(|(_, extension)| {
                    extension.eq_ignore_ascii_case("yml") || extension.eq_ignore_ascii_case("yaml")
                });
        }
        Ok(checks)
    }
}

fn parse_git_paths(raw: &[u8]) -> Result<Vec<String>> {
    raw.split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .map(|path| {
            std::str::from_utf8(path)
                .map(str::to_owned)
                .map_err(|error| error.to_string())
        })
        .collect()
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "The binary implementation exposes only to its parent module."
)]
pub(super) fn check(
    root: &Path,
    policy: &Path,
    updates: &[RefUpdate],
    bootstrap_milliseconds: u64,
) -> Result<String> {
    if !cfg!(target_arch = "aarch64") {
        return Err("Push sanity requires native Windows ARM64.".into());
    }
    if Duration::from_millis(bootstrap_milliseconds) >= WORK_LIMIT {
        return Err("Push sanity bootstrap exhausted the shared allowance; push blocked.".into());
    }
    let started = Instant::now()
        .checked_sub(Duration::from_millis(bootstrap_milliseconds))
        .ok_or("Push bootstrap start predates the monotonic clock.")?;
    let temporary = super::canonical_path(std::env::temp_dir())?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let directory = temporary.join(format!("prism-push-sanity-{}-{nonce}", std::process::id()));
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let before = bonsai_windows_process::power_status();
    let mut work = CheckSession {
        directory,
        started,
        sequence: 0,
    };
    let result = (|| {
        let commits = work.changed_paths_by_commit(root, updates)?;
        for (number, (commit, paths)) in commits.iter().enumerate() {
            let source = work.checkout_snapshot(root, commit, number)?;
            work.check_snapshot(&source, policy, paths)?;
        }
        Ok(format!(
            "Push sanity passed for {} immutable outgoing source tip(s); hosted compilation, analyzers and tests remain separate.",
            commits.len()
        ))
    })();
    let cleanup = if work.directory.parent() == Some(temporary.as_path()) {
        fs::remove_dir_all(&work.directory).map_err(|error| error.to_string())
    } else {
        Err("Scratch ownership changed.".into())
    };
    let after = bonsai_windows_process::power_status();
    let _ = writeln!(
        std::io::stderr().lock(),
        "Push sanity native power before={before:?}; after-cleanup={after:?}; elapsed={:?}.",
        work.started.elapsed()
    );
    cleanup.map_err(|error| {
        format!("Push sanity cleanup failed: {error}; original outcome={result:?}")
    })?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_check_session(operation: impl FnOnce(&mut CheckSession) -> Result<()>) -> Result<()> {
        let temporary = crate::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let directory = temporary.join(format!("prism-sanity-fixture-{nonce}"));
        fs::create_dir(&directory).map_err(|error| error.to_string())?;
        let mut work = CheckSession {
            directory: directory.clone(),
            started: Instant::now(),
            sequence: 0,
        };
        let result = operation(&mut work);
        if directory.parent() != Some(temporary.as_path()) {
            return Err("Fixture cleanup escaped temporary storage.".into());
        }
        fs::remove_dir_all(directory).map_err(|error| error.to_string())?;
        result
    }

    fn commit(work: &mut CheckSession, root: &Path, message: &str) -> Result<String> {
        work.run_git(root, &["add", "--all"])?;
        work.run_git(
            root,
            &[
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "core.hooksPath=",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "-m",
                message,
            ],
        )?;
        work.resolve_commit(root, "HEAD", false)?
            .ok_or_else(|| "Missing fixture commit.".into())
    }

    #[test]
    fn trusted_adapter_regressions_are_owned_by_foundation() -> Result<()> {
        with_check_session(|work| {
            let root = crate::canonical_path(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
            // Receipt admission is a native ARM64 operation. Other Windows
            // Foundation lanes still exercise parse-only policy isolation.
            let case = if cfg!(target_arch = "aarch64") {
                "all"
            } else {
                "syntax"
            };
            work.run_command(
                &root,
                "pwsh.exe",
                &[
                    "-NoLogo".into(),
                    "-NoProfile".into(),
                    "-NonInteractive".into(),
                    "-File".into(),
                    root.join(".github/ci/Test-SourceSanity.ps1")
                        .into_os_string(),
                    "-Case".into(),
                    case.into(),
                ],
                BTreeMap::new(),
            )?
            .into_stdout("source-sanity adapter regressions")?;
            Ok(())
        })
    }

    struct Fixture {
        root: PathBuf,
        broken: String,
        repaired: String,
        tag: String,
        index: Vec<u8>,
    }

    fn repository(work: &mut CheckSession) -> Result<Fixture> {
        let root = work.directory.join("repository");
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        work.run_git(&root, &["init", "--quiet"])?;
        fs::write(root.join("file with spaces.ps1"), "function broken {")
            .map_err(|error| error.to_string())?;
        fs::write(root.join("untouched.md"), "baseline").map_err(|error| error.to_string())?;
        let broken = commit(work, &root, "broken")?;
        work.run_git(
            &root,
            &[
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "tag.gpgsign=false",
                "tag",
                "-a",
                "v-broken",
                "-m",
                "broken",
                &broken,
            ],
        )?;
        let tag = String::from_utf8(work.run_git(&root, &["rev-parse", "v-broken"])?)
            .map_err(|error| error.to_string())?
            .trim()
            .to_owned();
        fs::write(root.join("file with spaces.ps1"), "function repaired {}")
            .map_err(|error| error.to_string())?;
        let repaired = commit(work, &root, "repaired")?;
        fs::write(root.join("file with spaces.ps1"), "staged repair")
            .map_err(|error| error.to_string())?;
        work.run_git(&root, &["add", "--all"])?;
        fs::write(root.join("file with spaces.ps1"), "unstaged repair")
            .map_err(|error| error.to_string())?;
        let index = work.run_git(&root, &["ls-files", "--stage", "-z"])?;
        Ok(Fixture {
            root,
            broken,
            repaired,
            tag,
            index,
        })
    }

    #[test]
    fn immutable_tips_peel_tags_union_bases_and_preserve_owner_state() -> Result<()> {
        with_check_session(|work| {
            let Fixture {
                root,
                broken,
                repaired,
                tag,
                index,
            } = repository(work)?;
            work.run_git(&root, &["replace", &broken, &repaired])?;
            let before = work.sequence;
            let commits = work.changed_paths_by_commit(
                &root,
                &[
                    RefUpdate {
                        local_oid: tag.clone(),
                        remote_oid: repaired.clone(),
                    },
                    RefUpdate {
                        local_oid: broken.clone(),
                        remote_oid: "f".repeat(40),
                    },
                    RefUpdate {
                        local_oid: repaired.clone(),
                        remote_oid: broken.clone(),
                    },
                    RefUpdate {
                        local_oid: tag,
                        remote_oid: "0".repeat(40),
                    },
                ],
            )?;
            // Four distinct object lookups and three distinct comparisons,
            // including one full-tree listing shared by the branch and tag.
            assert_eq!(work.sequence - before, 7);
            assert_eq!(commits.len(), 2);
            assert!(commits[&broken].contains("untouched.md"));
            assert!(!commits[&repaired].contains("untouched.md"));
            let before = work.sequence;
            let snapshot = work.checkout_snapshot(&root, &broken, 0)?;
            assert_eq!(work.sequence - before, 1);
            assert_eq!(
                fs::read_to_string(snapshot.join("file with spaces.ps1"))
                    .map_err(|error| error.to_string())?,
                "function broken {"
            );
            assert!(snapshot.join(".git").is_dir());
            let before = work.sequence;
            work.check_snapshot(&snapshot, &root, &BTreeSet::from(["untouched.md".into()]))?;
            assert_eq!(work.sequence, before);
            assert_eq!(
                fs::read_to_string(root.join("file with spaces.ps1"))
                    .map_err(|error| error.to_string())?,
                "unstaged repair"
            );
            assert_eq!(work.run_git(&root, &["ls-files", "--stage", "-z"])?, index);
            Ok(())
        })
    }

    #[test]
    fn rejects_non_utf8_git_paths() {
        assert!(parse_git_paths(&[b'a', 0, 0xff]).is_err());
    }

    #[test]
    fn bundle_check_rejects_wrong_control_count_before_running_commands() -> Result<()> {
        with_check_session(|work| {
            let source = work.directory.join("bundle-fixture");
            fs::create_dir_all(source.join(".github/workflows"))
                .map_err(|error| error.to_string())?;
            let workflow = include_str!("../../../.github/workflows/foundation-bundle.yml")
                .replace(
                    "--expect-rust-test-count 8 --",
                    "--expect-rust-test-count 7 --",
                );
            fs::write(source.join(RELEASE_BUNDLE_WORKFLOW), workflow)
                .map_err(|error| error.to_string())?;
            fs::write(
                source.join("Cargo.toml"),
                include_str!("../../../Cargo.toml"),
            )
            .map_err(|error| error.to_string())?;
            let before = work.sequence;
            for path in [
                RELEASE_BUNDLE_WORKFLOW,
                "tools/source-sanity/src/bin/prism-release-check.rs",
            ] {
                let result = work.check_snapshot(&source, &source, &BTreeSet::from([path.into()]));
                assert!(result.is_err_and(|error| error.contains("bundle-release-check-controls")));
            }
            assert_eq!(work.sequence, before);
            Ok(())
        })
    }

    #[test]
    fn selects_only_the_required_shell_checks() -> Result<()> {
        let paths = ["README.md".into(), "src/lib.rs".into()];
        let checks = ShellChecks::select(&paths)?;
        let expected: [&str; 0] = [];
        assert_eq!(checks.scripts, expected);
        assert!(!checks.workflows);

        let paths = [
            "scripts/file with spaces.PS1".into(),
            "scripts/.psm1".into(),
            "scripts/check.p\u{ad}s1".into(),
            "docs/caf\u{e9}.md".into(),
        ];
        let checks = ShellChecks::select(&paths)?;
        assert_eq!(
            checks.scripts,
            [
                "scripts/file with spaces.PS1",
                "scripts/.psm1",
                "scripts/check.p\u{ad}s1",
                "docs/caf\u{e9}.md",
            ]
        );
        assert!(!checks.workflows);

        for path in [
            ".github/workflows/deleted.YAML",
            ".github/workflows/deleted.yml\n",
            ".github/ci/Test-Workflow.ps1",
            ".github/ci/Check-SourceSnapshot.ps1",
        ] {
            assert!(ShellChecks::select(&[path.into()])?.workflows);
        }
        assert!(ShellChecks::select(&["../escaped.md".into()]).is_err());
        Ok(())
    }
}
