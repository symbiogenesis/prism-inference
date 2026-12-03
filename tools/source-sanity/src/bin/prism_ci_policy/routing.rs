use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::{env, str};

use serde::{Deserialize, Serialize};
use serde_json::Value;

type Result<T> = std::result::Result<T, String>;
type Selections = BTreeMap<String, bool>;

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    workspace_members: BTreeSet<String>,
    workspace_root: PathBuf,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    manifest_path: PathBuf,
    dependencies: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    path: Option<PathBuf>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    shared: Vec<String>,
    ignored: Vec<String>,
    package_paths: BTreeMap<String, Vec<String>>,
    package_inputs: BTreeMap<String, Vec<String>>,
    groups: BTreeMap<String, Group>,
    workflows: BTreeMap<String, BTreeMap<String, String>>,
    matrices: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Group {
    packages: Vec<String>,
    exclude_packages: Vec<String>,
    groups: Vec<String>,
    paths: Vec<String>,
    observes: Vec<String>,
}

#[derive(Serialize)]
struct Plan {
    #[serde(skip_serializing_if = "Option::is_none")]
    packages: Option<BTreeSet<String>>,
    groups: Selections,
    full: bool,
    paths: BTreeSet<String>,
    reason: String,
}

fn config(root: &Path) -> Result<Config> {
    let data = fs::read(root.join(".github/ci/impact.json")).map_err(|error| error.to_string())?;
    serde_json::from_slice(&data).map_err(|error| error.to_string())
}

fn metadata(root: &Path) -> Result<Metadata> {
    let output = Command::new("cargo")
        .args([
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--locked",
            "--offline",
        ])
        .current_dir(root)
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    serde_json::from_slice(&output.stdout).map_err(|error| error.to_string())
}

fn matching(path: &[u8], pattern: &[u8], memo: &mut BTreeMap<(usize, usize), bool>) -> bool {
    let key = (path.len(), pattern.len());
    if let Some(&result) = memo.get(&key) {
        return result;
    }
    let result = if let Some(rest) = pattern.strip_prefix(b"**/") {
        matching(path, rest, memo)
            || path
                .iter()
                .enumerate()
                .any(|(index, byte)| *byte == b'/' && matching(&path[index + 1..], rest, memo))
    } else if let Some(rest) = pattern.strip_prefix(b"**") {
        (0..=path.len()).any(|index| matching(&path[index..], rest, memo))
    } else if let Some(rest) = pattern.strip_prefix(b"*") {
        let end = path
            .iter()
            .position(|byte| *byte == b'/')
            .unwrap_or(path.len());
        (0..=end).any(|index| matching(&path[index..], rest, memo))
    } else if let Some((&first, rest)) = pattern.split_first() {
        path.split_first().is_some_and(|(&byte, suffix)| {
            (first == byte || (first == b'?' && byte != b'/')) && matching(suffix, rest, memo)
        })
    } else {
        path.is_empty()
    };
    memo.insert(key, result);
    result
}

fn matches(path: &str, patterns: &[impl AsRef<str>]) -> bool {
    patterns.iter().any(|pattern| {
        matching(
            path.as_bytes(),
            pattern.as_ref().as_bytes(),
            &mut BTreeMap::new(),
        )
    })
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    Ok(output.stdout)
}

fn valid_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn successful_base(root: &Path, workflow: &str, after: &str) -> Option<String> {
    let repository = env::var("GITHUB_REPOSITORY").ok()?;
    let (owner, name) = repository.split_once('/')?;
    let safe_name = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
    };
    let token = env::var("GITHUB_TOKEN").ok()?;
    if !safe_name(owner)
        || !safe_name(name)
        || !safe_name(workflow)
        || token.is_empty()
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return None;
    }

    let url = format!(
        "https://api.github.com/repos/{repository}/actions/workflows/{workflow}/runs?branch=main&status=success&event=push&per_page=100"
    );
    // GitHub's hosted runners provide curl. Feed the token through stdin so
    // it stays out of the command line, and keep the original API deadline.
    let mut curl = Command::new("curl")
        .args([
            "--disable",
            "--silent",
            "--fail",
            "--max-time",
            "20",
            "--config",
            "-",
            "--header",
            "Accept: application/vnd.github+json",
            "--user-agent",
            "workspace-ci-impact",
            &url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    let written = curl.stdin.take().is_some_and(|mut input| {
        writeln!(input, "header = \"Authorization: Bearer {token}\"").is_ok()
    });
    let output = curl.wait_with_output().ok()?;
    if !written || !output.status.success() {
        return None;
    }
    let payload: Value = serde_json::from_slice(&output.stdout).ok()?;
    payload["workflow_runs"]
        .as_array()?
        .iter()
        .filter_map(|run| run["head_sha"].as_str())
        .find(|candidate| {
            *candidate != after
                && valid_sha(candidate)
                && git(root, &["merge-base", "--is-ancestor", candidate, after]).is_ok()
        })
        .map(ToOwned::to_owned)
}

fn changed(root: &Path, comparison: &[&str]) -> Result<BTreeSet<String>> {
    let mut args = vec!["diff", "--no-renames", "--name-only", "-z"];
    args.extend(comparison);
    args.push("--");
    let bytes = git(root, &args)?;
    // Unknown path encodings select full validation instead of dropping files.
    let paths = str::from_utf8(&bytes).map_err(|error| error.to_string())?;
    Ok(paths
        .split('\0')
        .filter(|path| !path.is_empty())
        .map(str::to_owned)
        .collect())
}

struct Workspace<'a> {
    packages: BTreeSet<&'a str>,
    manifests: BTreeSet<String>,
    owners: Vec<(String, &'a str)>,
    consumers: BTreeMap<&'a str, BTreeSet<&'a str>>,
}

fn workspace<'a>(meta: &'a Metadata, config: &Config) -> Result<Workspace<'a>> {
    let mut packages = BTreeMap::new();
    let mut directories = BTreeMap::new();
    let mut manifests = BTreeSet::new();
    for package in meta
        .packages
        .iter()
        .filter(|p| meta.workspace_members.contains(&p.id))
    {
        let parent = package
            .manifest_path
            .parent()
            .ok_or("Package lacks a directory")?;
        let relative = package
            .manifest_path
            .strip_prefix(&meta.workspace_root)
            .map_err(|error| error.to_string())?
            .to_str()
            .ok_or("Non-UTF-8 workspace manifest path")?
            .replace('\\', "/");
        if packages.insert(package.name.as_str(), package).is_some()
            || directories.insert(parent, package.name.as_str()).is_some()
        {
            return Err("Ambiguous Cargo workspace members".into());
        }
        manifests.insert(relative);
    }
    if packages.len() != meta.workspace_members.len() {
        return Err("Incomplete Cargo workspace metadata".into());
    }
    let mut owners = Vec::new();
    for (&directory, &name) in &directories {
        let relative = directory
            .strip_prefix(&meta.workspace_root)
            .map_err(|error| error.to_string())?
            .to_str()
            .ok_or("Non-UTF-8 workspace member directory")?
            .replace('\\', "/");
        owners.push((relative, name));
    }
    owners.sort_by_key(|(directory, _)| std::cmp::Reverse(directory.len()));
    let mut consumers = BTreeMap::<_, BTreeSet<_>>::new();
    for (&consumer, package) in &packages {
        for dependency in &package.dependencies {
            if let Some(name) = dependency
                .path
                .as_deref()
                .and_then(|path| directories.get(path))
            {
                consumers.entry(*name).or_default().insert(consumer);
            }
        }
    }
    for group in config.groups.values() {
        if group
            .packages
            .iter()
            .any(|name| name != "*" && !packages.contains_key(name.as_str()))
            || group
                .groups
                .iter()
                .any(|name| !config.groups.contains_key(name))
        {
            return Err("CI group references an unknown workspace package or group".into());
        }
    }
    if config
        .package_inputs
        .keys()
        .chain(config.package_paths.keys())
        .any(|name| !packages.contains_key(name.as_str()))
    {
        return Err("CI input map references an unknown workspace package".into());
    }
    Ok(Workspace {
        packages: packages.into_keys().collect(),
        manifests,
        owners,
        consumers,
    })
}

fn owning_package<'a>(
    path: &str,
    owners: &[(String, &'a str)],
    config: &Config,
) -> Option<&'a str> {
    owners.iter().find_map(|(directory, name)| {
        let owns_path = config.package_paths.get(*name).map_or_else(
            || {
                if directory.is_empty() {
                    matches(
                        path,
                        &[
                            "src/**",
                            "tests/**/*.rs",
                            "examples/**",
                            "benches/**",
                            "build.rs",
                        ],
                    )
                } else {
                    path.strip_prefix(directory.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
                }
            },
            |patterns| matches(path, patterns),
        );
        owns_path.then_some(*name)
    })
}

fn select(meta: &Metadata, config: &Config, mut plan: Plan) -> Result<Plan> {
    let Workspace {
        packages,
        manifests,
        owners,
        consumers,
    } = workspace(meta, config)?;
    let mut affected = BTreeSet::<&str>::new();
    let mut selected: Selections = config
        .groups
        .keys()
        .map(|name| (name.clone(), false))
        .collect();
    for path in &plan.paths {
        if matches(path, &config.shared) {
            plan.full = true;
            plan.reason = "shared build or CI input".into();
        }
        if (path == "Cargo.toml" || path.ends_with("/Cargo.toml")) && !manifests.contains(path) {
            plan.full = true;
            plan.reason = "added or removed workspace manifest".into();
        }
        let owner = owning_package(path, &owners, config);
        let mut known = owner.is_some();
        affected.extend(owner);
        for (name, patterns) in &config.package_inputs {
            if matches(path, patterns) {
                affected.insert(name.as_str());
                known = true;
            }
        }
        for (name, group) in &config.groups {
            let belongs = matches(path, &group.paths);
            known |= belongs;
            if (belongs || matches(path, &group.observes))
                && let Some(flag) = selected.get_mut(name)
            {
                *flag = true;
            }
        }
        if !known && !matches(path, &config.ignored) {
            plan.full = true;
            plan.reason = "unclassified input (conservative full validation)".into();
        }
    }

    let mut pending: Vec<_> = affected.iter().copied().collect();
    while let Some(name) = pending.pop() {
        if let Some(consumers) = consumers.get(name) {
            for &consumer in consumers {
                if affected.insert(consumer) {
                    pending.push(consumer);
                }
            }
        }
    }
    for (name, group) in &config.groups {
        let watched = affected.iter().any(|package| {
            !group
                .exclude_packages
                .iter()
                .any(|excluded| excluded == *package)
                && group
                    .packages
                    .iter()
                    .any(|watch| watch == "*" || watch == *package)
        });
        if watched && let Some(flag) = selected.get_mut(name) {
            *flag = true;
        }
    }
    for _ in 0..config.groups.len() {
        for (name, group) in &config.groups {
            if group
                .groups
                .iter()
                .any(|dependency| selected.get(dependency) == Some(&true))
                && let Some(flag) = selected.get_mut(name)
            {
                *flag = true;
            }
        }
    }
    if plan.full {
        affected = packages;
        for value in selected.values_mut() {
            *value = true;
        }
    }
    plan.packages = Some(affected.into_iter().map(ToOwned::to_owned).collect());
    plan.groups = selected;
    Ok(plan)
}

fn write_environment_file(variable: &str, content: &str) -> Result<()> {
    if let Some(path) = env::var_os(variable) {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut file| file.write_all(content.as_bytes()))
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn output(plan: &Plan, config: &Config) -> Result<()> {
    let json = serde_json::to_string(plan).map_err(|error| error.to_string())?;
    writeln!(io::stdout().lock(), "{json}").map_err(|error| error.to_string())?;
    let mut lines = format!("plan={json}\n");
    if let Some(packages) = &plan.packages {
        let array = serde_json::to_string(packages).map_err(|error| error.to_string())?;
        writeln!(lines, "packages={array}").map_err(|error| error.to_string())?;
    }
    for (name, selected) in &plan.groups {
        writeln!(lines, "{name}={selected}").map_err(|error| error.to_string())?;
    }
    for (name, choices) in &config.matrices {
        let mut selected = Vec::new();
        for (candidate, group) in choices {
            if *plan
                .groups
                .get(group)
                .ok_or("CI matrix references an unknown group")?
            {
                selected.push(candidate);
            }
        }
        let array = serde_json::to_string(&selected).map_err(|error| error.to_string())?;
        writeln!(lines, "{name}={array}").map_err(|error| error.to_string())?;
    }
    write_environment_file("GITHUB_OUTPUT", &lines)?;
    let groups: Vec<_> = plan
        .groups
        .iter()
        .filter(|&(_, value)| *value)
        .map(|(name, _)| name.as_str())
        .collect();
    let mut summary = String::new();
    if let Some(packages) = &plan.packages {
        let packages = packages
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(summary, "Affected crates: {packages}\n").map_err(|error| error.to_string())?;
    }
    let selected = if groups.is_empty() {
        "none".to_owned()
    } else {
        groups.join(", ")
    };
    writeln!(
        summary,
        "Selected groups: {selected}\n\nSelection: {}",
        plan.reason
    )
    .map_err(|error| error.to_string())?;
    write_environment_file("GITHUB_STEP_SUMMARY", &summary)
}

fn start_plan(comparison: Result<BTreeSet<String>>, reason: &str) -> Plan {
    match comparison {
        Ok(paths) => Plan {
            packages: None,
            groups: BTreeMap::new(),
            full: false,
            paths,
            reason: reason.into(),
        },
        Err(reason) => Plan {
            packages: None,
            groups: BTreeMap::new(),
            full: true,
            paths: BTreeSet::new(),
            reason,
        },
    }
}

pub(super) fn impact(root: &Path, workflow: &str) -> Result<()> {
    let config = config(root)?;
    let after = env::var("GITHUB_SHA").unwrap_or_default();
    let comparison = if env::var("GITHUB_EVENT_NAME").as_deref() == Ok("push") {
        valid_sha(&after)
            .then(|| successful_base(root, workflow, &after))
            .flatten()
            .ok_or_else(|| "no successful ancestor baseline".to_owned())
            .and_then(|before| changed(root, &[&before, &after]))
    } else {
        Err("manual full validation".into())
    };
    let plan = start_plan(comparison, "changes since successful validation");
    output(&select(&metadata(root)?, &config, plan)?, &config)
}

const SOURCE_GROUPS: &[(&str, &[&str])] = &[
    ("markdown", &["**/*.md", ".rumdl.toml"]),
    (
        "standards",
        &[
            "**/*.ps1",
            "**/*.psm1",
            "**/*.psd1",
            "**/*.cs",
            "tools/validation/**",
            ".editorconfig",
            "global.json",
        ],
    ),
    (
        "probe",
        &[
            "tools/rust-trial/fixtures/**",
            "config/rust-nightly-trial.json",
            "rust-toolchain.toml",
            "tests/Test-RustNightly.ps1",
            "scripts/Bonsai.Common.psm1",
            "scripts/Bonsai.Native.psm1",
            ".github/actions/rust-toolchain/**",
        ],
    ),
    (
        "parity",
        &[
            "Cargo.toml",
            "Cargo.lock",
            "src/**",
            "server/**",
            "tools/gguf/**",
            "tools/native-hash/**",
            "tools/neon-dot/**",
            "tools/ternary/**",
            "tools/prism/**",
            "tools/hexagon-native/**",
            "tools/hexagon-runtime/**",
            "tests/**/*.rs",
            "tests/fixtures/**",
            "tests/upstream_prism/**",
            "examples/**",
            "rust-toolchain.toml",
            "clippy.toml",
            "rustfmt.toml",
            ".cargo/**",
            ".github/actions/rust-toolchain/**",
        ],
    ),
    (
        "audit",
        &[
            "Cargo.toml",
            "**/Cargo.toml",
            "Cargo.lock",
            "rust-toolchain.toml",
        ],
    ),
    (
        "cross_check",
        &[
            "Cargo.toml",
            "**/Cargo.toml",
            "Cargo.lock",
            "src/**",
            "server/**",
            "tools/**/*.rs",
            "tests/**/*.rs",
            "tests/fixtures/**",
            "tests/upstream_prism/**",
            "examples/**",
            "rust-toolchain.toml",
            "clippy.toml",
            "rustfmt.toml",
            ".cargo/**",
            ".github/actions/rust-toolchain/**",
        ],
    ),
];

fn source_plan(mut plan: Plan, event: &str, reference: &str) -> Plan {
    if plan.paths.iter().any(|path| {
        matches(
            path,
            &[
                ".github/workflows/source-checks.yml",
                ".github/ci/**",
                "tools/source-sanity/**",
            ],
        )
    }) {
        plan.full = true;
        plan.reason = "shared source-check workflow or helper input".into();
    }
    let owner_branch = (event == "push" && reference == "refs/heads/main")
        || (event == "workflow_dispatch" && reference.starts_with("refs/heads/"));
    plan.groups = SOURCE_GROUPS
        .iter()
        .map(|&(name, patterns)| {
            let eligible = match name {
                "standards" | "probe" => owner_branch,
                "parity" => matches!(event, "pull_request" | "workflow_dispatch"),
                "cross_check" => matches!(event, "push" | "pull_request" | "workflow_dispatch"),
                _ => true,
            };
            let selected =
                eligible && (plan.full || plan.paths.iter().any(|p| matches(p, patterns)));
            (name.to_owned(), selected)
        })
        .collect();
    plan
}

fn pull_request_paths(root: &Path) -> Result<BTreeSet<String>> {
    if !env::var("GITHUB_SHA").is_ok_and(|revision| valid_sha(&revision)) {
        return Err("A complete checkout revision is required".into());
    }
    let path = env::var_os("GITHUB_EVENT_PATH").ok_or("Missing pull-request event payload")?;
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let event: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let request = &event["pull_request"];
    let sha = |side| {
        request[side]["sha"]
            .as_str()
            .filter(|value| valid_sha(value))
            .ok_or("Invalid pull-request base or head")
    };
    let comparison = format!("{}...{}", sha("base")?, sha("head")?);
    changed(root, &[&comparison])
}

pub(super) fn source_checks(root: &Path) -> Result<()> {
    let event = env::var("GITHUB_EVENT_NAME").map_err(|error| error.to_string())?;
    let reference = env::var("GITHUB_REF").unwrap_or_default();
    let (comparison, reason) = match event.as_str() {
        "workflow_dispatch" => (Err("manual eligible checks".into()), ""),
        "pull_request" => (pull_request_paths(root), "pull-request merge-base changes"),
        "push" => {
            let after = env::var("GITHUB_SHA").unwrap_or_default();
            let before = valid_sha(&after)
                .then(|| successful_base(root, "source-checks.yml", &after))
                .flatten();
            let paths = before
                .ok_or_else(|| "no successful source-check ancestor baseline".to_owned())
                .and_then(|before| changed(root, &[&before, &after]));
            (paths, "changes since successful source checks")
        }
        _ => return Err("Unsupported source-check event".into()),
    };
    let plan = source_plan(start_plan(comparison, reason), &event, &reference);
    output(&plan, &Config::default())
}

fn gate_errors(
    needs: &Value,
    jobs: &BTreeMap<String, String>,
    groups: Option<&BTreeSet<&str>>,
) -> Result<Vec<String>> {
    let needs = needs.as_object().ok_or("Malformed CI job results")?;
    let changes = needs.get("changes").ok_or("Missing CI impact selection")?;
    if changes["result"].as_str() != Some("success") {
        return Err("CI impact selection did not succeed".into());
    }
    if needs.len() != jobs.len() + 1 || jobs.keys().any(|key| !needs.contains_key(key)) {
        return Err("CI gate dependencies and routing map disagree".into());
    }
    let encoded = changes["outputs"]["plan"]
        .as_str()
        .ok_or("Missing CI selection")?;
    let plan: Value = serde_json::from_str(encoded).map_err(|error| error.to_string())?;
    let selected = plan["groups"]
        .as_object()
        .ok_or("Malformed CI selection groups")?;
    if let Some(groups) = groups
        && selected.keys().map(String::as_str).collect::<BTreeSet<_>>() != *groups
    {
        return Err("Source-check groups differ".into());
    }
    let mut errors = Vec::new();
    for (job, group) in jobs {
        let expected = selected
            .get(group)
            .and_then(Value::as_bool)
            .ok_or("Expected a boolean CI selection")?;
        let result = needs[job]["result"]
            .as_str()
            .ok_or("Missing CI job result")?;
        if result != "success" && (expected || result != "skipped") {
            errors.push(format!("{job}: selected={expected}, result={result}"));
        }
    }
    Ok(errors)
}

fn summary_cell(value: &(impl Serialize + ?Sized)) -> Result<String> {
    serde_json::to_string(value)
        .map(|text| text.replace('|', "&#124;"))
        .map_err(|error| error.to_string())
}

pub(super) fn gate(root: &Path, workflow: &str) -> Result<()> {
    let source = workflow == "source-checks";
    let jobs = if source {
        [
            ("markdown", "markdown"),
            ("standards", "standards"),
            ("probe", "probe"),
            ("compatibility", "probe"),
            ("model-free", "parity"),
            ("dependency-audit", "audit"),
            ("cross-check", "cross_check"),
        ]
        .into_iter()
        .map(|(name, group)| (name.to_owned(), group.to_owned()))
        .collect()
    } else {
        config(root)?
            .workflows
            .remove(workflow)
            .ok_or("Unknown CI workflow")?
    };
    let encoded = env::var("CI_NEEDS").map_err(|error| error.to_string())?;
    let needs: Value = serde_json::from_str(&encoded).map_err(|error| error.to_string())?;
    let groups = source.then(|| SOURCE_GROUPS.iter().map(|&(name, _)| name).collect());
    let errors = match gate_errors(&needs, &jobs, groups.as_ref()) {
        Ok(errors) => errors,
        Err(error) => vec![error],
    };
    let mut summary = format!("CI aggregate: {}\n\n", summary_cell(&workflow)?);
    for key in ["GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"] {
        let value = env::var(key).unwrap_or_else(|_| "unknown".into());
        writeln!(summary, "{key}: {}\n", summary_cell(&value)?)
            .map_err(|error| error.to_string())?;
    }
    summary.push_str("| Dependency | Result |\n| --- | --- |\n");
    if let Some(needs) = needs.as_object() {
        for (name, outcome) in needs {
            let result = outcome["result"].as_str().unwrap_or("missing or malformed");
            writeln!(
                summary,
                "| {} | {} |",
                summary_cell(name)?,
                summary_cell(&result)?
            )
            .map_err(|error| error.to_string())?;
        }
    }
    let verdict = if errors.is_empty() {
        "Passed"
    } else {
        "Rejected"
    };
    writeln!(summary, "\n{verdict}: {}", summary_cell(&errors)?)
        .map_err(|error| error.to_string())?;
    summary.push_str(
        "\nOpen the first failed dependency for the original command and diagnostic. A selected skip, cancellation, or missing result also rejects the gate.\n",
    );
    write_environment_file("GITHUB_STEP_SUMMARY", &summary)?;
    if errors.is_empty() {
        writeln!(io::stdout().lock(), "All selected CI groups passed.")
            .map_err(|error| error.to_string())
    } else {
        Err(errors.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn path_patterns_keep_single_stars_inside_components() {
        assert!(matches("tests/a.rs", &["tests/**/*.rs"]));
        assert!(matches("tests/a/b.rs", &["tests/**/*.rs"]));
        assert!(!matches("tests/a/b.rs", &["tests/*.rs"]));
        assert!(matches(
            "scripts/Bonsai.PrismSource.psm1",
            &["scripts/Bonsai.Prism*.psm1"]
        ));
    }

    #[test]
    fn routing_expands_reverse_dependencies_and_unknown_inputs() -> Result<()> {
        let root = env::temp_dir();
        let core = root.join("core");
        let app = root.join("app");
        let meta = Metadata {
            workspace_members: ["core".to_owned(), "app".to_owned()].into_iter().collect(),
            workspace_root: root,
            packages: vec![
                Package {
                    id: "core".into(),
                    name: "core".into(),
                    manifest_path: core.join("Cargo.toml"),
                    dependencies: vec![],
                },
                Package {
                    id: "app".into(),
                    name: "app".into(),
                    manifest_path: app.join("Cargo.toml"),
                    dependencies: vec![Dependency { path: Some(core) }],
                },
            ],
        };
        let config: Config = serde_json::from_value(json!({
            "groups": { "check": { "packages": ["app"] }, "gate": { "groups": ["check"] } }
        }))
        .map_err(|error| error.to_string())?;
        let plan = select(
            &meta,
            &config,
            start_plan(Ok(["core/src/lib.rs".into()].into()), ""),
        )?;
        assert!(!plan.full);
        assert_eq!(
            plan.groups,
            BTreeMap::from([("check".to_owned(), true), ("gate".to_owned(), true)])
        );
        assert_eq!(
            plan.packages,
            Some(BTreeSet::from(["app".to_owned(), "core".to_owned()]))
        );
        let unknown = select(
            &meta,
            &config,
            start_plan(Ok(["moved/Cargo.toml".into()].into()), ""),
        )?;
        assert!(unknown.full);
        Ok(())
    }

    #[test]
    fn source_events_preserve_eligibility() {
        let plan =
            |event, reference| source_plan(start_plan(Err("full".into()), ""), event, reference);
        let pull = plan("pull_request", "refs/pull/7/merge");
        assert!(pull.groups["parity"]);
        assert!(pull.groups["audit"]);
        assert!(pull.groups["cross_check"]);
        assert!(!pull.groups["standards"]);
        let push = plan("push", "refs/heads/main");
        assert!(push.groups["probe"]);
        assert!(push.groups["cross_check"]);
        assert!(!push.groups["parity"]);
        let candidate = plan("workflow_dispatch", "refs/heads/ci/candidate");
        assert!(candidate.groups.values().all(|&selected| selected));
        let tag = plan("workflow_dispatch", "refs/tags/v1.0.0");
        assert!(!tag.groups["standards"]);
        assert!(!tag.groups["probe"]);
        assert!(tag.groups["cross_check"]);
    }

    #[test]
    fn aggregate_allows_only_unselected_skips() -> Result<()> {
        let jobs = [("check".into(), "group".into())].into();
        for (selected, outcome, passes) in [
            (true, "success", true),
            (true, "skipped", false),
            (false, "skipped", true),
            (false, "cancelled", false),
        ] {
            let needs = json!({
                "changes": { "result": "success", "outputs": {
                    "plan": json!({ "groups": { "group": selected } }).to_string()
                } },
                "check": { "result": outcome }
            });
            assert_eq!(gate_errors(&needs, &jobs, None)?.is_empty(), passes);
        }
        Ok(())
    }
}
