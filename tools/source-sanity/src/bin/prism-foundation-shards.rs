//! Assign default Cargo tests and doctests to disjoint Foundation CI shards.
#![forbid(unsafe_code)]

#[path = "../hosted_source.rs"]
mod hosted_source;

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::ffi::{OsStr, OsString};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::{env, fs};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

type Result<T> = std::result::Result<T, String>;
type Identity = (String, String, String);
type Features = BTreeMap<String, BTreeSet<String>>;
type Inventory = (
    BTreeSet<Identity>,
    Vec<(String, String, String, &'static str)>,
);

const TOOLCHAIN: &str = "+nightly-2026-11-09";
const LIB_KINDS: &[&str] = &["lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"];

#[derive(Deserialize)]
struct Metadata {
    version: u32,
    packages: Vec<Package>,
    workspace_members: BTreeSet<String>,
    workspace_root: PathBuf,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    targets: Vec<Target>,
    features: BTreeMap<String, Vec<String>>,
}

#[derive(Deserialize)]
struct Target {
    name: String,
    kind: Vec<String>,
    test: bool,
    doctest: bool,
    #[serde(default, rename = "required-features")]
    required_features: Vec<String>,
}

#[derive(Deserialize)]
struct UnitGraph {
    version: u32,
    roots: Vec<usize>,
    units: Vec<Unit>,
}

#[derive(Deserialize)]
struct Unit {
    pkg_id: String,
    platform: Option<String>,
    mode: String,
    features: Vec<String>,
    target: UnitTarget,
}

#[derive(Deserialize)]
struct UnitTarget {
    name: String,
    kind: Vec<String>,
}

#[derive(Serialize)]
struct Coverage {
    shards: Vec<Vec<Identity>>,
    disabled: Vec<(String, String, String, &'static str)>,
    additional_unit_roots: Vec<Identity>,
}

#[derive(Serialize)]
struct Receipt<'a> {
    index: usize,
    count: usize,
    target: &'a str,
    feature_query: Vec<String>,
    resolved_features: &'a Features,
    coverage: &'a Coverage,
    commands: &'a [Vec<String>],
}

struct Options {
    index: usize,
    count: usize,
    manifest: PathBuf,
    evidence: PathBuf,
}

fn options() -> Result<Options> {
    let mut args = env::args_os().skip(1);
    let mut values = BTreeMap::new();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("Missing shard option value")?;
        if values.insert(flag, value).is_some() {
            return Err("Duplicate shard option".into());
        }
    }
    let number = |flag: &str, value: OsString| {
        value
            .to_str()
            .and_then(|text| text.parse::<usize>().ok())
            .ok_or_else(|| format!("Invalid {flag}"))
    };
    let take = |values: &mut BTreeMap<OsString, OsString>, flag: &str| {
        values
            .remove(OsStr::new(flag))
            .ok_or_else(|| format!("Missing {flag}"))
    };
    let index = number("--index", take(&mut values, "--index")?)?;
    let count = values
        .remove(OsStr::new("--count"))
        .map_or(Ok(4), |value| number("--count", value))?;
    let manifest = take(&mut values, "--manifest")?.into();
    let evidence = take(&mut values, "--evidence")?.into();
    if !values.is_empty() || index >= count {
        return Err("Invalid shard options or shard index".into());
    }
    Ok(Options {
        index,
        count,
        manifest,
        evidence,
    })
}

fn selected<'a>(
    metadata: &'a Metadata,
    selected: &[String],
) -> Result<BTreeMap<String, &'a Package>> {
    if metadata.version != 1 || selected.is_empty() {
        return Err("Expected Cargo metadata v1 and selected packages".into());
    }
    let members: BTreeMap<_, _> = metadata
        .packages
        .iter()
        .filter(|package| metadata.workspace_members.contains(&package.id))
        .map(|package| (package.name.as_str(), package))
        .collect();
    if members.len() != metadata.workspace_members.len() {
        return Err("Ambiguous or incomplete Cargo workspace metadata".into());
    }
    let mut result = BTreeMap::new();
    for name in selected {
        let package = members
            .get(name.as_str())
            .ok_or("Selected package is absent from metadata")?;
        if result.insert(name.clone(), *package).is_some() {
            return Err("Duplicate selected package".into());
        }
    }
    Ok(result)
}

fn default_features(package: &Package) -> BTreeSet<String> {
    let mut enabled = BTreeSet::new();
    if package.features.contains_key("default") {
        let mut pending = vec!["default"];
        while let Some(feature) = pending.pop() {
            if enabled.insert(feature.to_owned())
                && let Some(aliases) = package.features.get(feature)
            {
                pending.extend(aliases.iter().filter_map(|alias| {
                    package
                        .features
                        .contains_key(alias)
                        .then_some(alias.as_str())
                }));
            }
        }
    }
    enabled
}

fn target_kind(kinds: &[String]) -> Result<&str> {
    if !kinds.is_empty() && kinds.iter().all(|kind| LIB_KINDS.contains(&kind.as_str())) {
        return Ok("lib");
    }
    if let [kind] = kinds
        && matches!(
            kind.as_str(),
            "bin" | "test" | "example" | "bench" | "custom-build"
        )
    {
        return Ok(kind);
    }
    Err(format!("Unsupported Cargo target kinds: {kinds:?}"))
}

fn inventory(packages: &BTreeMap<String, &Package>, enabled: &Features) -> Result<Inventory> {
    if !enabled.keys().eq(packages.keys()) {
        return Err("Resolved Cargo features must cover exactly the selected packages".into());
    }
    let mut tests = BTreeSet::new();
    let mut skipped = Vec::new();
    for (name, package) in packages {
        let features = &enabled[name];
        let mut seen = BTreeSet::new();
        for target in &package.targets {
            let kind = target_kind(&target.kind)?;
            if !seen.insert((kind, &target.name)) {
                return Err("Duplicate Cargo target identity".into());
            }
            if target
                .required_features
                .iter()
                .any(|feature| !package.features.contains_key(feature))
            {
                return Err("Required Cargo feature is missing from the package".into());
            }
            let identity = || (name.clone(), kind.to_owned(), target.name.clone());
            if target
                .required_features
                .iter()
                .any(|feature| !features.contains(feature))
            {
                let (package, kind, target) = identity();
                skipped.push((package, kind, target, "disabled required features"));
                continue;
            }
            if matches!(kind, "bench" | "custom-build") {
                continue;
            }
            if target.test {
                tests.insert(identity());
            }
            if kind == "lib" && target.doctest {
                tests.insert((name.clone(), "doc".into(), target.name.clone()));
            }
        }
    }
    Ok((tests, skipped))
}

fn resolved_features(
    packages: &BTreeMap<String, &Package>,
    graph: &UnitGraph,
    build_target: &str,
) -> Result<Features> {
    if graph.version != 1 || build_target.is_empty() {
        return Err("Expected Cargo unit graph v1 and an explicit build target".into());
    }
    let mut enabled = BTreeMap::new();
    let mut roots = BTreeSet::new();
    for &index in &graph.roots {
        let unit = graph
            .units
            .get(index)
            .ok_or("Cargo unit graph has an invalid root index")?;
        let (name, package) = packages
            .iter()
            .find(|(_, package)| package.id == unit.pkg_id)
            .ok_or("Cargo test root is outside selected packages")?;
        let target = &unit.target;
        if !package
            .targets
            .iter()
            .any(|item| item.name == target.name && item.kind == target.kind)
        {
            return Err(format!(
                "Cargo test root is absent from metadata: {name}/{}",
                target.name
            ));
        }
        let host_proc_macro =
            unit.platform.is_none() && target.kind.iter().any(|kind| kind == "proc-macro");
        if unit.platform.as_deref() != Some(build_target) && !host_proc_macro {
            return Err(format!(
                "Cargo root target mismatch: {name}/{}",
                target.name
            ));
        }
        let features: BTreeSet<_> = unit.features.iter().cloned().collect();
        if features.len() != unit.features.len()
            || features
                .iter()
                .any(|feature| !package.features.contains_key(feature))
        {
            return Err(format!(
                "Invalid resolved Cargo root features: {name}/{}",
                target.name
            ));
        }
        match enabled.entry(name.clone()) {
            Entry::Occupied(existing) => {
                if existing.get() != &features {
                    return Err(format!("Cargo root feature sets disagree for {name}"));
                }
            }
            Entry::Vacant(vacant) => {
                vacant.insert(features);
            }
        }
        let kind = target_kind(&target.kind)?;
        match unit.mode.as_str() {
            "test" | "doctest" => {
                let kind = if unit.mode == "doctest" { "doc" } else { kind };
                roots.insert((name.clone(), kind.into(), target.name.clone()));
            }
            "build" => {}
            _ => return Err(format!("Unsupported Cargo root mode: {}", unit.mode)),
        }
    }
    for (name, package) in packages {
        if let Entry::Vacant(entry) = enabled.entry(name.clone()) {
            if package
                .targets
                .iter()
                .any(|target| !target.required_features.is_empty())
            {
                return Err(format!(
                    "No resolved Cargo root features for gated package {name}"
                ));
            }
            entry.insert(default_features(package));
        }
    }
    let (expected, _) = inventory(packages, &enabled)?;
    // Cargo can execute doctests without a separate root in the unit graph.
    let missing: Vec<_> = expected
        .difference(&roots)
        .filter(|(_, kind, _)| kind != "doc")
        .collect();
    let additional: Vec<_> = roots.difference(&expected).collect();
    if !missing.is_empty() || !additional.is_empty() {
        return Err(format!(
            "Cargo unit graph coverage differs: missing={missing:?}, additional={additional:?}"
        ));
    }
    Ok(enabled)
}

fn partition(
    packages: &BTreeMap<String, &Package>,
    enabled: &Features,
    count: usize,
) -> Result<Coverage> {
    if count == 0 {
        return Err("Expected a positive shard count".into());
    }
    let (tests, disabled) = inventory(packages, enabled)?;
    let mut selectors = BTreeMap::<(String, String), Vec<Identity>>::new();
    for (package, kind, target) in &tests {
        let name = if matches!(kind.as_str(), "lib" | "doc") {
            String::new()
        } else {
            target.clone()
        };
        selectors.entry((kind.clone(), name)).or_default().push((
            package.clone(),
            kind.clone(),
            target.clone(),
        ));
    }
    let mut loads = vec![0_usize; count];
    let mut shards = vec![Vec::new(); count];
    for (kind, owner) in [("lib", 0), ("doc", 1 % count)] {
        if let Some(group) = selectors.remove(&(kind.into(), String::new())) {
            loads[owner] += 1;
            shards[owner].extend(group);
        }
    }
    for group in selectors.into_values() {
        let owner = loads
            .iter()
            .enumerate()
            .min_by_key(|&(index, load)| (*load, index))
            .ok_or("No correctness shards")?
            .0;
        loads[owner] += 1;
        shards[owner].extend(group);
    }
    for shard in &mut shards {
        shard.sort();
    }
    let flattened: BTreeSet<_> = shards.iter().flatten().cloned().collect();
    if flattened != tests || shards.iter().map(Vec::len).sum::<usize>() != tests.len() {
        return Err("Cargo test inventory was lost or duplicated".into());
    }
    let mut additional_unit_roots = Vec::new();
    if tests.iter().any(|(_, kind, _)| kind == "lib") {
        for (name, package) in packages {
            for target in &package.targets {
                if target_kind(&target.kind)? == "lib" && !target.test {
                    additional_unit_roots.push((name.clone(), "lib".into(), target.name.clone()));
                }
            }
        }
    }
    Ok(Coverage {
        shards,
        disabled,
        additional_unit_roots,
    })
}

fn package_selection(packages: &[String]) -> Vec<String> {
    packages
        .iter()
        .flat_map(|name| ["--package".to_owned(), name.clone()])
        .collect()
}

fn commands(tests: &[Identity], packages: &[String]) -> Vec<Vec<String>> {
    let mut result = Vec::new();
    let selection = package_selection(packages);
    let has_kind = |kind| tests.iter().any(|(_, test_kind, _)| test_kind == kind);
    let mut ordinary = Vec::new();
    if has_kind("lib") {
        ordinary.push("--lib".to_owned());
    }
    let named_targets = BTreeSet::from_iter(
        tests
            .iter()
            .filter(|(_, kind, _)| !matches!(kind.as_str(), "doc" | "lib"))
            .map(|(_, kind, name)| (kind, name)),
    );
    ordinary.extend(
        named_targets
            .into_iter()
            .flat_map(|(kind, name)| [format!("--{kind}"), name.clone()]),
    );
    if !ordinary.is_empty() {
        let mut command = selection.clone();
        command.extend(ordinary);
        result.push(command);
    }
    if has_kind("doc") {
        let mut command = selection;
        command.push("--doc".into());
        result.push(command);
    }
    result
}

fn emit(message: &str) -> Result<()> {
    writeln!(io::stdout().lock(), "{message}").map_err(|error| error.to_string())
}

fn cargo_json<T: DeserializeOwned>(arguments: &[String]) -> Result<T> {
    let output = Command::new("cargo")
        .args(arguments)
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "Cargo failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(|error| error.to_string())
}

fn outside_workspace(path: &Path, workspace: &Path) -> Result<()> {
    if !path.is_absolute() || path.to_string_lossy().contains('%') {
        return Err("Correctness evidence requires an expanded absolute directory".into());
    }
    let normalized = fs::canonicalize(path)
        .or_else(|_| {
            let ancestor = path
                .ancestors()
                .skip(1)
                .find_map(|parent| {
                    fs::canonicalize(parent)
                        .ok()
                        .map(|resolved| (parent, resolved))
                })
                .ok_or_else(|| io::Error::other("Evidence directory has no accessible parent"))?;
            path.strip_prefix(ancestor.0)
                .map(|relative| ancestor.1.join(relative))
                .map_err(io::Error::other)
        })
        .map_err(|error| error.to_string())?;
    let workspace = fs::canonicalize(workspace).map_err(|error| error.to_string())?;
    if normalized.starts_with(workspace)
        || normalized
            .components()
            .any(|component| component == std::path::Component::ParentDir)
    {
        return Err("Correctness evidence requires a directory outside the workspace".into());
    }
    Ok(())
}

fn run() -> Result<()> {
    if !hosted_source::admitted() {
        return Err("Complete correctness shards require GitHub Actions on main or a manually dispatched branch".into());
    }
    let options = options()?;
    let selected_names: Vec<String> =
        serde_json::from_str(&env::var("PRISM_PACKAGES").map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    let target = env::var("CARGO_BUILD_TARGET").map_err(|error| error.to_string())?;
    let manifest = fs::canonicalize(options.manifest).map_err(|error| error.to_string())?;
    let manifest = manifest.to_str().ok_or("Expected a UTF-8 manifest path")?;
    let metadata: Metadata = cargo_json(
        &[
            TOOLCHAIN,
            "metadata",
            "--manifest-path",
            manifest,
            "--format-version",
            "1",
            "--no-deps",
            "--locked",
            "--offline",
        ]
        .map(ToOwned::to_owned),
    )?;
    outside_workspace(&options.evidence, &metadata.workspace_root)?;
    let packages = selected(&metadata, &selected_names)?;
    let mut graph_command = [TOOLCHAIN, "test", "--manifest-path", manifest]
        .map(ToOwned::to_owned)
        .to_vec();
    graph_command.extend(package_selection(&selected_names));
    let test_flags = ["--target", &target, "--locked", "--offline", "--release"];
    graph_command.extend(test_flags.map(ToOwned::to_owned));
    graph_command.extend(["--unit-graph", "-Z", "unstable-options"].map(ToOwned::to_owned));
    emit(&format!(
        "Resolve test features without compiling: cargo {}",
        graph_command.join(" ")
    ))?;
    let graph = cargo_json(&graph_command)?;
    let enabled = resolved_features(&packages, &graph, &target)?;
    let coverage = partition(&packages, &enabled, options.count)?;
    let tests = &coverage.shards[options.index];
    let commands = commands(tests, &selected_names);
    let receipt = Receipt {
        index: options.index,
        count: options.count,
        target: &target,
        feature_query: std::iter::once("cargo".into())
            .chain(graph_command)
            .collect(),
        resolved_features: &enabled,
        coverage: &coverage,
        commands: &commands,
    };
    fs::create_dir_all(&options.evidence).map_err(|error| error.to_string())?;
    let evidence = options.evidence.join("correctness-shard.json");
    let document = serde_json::to_string_pretty(&receipt).map_err(|error| error.to_string())?;
    fs::write(evidence, document + "\n").map_err(|error| error.to_string())?;
    for selection in commands {
        let mut args = [TOOLCHAIN, "test", "--manifest-path", manifest]
            .map(ToOwned::to_owned)
            .to_vec();
        args.extend(selection);
        args.extend(test_flags.map(ToOwned::to_owned));
        args.push("--no-fail-fast".into());
        emit(&format!("Running: cargo {}", args.join(" ")))?;
        let status = Command::new("cargo")
            .args(args)
            .status()
            .map_err(|error| error.to_string())?;
        if !status.success() {
            return Err(format!("Cargo correctness command failed: {status}"));
        }
    }
    emit(&format!(
        "Correctness shard {}/{}: {} targets passed",
        options.index,
        options.count,
        tests.len()
    ))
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
    use super::*;

    const TARGET: &str = "native-target";

    fn gated_package() -> Result<Metadata> {
        serde_json::from_str(
            r#"{
                "version": 1,
                "workspace_root": "/workspace",
                "workspace_members": ["engine-id"],
                "packages": [{
                    "id": "engine-id",
                    "name": "engine",
                    "features": {"default": ["cli"], "cli": [], "native": []},
                    "targets": [
                        {"kind": ["lib"], "name": "engine", "test": true, "doctest": true},
                        {"kind": ["test"], "name": "device", "test": true, "doctest": false,
                         "required-features": ["native"]}
                    ]
                }]
            }"#,
        )
        .map_err(|error| error.to_string())
    }

    fn root_unit(name: &str, kind: &str, features: &[&str]) -> Unit {
        Unit {
            pkg_id: "engine-id".into(),
            platform: Some(TARGET.into()),
            mode: "test".into(),
            features: features.iter().map(|value| (*value).into()).collect(),
            target: UnitTarget {
                name: name.into(),
                kind: vec![kind.into()],
            },
        }
    }

    fn unit_graph() -> UnitGraph {
        UnitGraph {
            version: 1,
            roots: vec![0],
            units: vec![root_unit("engine", "lib", &["default", "cli"])],
        }
    }

    fn assert_rejected<T>(result: Result<T>, expected: &str) -> Result<()> {
        let error = result.err().ok_or("Invalid shard inputs were accepted")?;
        assert!(error.contains(expected), "Unexpected error: {error}");
        Ok(())
    }

    #[test]
    fn host_dependency_features_do_not_leak_into_selected_target_roots() -> Result<()> {
        let metadata = gated_package()?;
        let packages = selected(&metadata, &["engine".into()])?;
        let mut graph = unit_graph();
        let mut host = root_unit("engine", "lib", &["default", "cli", "native"]);
        host.platform = None;
        graph.units.push(host);

        let enabled = resolved_features(&packages, &graph, TARGET)?;
        assert!(!enabled["engine"].contains("native"));
        let coverage = partition(&packages, &enabled, 4)?;
        assert_eq!(
            coverage.disabled,
            [(
                "engine".to_owned(),
                "test".to_owned(),
                "device".to_owned(),
                "disabled required features",
            )]
        );
        graph.roots.push(1);
        assert_rejected(
            resolved_features(&packages, &graph, TARGET),
            "target mismatch",
        )
    }

    #[test]
    fn selected_root_features_enable_one_gated_test() -> Result<()> {
        let metadata = gated_package()?;
        let packages = selected(&metadata, &["engine".into()])?;
        let mut graph = unit_graph();
        graph.units[0].features.push("native".into());
        graph
            .units
            .push(root_unit("device", "test", &["default", "cli", "native"]));
        graph.roots.push(1);

        let enabled = resolved_features(&packages, &graph, TARGET)?;
        assert!(enabled["engine"].contains("native"));
        let coverage = partition(&packages, &enabled, 4)?;
        let empty: [(_, _, _, _); 0] = [];
        assert_eq!(coverage.disabled, empty);
        assert_eq!(
            coverage
                .shards
                .iter()
                .flatten()
                .filter(|(package, kind, target)| {
                    package == "engine" && kind == "test" && target == "device"
                })
                .count(),
            1
        );
        Ok(())
    }

    #[test]
    fn invalid_or_missing_test_roots_and_feature_maps_are_rejected() -> Result<()> {
        let metadata = gated_package()?;
        let packages = selected(&metadata, &["engine".into()])?;
        let mut graph = unit_graph();
        graph.units[0].mode = "build".into();
        assert_rejected(resolved_features(&packages, &graph, TARGET), "missing=[")?;

        graph.roots.clear();
        assert_rejected(
            resolved_features(&packages, &graph, TARGET),
            "No resolved Cargo root features for gated package engine",
        )?;
        graph.roots.push(graph.units.len());
        assert_rejected(
            resolved_features(&packages, &graph, TARGET),
            "invalid root index",
        )?;
        assert_rejected(
            partition(&packages, &Features::new(), 4),
            "exactly the selected packages",
        )?;
        assert_rejected(
            partition(&packages, &Features::new(), 0),
            "positive shard count",
        )
    }

    #[test]
    fn doctest_without_a_unit_graph_root_stays_in_its_shard() -> Result<()> {
        let metadata = gated_package()?;
        let packages = selected(&metadata, &["engine".into()])?;
        let enabled = resolved_features(&packages, &unit_graph(), TARGET)?;
        let coverage = partition(&packages, &enabled, 4)?;
        assert_eq!(
            coverage.shards[1],
            [("engine".to_owned(), "doc".to_owned(), "engine".to_owned())]
        );
        assert_eq!(
            commands(&coverage.shards[1], &["engine".into()]),
            [vec!["--package", "engine", "--doc"]]
        );
        Ok(())
    }

    #[test]
    fn selectors_cover_unit_doc_and_same_named_targets() -> Result<()> {
        let meta: Metadata = serde_json::from_str(r#"{
          "version":1,"workspace_root":"/workspace","workspace_members":["a","b"],
          "packages":[
            {"id":"a","name":"a","features":{"default":["cli"],"cli":[],"extra":[]},"targets":[
              {"kind":["lib"],"name":"a","test":true,"doctest":true},
              {"kind":["test"],"name":"protocol","test":true,"doctest":false},
              {"kind":["example"],"name":"optional","test":true,"doctest":false,"required-features":["extra"]}
            ]},
            {"id":"b","name":"b","features":{},"targets":[
              {"kind":["lib"],"name":"b","test":false,"doctest":true},
              {"kind":["test"],"name":"protocol","test":true,"doctest":false}
            ]}
          ]
        }"#).map_err(|error| error.to_string())?;
        let names = vec!["a".into(), "b".into()];
        let packages = selected(&meta, &names)?;
        let enabled = packages
            .iter()
            .map(|(name, package)| (name.clone(), default_features(package)))
            .collect();
        let coverage = partition(&packages, &enabled, 4)?;
        assert_eq!(coverage.disabled.len(), 1);
        assert_eq!(coverage.additional_unit_roots.len(), 1);
        assert_eq!(coverage.shards[0][0].1, "lib");
        assert_eq!(coverage.shards[1].len(), 2);
        assert_eq!(coverage.shards[2].len(), 2);
        assert_eq!(
            commands(&coverage.shards[2], &names)[0],
            ["--package", "a", "--package", "b", "--test", "protocol"]
        );
        Ok(())
    }
}
