//! Publish the registry crates of one exact hosted Prism revision.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs, io};

use serde_json::Value;

type Result<T> = std::result::Result<T, String>;

struct Package {
    name: String,
    version: String,
    source_path: String,
}

fn capture(program: &str, arguments: &[&str], directory: &Path) -> Result<String> {
    let output = Command::new(program)
        .args(arguments)
        .current_dir(directory)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("Could not run {program} {arguments:?}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} {arguments:?} returned {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim_end(),
        ));
    }
    String::from_utf8(output.stdout).map_err(|error| error.to_string())
}

fn stable_version(version: &str) -> bool {
    let fields: Vec<_> = version.split('.').collect();
    fields.len() == 3
        && fields.iter().all(|part| {
            !part.is_empty()
                && (part.len() == 1 || !part.starts_with('0'))
                && part.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn source_is_clean(root: &Path, revision: &str) -> Result<()> {
    if capture("git", &["rev-parse", "HEAD"], root)?.trim_end() != revision
        || !capture(
            "git",
            &["status", "--porcelain=v1", "--untracked-files=all"],
            root,
        )?
        .is_empty()
    {
        return Err("Prism publication requires a clean checkout at the selected revision.".into());
    }
    Ok(())
}

fn string<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    value[field]
        .as_str()
        .ok_or_else(|| format!("Missing string field {field} in release metadata."))
}

fn array<'a>(value: &'a Value, field: &str) -> Result<&'a [Value]> {
    value[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("Missing array field {field} in Cargo metadata."))
}

fn publishable_packages(root: &Path, version: &str) -> Result<Vec<Package>> {
    let document = capture(
        "cargo",
        &["metadata", "--locked", "--no-deps", "--format-version", "1"],
        root,
    )?;
    let metadata: Value = serde_json::from_str(&document).map_err(|error| error.to_string())?;
    let workspace = Path::new(string(&metadata, "workspace_root")?);
    let members = array(&metadata, "workspace_members")?;
    let mut names = BTreeSet::new();
    let mut packages = Vec::new();
    for entry in array(&metadata, "packages")? {
        let id = string(entry, "id")?;
        if !members.iter().any(|member| member.as_str() == Some(id)) {
            continue;
        }
        match entry.get("publish") {
            Some(Value::Null) => (),
            Some(Value::Array(registries)) => {
                if !registries.iter().any(|registry| registry == "crates-io") {
                    continue;
                }
            }
            _ => return Err("Cargo metadata has no publication policy for a member.".into()),
        }
        let name = string(entry, "name")?;
        let version = string(entry, "version")?;
        if name.is_empty()
            || !name.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
            })
            || !stable_version(version)
            || !names.insert(name)
        {
            return Err(format!(
                "Invalid or duplicate workspace crate {name}@{version}."
            ));
        }
        let manifest = Path::new(string(entry, "manifest_path")?);
        let source_path = manifest
            .parent()
            .and_then(|parent| parent.strip_prefix(workspace).ok())
            .and_then(Path::to_str)
            .ok_or_else(|| format!("Cargo package {name} is outside the workspace."))?
            .replace('\\', "/");
        packages.push(Package {
            name: name.to_owned(),
            version: version.to_owned(),
            source_path,
        });
    }
    if !packages.iter().any(|package| {
        package.name == "prism-inference"
            && package.version == version
            && package.source_path.is_empty()
    }) {
        return Err("The root prism-inference crate differs from the release version.".into());
    }
    Ok(packages)
}

fn index_path(name: &str) -> Result<String> {
    match name.len() {
        1 | 2 => Ok(format!("{}/{name}", name.len())),
        3 => Ok(format!("3/{}/{name}", &name[..1])),
        4.. => Ok(format!("{}/{}/{name}", &name[..2], &name[2..4])),
        _ => Err("Empty registry package name.".into()),
    }
}

fn index_contains(package: &Package, cargo_home: &Path) -> Result<bool> {
    let url = format!("https://index.crates.io/{}", index_path(&package.name)?);
    let response = capture(
        "curl",
        &[
            "--disable",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--header",
            "Cache-Control: no-cache",
            "--max-filesize",
            "16777216",
            "--write-out",
            "\n%{http_code}",
            &url,
        ],
        cargo_home,
    )?;
    let (body, status) = response
        .rsplit_once('\n')
        .ok_or("The crates.io index did not return an HTTP status.")?;
    match status {
        "404" => return Ok(false),
        "200" if !body.trim().is_empty() => (),
        _ => {
            return Err(format!(
                "The crates.io index returned HTTP {status} for {url}."
            ));
        }
    }
    let mut existing = false;
    for line in body.lines() {
        let entry: Value = serde_json::from_str(line).map_err(|error| error.to_string())?;
        if string(&entry, "name")? != package.name {
            return Err(format!(
                "The crates.io index returned an unexpected package for {url}."
            ));
        }
        if string(&entry, "vers")? == package.version {
            if existing || entry["yanked"].as_bool() != Some(false) {
                return Err(format!(
                    "{}@{} is yanked or ambiguous.",
                    package.name, package.version
                ));
            }
            existing = true;
        }
    }
    Ok(existing)
}

fn registry_matches(package: &Package, cargo_home: &Path, revision: &str) -> Result<()> {
    let spec = format!("{}@{}", package.name, package.version);
    capture(
        "cargo",
        &["info", "--registry", "crates-io", &spec],
        cargo_home,
    )?;
    let unpacked = format!("{}-{}", package.name, package.version);
    let mut found = false;
    for directory in fs::read_dir(cargo_home.join("registry/src"))
        .map_err(|error| format!("Could not read Cargo's registry sources for {spec}: {error}"))?
    {
        let directory = directory.map_err(|error| error.to_string())?;
        if !directory
            .file_name()
            .to_string_lossy()
            .starts_with("index.crates.io-")
        {
            continue;
        }
        let path = directory
            .path()
            .join(&unpacked)
            .join(".cargo_vcs_info.json");
        let provenance = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("Could not read {}: {error}", path.display())),
        };
        let metadata: Value =
            serde_json::from_slice(&provenance).map_err(|error| error.to_string())?;
        let git = &metadata["git"];
        if found
            || git["sha1"].as_str() != Some(revision)
            || git
                .get("dirty")
                .is_some_and(|dirty| dirty.as_bool() != Some(false))
            || metadata["path_in_vcs"].as_str() != Some(&package.source_path)
        {
            return Err(format!(
                "Registry source for {spec} does not uniquely match clean Prism {revision}."
            ));
        }
        found = true;
    }
    if !found {
        return Err(format!(
            "Cargo did not unpack a crates.io source receipt for {spec}."
        ));
    }
    Ok(())
}

fn publish(root: &Path, packages: &[&Package], revision: &str) -> Result<()> {
    if packages.is_empty() {
        return Ok(());
    }
    source_is_clean(root, revision)?;
    let mut args = vec!["publish", "--locked", "--registry", "crates-io"];
    for package in packages {
        args.extend(["-p", &package.name]);
    }
    let status = Command::new("cargo")
        .args(args)
        .current_dir(root)
        .stdin(Stdio::null())
        .status()
        .map_err(|error| format!("Could not start Cargo publication: {error}"))?;
    if !status.success() {
        return Err(format!("Cargo publication returned {status}."));
    }
    Ok(())
}

fn run() -> Result<()> {
    let mut args = env::args();
    let _ = args.next();
    let (Some(revision), Some(version), None) = (args.next(), args.next(), args.next()) else {
        return Err("Usage: publish-crates REVISION VERSION".into());
    };
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        || !stable_version(&version)
        || env::var("GITHUB_SHA").as_deref() != Ok(revision.as_str())
    {
        return Err(
            "Prism publication requires a release version and the exact GitHub source SHA.".into(),
        );
    }
    let root = env::current_dir().map_err(|error| error.to_string())?;
    let cargo_home = PathBuf::from(
        env::var_os("CARGO_HOME").ok_or("Set the hosted job's external CARGO_HOME.")?,
    );
    if !root.join("Cargo.toml").is_file()
        || !cargo_home.is_absolute()
        || cargo_home.starts_with(&root)
        || !cargo_home.is_dir()
    {
        return Err("Run from the Prism root with an existing external CARGO_HOME.".into());
    }
    source_is_clean(&root, &revision)?;
    let packages = publishable_packages(&root, &version)?;
    let mut missing = Vec::new();
    for package in &packages {
        if index_contains(package, &cargo_home)? {
            registry_matches(package, &cargo_home, &revision)?;
        } else {
            missing.push(package);
        }
    }
    publish(&root, &missing, &revision)?;
    for package in missing {
        if !index_contains(package, &cargo_home)? {
            return Err(format!(
                "Newly published {}@{} is not visible in the crates.io index.",
                package.name, package.version
            ));
        }
        registry_matches(package, &cargo_home, &revision)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            use io::Write as _;
            let _ = writeln!(io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}
