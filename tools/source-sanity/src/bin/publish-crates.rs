//! Publish the registry crates of one exact hosted Prism revision.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::Duration;
use std::{env, fs, io};

use serde_json::Value;

type Result<T> = std::result::Result<T, String>;

const TOKEN: &str = "CARGO_REGISTRY_TOKEN";
const ALTERNATE_TOKEN: &str = "CARGO_REGISTRIES_CRATES_IO_TOKEN";
const READBACK_PARALLELISM: usize = 4;
const VERIFICATION_RECEIPT: &str = "prism-verified.json";

struct Package {
    name: String,
    version: String,
    source_path: String,
}

fn capture_stdout(program: &str, arguments: &[&str], directory: &Path) -> Result<String> {
    let output = capture_command(unauthenticated_command(program, directory).args(arguments))?;
    if output.status.success() {
        return String::from_utf8(output.stdout).map_err(|error| error.to_string());
    }
    Err(format!(
        "{program} {arguments:?} returned {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr).trim_end(),
    ))
}

fn unauthenticated_command(program: &str, directory: &Path) -> Command {
    let mut command = Command::new(program);
    command
        .current_dir(directory)
        .stdin(Stdio::null())
        .env_remove(TOKEN)
        .env_remove(ALTERNATE_TOKEN)
        .env_remove("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
        .env_remove("ACTIONS_ID_TOKEN_REQUEST_URL");
    command
}

fn capture_command(command: &mut Command) -> Result<std::process::Output> {
    command.output().map_err(|error| {
        format!(
            "Could not run {}: {error}",
            command.get_program().to_string_lossy()
        )
    })
}

fn is_stable_version(version: &str) -> bool {
    let fields: Vec<_> = version.split('.').collect();
    fields.len() == 3
        && fields.iter().all(|part| {
            !part.is_empty()
                && (part.len() == 1 || !part.starts_with('0'))
                && part.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn ensure_clean_release_source(root: &Path, revision: &str) -> Result<()> {
    if capture_stdout("git", &["rev-parse", "HEAD"], root)?.trim_end() != revision
        || !capture_stdout(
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

fn require_string<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    value[field]
        .as_str()
        .ok_or_else(|| format!("Missing string field {field} in release metadata."))
}

fn require_array<'a>(value: &'a Value, field: &str) -> Result<&'a [Value]> {
    value[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("Missing array field {field} in Cargo metadata."))
}

fn publishable_packages(root: &Path, version: &str) -> Result<Vec<Package>> {
    let document = capture_stdout(
        "cargo",
        &["metadata", "--locked", "--no-deps", "--format-version", "1"],
        root,
    )?;
    let metadata: Value = serde_json::from_str(&document).map_err(|error| error.to_string())?;
    let workspace = Path::new(require_string(&metadata, "workspace_root")?);
    let members = require_array(&metadata, "workspace_members")?;
    let mut names = BTreeSet::new();
    let mut packages = Vec::new();
    for entry in require_array(&metadata, "packages")? {
        let id = require_string(entry, "id")?;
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
        let name = require_string(entry, "name")?;
        let version = require_string(entry, "version")?;
        if name.is_empty()
            || !name.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
            })
            || !is_stable_version(version)
            || !names.insert(name)
        {
            return Err(format!(
                "Invalid or duplicate workspace crate {name}@{version}."
            ));
        }
        let manifest = Path::new(require_string(entry, "manifest_path")?);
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

fn registry_index_path(name: &str) -> Result<String> {
    match name.len() {
        1 | 2 => Ok(format!("{}/{name}", name.len())),
        3 => Ok(format!("3/{}/{name}", &name[..1])),
        4.. => Ok(format!("{}/{}/{name}", &name[..2], &name[2..4])),
        _ => Err("Empty registry package name.".into()),
    }
}

fn registry_index_has_version(package: &Package, cargo_home: &Path) -> Result<bool> {
    let url = format!(
        "https://index.crates.io/{}",
        registry_index_path(&package.name)?
    );
    let response = capture_stdout(
        "curl",
        &[
            "--disable",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--header",
            "Cache-Control: no-cache",
            "--connect-timeout",
            "10",
            "--max-time",
            "25",
            "--retry",
            "2",
            "--retry-connrefused",
            "--retry-max-time",
            "30",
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
        if require_string(&entry, "name")? != package.name {
            return Err(format!(
                "The crates.io index returned an unexpected package for {url}."
            ));
        }
        if require_string(&entry, "vers")? == package.version {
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

fn verify_registry_source(package: &Package, cargo_home: &Path, revision: &str) -> Result<()> {
    let spec = format!("{}@{}", package.name, package.version);
    let readback = cargo_home.join("prism-readback").join(&package.name);
    fs::create_dir_all(&readback).map_err(|error| format!("{}: {error}", readback.display()))?;
    // Each concurrent Cargo read owns its cache and package-cache lock.
    let output = capture_command(
        unauthenticated_command("cargo", &readback)
            .args(["info", "--registry", "crates-io", &spec])
            .env("CARGO_HOME", &readback),
    )?;
    if !output.status.success() {
        return Err(format!(
            "Cargo registry readback for {spec} returned {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim_end(),
        ));
    }
    let unpacked = format!("{}-{}", package.name, package.version);
    let mut found = false;
    for directory in fs::read_dir(readback.join("registry/src"))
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

fn package_args<'a>(packages: &[&'a Package]) -> Vec<&'a str> {
    let mut args = vec!["--locked", "--registry", "crates-io"];
    for package in packages {
        args.extend(["-p", &package.name]);
    }
    args
}

fn verify_packages(root: &Path, packages: &[&Package]) -> Result<()> {
    if packages.is_empty() {
        return Ok(());
    }
    // This is Cargo's packaged-source build verification, before registry authentication.
    let status = unauthenticated_command("cargo", root)
        .arg("package")
        .args(package_args(packages))
        .status()
        .map_err(|error| format!("Could not start Cargo package verification: {error}"))?;
    if !status.success() {
        return Err(format!("Cargo package verification returned {status}."));
    }
    Ok(())
}

fn publish(root: &Path, packages: &[&Package]) -> Result<()> {
    if packages.is_empty() {
        return Err("There are no verified packages awaiting publication.".into());
    }
    let token = env::var_os(TOKEN)
        .filter(|value| !value.is_empty())
        .ok_or("Missing the crates.io Trusted Publishing access token.")?;
    let status = unauthenticated_command("cargo", root)
        .args(["publish", "--no-verify"])
        .args(package_args(packages))
        .env(TOKEN, token)
        .status()
        .map_err(|error| format!("Could not start Cargo publication: {error}"))?;
    if !status.success() {
        return Err(format!("Cargo publication returned {status}."));
    }
    Ok(())
}

fn verify_registry_and_find_pending<'a>(
    packages: &[&'a Package],
    cargo_home: &Path,
    revision: &str,
    just_published: bool,
) -> Result<Vec<&'a Package>> {
    let mut missing = Vec::new();
    for batch in packages.chunks(READBACK_PARALLELISM) {
        thread::scope(|scope| {
            let work: Vec<_> = batch
                .iter()
                .map(|&package| {
                    scope.spawn(move || {
                        let mut visible = registry_index_has_version(package, cargo_home)?;
                        if just_published {
                            for delay in [2, 4] {
                                if visible {
                                    break;
                                }
                                thread::sleep(Duration::from_secs(delay));
                                visible = registry_index_has_version(package, cargo_home)?;
                            }
                            if !visible {
                                return Err(format!(
                                    "Newly published {}@{} is not visible in the crates.io index.",
                                    package.name, package.version
                                ));
                            }
                        }
                        if visible {
                            verify_registry_source(package, cargo_home, revision)?;
                        }
                        Ok((package, visible))
                    })
                })
                .collect();
            for worker in work {
                let (package, visible) = worker
                    .join()
                    .map_err(|_| "Cargo registry readback worker failed.")??;
                if !visible {
                    missing.push(package);
                }
            }
            Ok::<(), String>(())
        })?;
    }
    Ok(missing)
}

fn verification_receipt(
    revision: &str,
    version: &str,
    packages: &[&Package],
    missing: &[&Package],
) -> Value {
    let pending: BTreeSet<_> = missing
        .iter()
        .map(|package| package.name.as_str())
        .collect();
    let inventory: Vec<_> = packages
        .iter()
        .map(|package| {
            serde_json::json!({
                "name": package.name,
                "version": package.version,
                "pending": pending.contains(package.name.as_str()),
            })
        })
        .collect();
    serde_json::json!({ "revision": revision, "version": version, "packages": inventory })
}

fn read_verified_publish_selection<'a>(
    receipt: &Value,
    revision: &str,
    version: &str,
    packages: &[&'a Package],
) -> Result<Vec<&'a Package>> {
    let pending: BTreeSet<_> = require_array(receipt, "packages")?
        .iter()
        .filter(|entry| entry["pending"] == true)
        .map(|entry| require_string(entry, "name"))
        .collect::<Result<_>>()?;
    let missing: Vec<_> = packages
        .iter()
        .copied()
        .filter(|package| pending.contains(package.name.as_str()))
        .collect();
    if receipt != &verification_receipt(revision, version, packages, &missing) {
        return Err("The verified Cargo package selection differs from the release.".into());
    }
    Ok(missing)
}

fn run() -> Result<()> {
    let mut args = env::args();
    let _ = args.next();
    let (Some(phase), Some(revision), Some(version), None) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        return Err("Usage: publish-crates verify|publish REVISION VERSION".into());
    };
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        || !is_stable_version(&version)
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
    ensure_clean_release_source(&root, &revision)?;
    let packages = publishable_packages(&root, &version)?;
    let packages: Vec<_> = packages.iter().collect();
    let receipt = cargo_home.join(VERIFICATION_RECEIPT);
    match phase.as_str() {
        "verify" => {
            let missing =
                verify_registry_and_find_pending(&packages, &cargo_home, &revision, false)?;
            verify_packages(&root, &missing)?;
            ensure_clean_release_source(&root, &revision)?;
            let bytes = serde_json::to_vec(&verification_receipt(
                &revision, &version, &packages, &missing,
            ))
            .map_err(|error| error.to_string())?;
            fs::write(&receipt, bytes)
                .map_err(|error| format!("{}: {error}", receipt.display()))?;
            writeln!(io::stdout().lock(), "{}", !missing.is_empty())
                .map_err(|error| error.to_string())
        }
        "publish" => {
            let bytes =
                fs::read(&receipt).map_err(|error| format!("{}: {error}", receipt.display()))?;
            let receipt = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
            let missing =
                read_verified_publish_selection(&receipt, &revision, &version, &packages)?;
            let upload = publish(&root, &missing);
            let readback =
                verify_registry_and_find_pending(&packages, &cargo_home, &revision, true);
            match (upload, readback) {
                (Ok(()), Ok(_)) => Ok(()),
                (Err(error), Ok(_)) => writeln!(
                    io::stderr().lock(),
                    "{error} Registry readback verified every release crate."
                )
                .map_err(|error| error.to_string()),
                (Ok(()), Err(error)) => Err(error),
                (Err(upload), Err(readback)) => Err(format!("{upload}\n{readback}")),
            }
        }
        _ => Err("Usage: publish-crates verify|publish REVISION VERSION".into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_selection_requires_verified_source_and_full_inventory() -> Result<()> {
        let root = Package {
            name: "prism-inference".into(),
            version: "0.1.42".into(),
            source_path: String::new(),
        };
        let helper = Package {
            name: "bonsai-ternary".into(),
            version: "0.1.10".into(),
            source_path: "tools/ternary".into(),
        };
        let packages = [&root, &helper];
        let revision = "a".repeat(40);
        let receipt = verification_receipt(&revision, &root.version, &packages, &[&root]);
        let pending =
            read_verified_publish_selection(&receipt, &revision, &root.version, &packages)?;
        assert_eq!(
            package_args(&pending),
            [
                "--locked",
                "--registry",
                "crates-io",
                "-p",
                "prism-inference"
            ]
        );
        assert!(
            read_verified_publish_selection(&receipt, &"b".repeat(40), &root.version, &packages)
                .is_err()
        );
        assert!(
            read_verified_publish_selection(&receipt, &revision, &root.version, &[&root]).is_err()
        );
        let mut tampered = receipt;
        tampered["packages"][1]["version"] = serde_json::json!("0.1.9");
        assert!(
            read_verified_publish_selection(&tampered, &revision, &root.version, &packages)
                .is_err()
        );
        Ok(())
    }
}
