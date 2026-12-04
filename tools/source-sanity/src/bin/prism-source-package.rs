//! Verify normalized Cargo archives and run the source-independent hosted consumer.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read as _, Seek as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const TOOLCHAIN: &str = "+nightly-2026-11-09";
const PACKAGES: [&str; 6] = [
    "bonsai-ternary",
    "bonsai-prism",
    "bonsai-native-hash",
    "bonsai-neon-dot",
    "bonsai-gguf",
    "prism-inference",
];
const MAX_TAR_BYTES: u64 = 536_870_912;
const MAX_FILES: usize = 20_000;
const MAX_FILE_BYTES: u64 = 67_108_864;
const MAX_PAYLOAD_BYTES: u64 = 268_435_456;
const CONSUMER: &str = r#"use bonsai_prism_runtime::{
    kernels::{MAX_ROW_WORKERS, RowParallelism},
    sampling::{Greedy, Sampler},
    token_input::read_tokens,
};

fn main() -> bonsai_prism_runtime::Result<()> {
    let mut input = &b"[0, 7, 7, 4294967295]"[..];
    assert_eq!(read_tokens(&mut input, 4)?, [0, 7, 7, u32::MAX]);
    assert!(read_tokens(&mut &b"[1, 2]"[..], 1).is_err());
    assert_eq!(Greedy.sample(&[0.0, 1.0, 1.0])?, 1);
    assert_eq!(RowParallelism::new(1)?.workers(), 1);
    assert!(RowParallelism::new(0).is_err());
    assert!(RowParallelism::new(MAX_ROW_WORKERS + 1).is_err());
    #[cfg(feature = "parallel-rows")]
    assert_eq!(RowParallelism::new(4)?.workers(), 4);
    #[cfg(not(feature = "parallel-rows"))]
    assert!(RowParallelism::new(4).is_err());
    Ok(())
}
"#;

fn cargo(directory: &Path) -> Command {
    let mut command = Command::new("cargo");
    command
        .arg(TOOLCHAIN)
        .current_dir(directory)
        .stdin(Stdio::null());
    command
}

fn workspace_packages(checkout: &Path, root: &Path) -> Result<BTreeMap<String, String>> {
    let output = cargo(checkout)
        .args(["metadata", "--locked", "--no-deps", "--format-version", "1"])
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "Cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let metadata: Value = serde_json::from_slice(&output.stdout)?;
    let workspace = metadata["workspace_root"]
        .as_str()
        .ok_or("Missing Cargo workspace root.")?;
    if Path::new(workspace).canonicalize()? != root {
        return Err("Source packaging must select the exact Cargo workspace.".into());
    }
    let packages = metadata["packages"]
        .as_array()
        .ok_or("Missing Cargo packages.")?;
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or("Missing Cargo workspace members.")?;
    let mut result = BTreeMap::new();
    for package in packages {
        let name = package["name"]
            .as_str()
            .ok_or("Missing Cargo package name.")?;
        if PACKAGES.contains(&name) && members.contains(&package["id"]) {
            let version = package["version"]
                .as_str()
                .ok_or("Missing Cargo package version.")?;
            if version.is_empty()
                || !version
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || byte == b'.')
                || result.insert(name.to_owned(), version.to_owned()).is_some()
            {
                return Err(format!("Invalid source package identity for {name}.").into());
            }
        }
    }
    if result.len() != PACKAGES.len() {
        return Err("The source package inventory is incomplete.".into());
    }
    Ok(result)
}

fn external(path: &Path, root: &Path) -> Result<PathBuf> {
    if !path.is_absolute() || path.components().any(|item| item == Component::ParentDir) {
        return Err("Source-package paths must be expanded absolute paths.".into());
    }
    let parent = path
        .ancestors()
        .find(|parent| parent.exists())
        .ok_or("Missing external storage parent.")?;
    let location = parent.canonicalize()?.join(path.strip_prefix(parent)?);
    if location.starts_with(root) {
        return Err("Source-package builds and consumers must be external.".into());
    }
    Ok(location)
}

struct Work {
    evidence: PathBuf,
    target: PathBuf,
    commands: Vec<Value>,
}

impl Work {
    fn run_cargo(&mut self, directory: &Path, args: &[OsString]) -> Result<()> {
        let identity = [OsStr::new("cargo"), OsStr::new(TOOLCHAIN)]
            .into_iter()
            .chain(args.iter().map(OsString::as_os_str));
        self.commands.push(json!({
            "working_directory": directory.to_string_lossy(),
            "argv": identity.map(OsStr::to_string_lossy).collect::<Vec<_>>(),
        }));
        self.write_report("commands.json", &json!(self.commands))?;
        let status = cargo(directory).args(args).status()?;
        if !status.success() {
            return Err(format!("Cargo {args:?} failed with {status}.").into());
        }
        Ok(())
    }

    fn write_report(&self, name: &str, data: &Value) -> Result<()> {
        let mut file = File::create(self.evidence.join(name))?;
        serde_json::to_writer_pretty(&mut file, data)?;
        file.write_all(b"\n")?;
        Ok(())
    }

    fn package_archives(
        &mut self,
        checkout: &Path,
        versions: &BTreeMap<String, String>,
    ) -> Result<Vec<Value>> {
        let package_args = |command: &[&str]| {
            let mut args: Vec<_> = command.iter().copied().map(OsString::from).collect();
            for name in PACKAGES {
                args.extend([OsString::from("-p"), OsString::from(name)]);
            }
            args
        };
        if env::var("PRISM_PACKAGE_COMPILER_CACHE_EXACT").as_deref() != Ok("true") {
            // Cargo treats the temporary registry's package names and versions
            // as immutable. A prefix-restored cache can contain earlier checkout
            // bytes under the same identity. Keep third-party outputs warm.
            self.run_cargo(
                checkout,
                &package_args(&["clean", "--locked", "--profile", "dev"]),
            )?;
        }
        // Resolve the manifest from the checkout, as the publisher does.
        // Cargo on Windows can drop tracked targets when its manifest argument
        // uses the verbatim path returned by canonicalize().
        self.run_cargo(
            checkout,
            &package_args(&["package", "--registry", "crates-io", "--locked"]),
        )?;
        let extracted = self.evidence.join("archives");
        fs::create_dir(&extracted)?;
        let mut inventory = Vec::new();
        for name in PACKAGES {
            let version = versions
                .get(name)
                .ok_or("Missing source package version.")?;
            let directory = format!("{name}-{version}");
            let archive = self
                .target
                .join("package")
                .join(format!("{directory}.crate"));
            let (length, digest) = extract_archive(&archive, &extracted, &directory)?;
            let manifest = fs::read_to_string(extracted.join(directory).join("Cargo.toml"))?;
            normalized_manifest(&manifest, name, version)?;
            inventory
                .push(json!({"name": name, "version": version, "bytes": length, "sha256": digest}));
        }
        Ok(inventory)
    }

    fn run_consumer(&mut self, versions: &BTreeMap<String, String>) -> Result<()> {
        let consumer = self.evidence.join("consumer");
        fs::create_dir_all(consumer.join("src"))?;
        fs::write(consumer.join("Cargo.toml"), consumer_manifest(versions)?)?;
        fs::write(consumer.join("src/main.rs"), CONSUMER)?;
        self.run_cargo(&consumer, &[OsString::from("generate-lockfile")])?;
        for features in [
            &["--no-default-features"][..],
            &[],
            &["--features", "parallel-rows"],
        ] {
            let mut args = vec![
                OsString::from("run"),
                OsString::from("--locked"),
                OsString::from("--release"),
            ];
            args.extend(features.iter().copied().map(OsString::from));
            self.run_cargo(&consumer, &args)?;
        }
        Ok(())
    }
}

fn archive_member(name: &str, package: &str, directory: bool) -> Result<PathBuf> {
    let name = if directory {
        name.strip_suffix('/').unwrap_or(name)
    } else {
        name
    };
    if name.contains(['\\', ':']) {
        return Err("Invalid path in Cargo source archive.".into());
    }
    let mut parts = name.split('/');
    if parts.next() != Some(package) {
        return Err("Cargo archive member must have the exact package directory prefix.".into());
    }
    for part in parts {
        // Preserve portable spelling across the Windows and Linux consumer lanes.
        if part.is_empty()
            || part == "."
            || part == ".."
            || part.ends_with(['.', ' '])
            || part
                .chars()
                .any(|character| character.is_control() || "<>\"|?*".contains(character))
            || reserved(part)
        {
            return Err("Unsafe path component in Cargo archive.".into());
        }
    }
    if !directory && name == package {
        return Err("Cargo archive package prefix must be a directory.".into());
    }
    Ok(name.into())
}

fn reserved(part: &str) -> bool {
    let upper = part
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end()
        .to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ["COM", "LPT"].into_iter().any(|prefix| {
        upper.strip_prefix(prefix).is_some_and(|suffix| {
            matches!(
                suffix,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    })
}

fn extract_archive(path: &Path, output: &Path, package: &str) -> Result<(u64, String)> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options.share_mode(1).custom_flags(0x0020_0000);
    }
    if !fs::symlink_metadata(path)?.is_file() {
        return Err("Cargo source archive must be a regular file.".into());
    }
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err("Cargo source archive must be a regular file.".into());
    }
    let length = metadata.len();
    let mut buffer = vec![0; 65_536].into_boxed_slice();
    let digest = bonsai_native_hash::hash_reader(&mut file, length, &mut buffer, &mut || Ok(()))?;
    file.rewind()?;
    let gzip = flate2::read::GzDecoder::new(file).take(MAX_TAR_BYTES + 1);
    let mut archive = tar::Archive::new(gzip);
    let mut seen = BTreeSet::new();
    let mut directory_spellings = BTreeMap::new();
    let mut total = 0_u64;
    for (index, entry) in archive.entries()?.enumerate() {
        let mut entry = entry?;
        let kind = entry.header().entry_type();
        if index >= MAX_FILES || !(kind.is_dir() || kind.is_file()) {
            return Err("Cargo archive contains too many members or a nonregular entry.".into());
        }
        let name = entry.path_bytes();
        let name = std::str::from_utf8(&name)?;
        let relative = archive_member(name, package, kind.is_dir())?;
        let name = name.strip_suffix('/').unwrap_or(name);
        let directories = name.match_indices('/').map(|(end, _)| &name[..end]);
        for directory in directories.chain(kind.is_dir().then_some(name)) {
            let spelling = directory_spellings
                .entry(directory.to_lowercase())
                .or_insert_with(|| directory.to_owned());
            if spelling.as_str() != directory {
                return Err("Cargo archive uses conflicting directory spellings.".into());
            }
        }
        let destination = output.join(relative);
        if kind.is_dir() {
            fs::create_dir_all(destination)?;
        } else {
            let size = entry.size();
            total = total
                .checked_add(size)
                .ok_or("Cargo archive payload size overflow.")?;
            if size > MAX_FILE_BYTES
                || total > MAX_PAYLOAD_BYTES
                || !seen.insert(name.to_lowercase())
            {
                return Err("Cargo archive contains an oversized or duplicate file.".into());
            }
            fs::create_dir_all(
                destination
                    .parent()
                    .ok_or("Cargo archive file has no parent.")?,
            )?;
            let mut destination = File::create_new(destination)?;
            if io::copy(&mut entry, &mut destination)? != size {
                return Err("Cargo archive file length differs from its header.".into());
            }
        }
    }
    let mut stream = archive.into_inner();
    // Consume the trailer to check the gzip integrity data and total stream bound.
    io::copy(&mut stream, &mut io::sink())?;
    if stream.limit() == 0 || seen.is_empty() {
        return Err("Cargo source archive is empty or larger than its stream bound.".into());
    }
    Ok((length, const_hex::encode(digest)))
}

fn normalized_manifest(text: &str, name: &str, version: &str) -> Result<()> {
    let manifest: toml::Table = toml::from_str(text)?;
    let package = manifest
        .get("package")
        .and_then(toml::Value::as_table)
        .ok_or("Missing normalized package table.")?;
    if manifest.contains_key("workspace")
        || package.get("name").and_then(toml::Value::as_str) != Some(name)
        || package.get("version").and_then(toml::Value::as_str) != Some(version)
    {
        return Err(format!("Package {name} did not normalize its manifest.").into());
    }
    let targets = manifest
        .get("target")
        .and_then(toml::Value::as_table)
        .into_iter()
        .flat_map(toml::Table::values)
        .filter_map(toml::Value::as_table);
    for table in std::iter::once(&manifest).chain(targets) {
        for section in ["dependencies", "build-dependencies", "dev-dependencies"] {
            if table
                .get(section)
                .and_then(toml::Value::as_table)
                .is_some_and(|dependencies| {
                    dependencies.values().any(|dep| dep.get("path").is_some())
                })
            {
                return Err(format!("Package {name} retained a checkout path.").into());
            }
        }
    }
    Ok(())
}

fn consumer_manifest(versions: &BTreeMap<String, String>) -> Result<String> {
    use std::fmt::Write as _;
    let version = versions
        .get("prism-inference")
        .ok_or("Missing normalized Prism runtime.")?;
    let mut text = format!(
        r#"[package]
name = "prism-package-consumer"
version = "0.0.0"
edition = "2024"
publish = false

[features]
default = ["bonsai-prism-runtime/default"]
parallel-rows = ["bonsai-prism-runtime/parallel-rows"]

[dependencies]
bonsai-prism-runtime = {{ package = "prism-inference", path = "../archives/prism-inference-{version}", default-features = false }}

[patch.crates-io]
"#
    );
    for (name, version) in versions
        .iter()
        .filter(|(name, _)| *name != "prism-inference")
    {
        writeln!(
            text,
            "{name} = {{ path = \"../archives/{name}-{version}\" }}"
        )?;
    }
    Ok(text)
}

fn run() -> Result<()> {
    if env::var("GITHUB_ACTIONS").as_deref() != Ok("true") {
        return Err("Source-package consumers run only in hosted CI.".into());
    }
    let mut arguments = env::args_os().skip(1);
    let checkout = std::path::absolute(
        arguments
            .next()
            .ok_or("Usage: prism-source-package WORKSPACE")?,
    )?;
    if arguments.next().is_some() {
        return Err("Usage: prism-source-package WORKSPACE".into());
    }
    let path = |key| {
        env::var_os(key)
            .map(PathBuf::from)
            .ok_or_else(|| format!("Missing {key}."))
    };
    let root = checkout.canonicalize()?;
    let evidence = external(&path("PRISM_PACKAGE_EVIDENCE")?, &root)?;
    let target = external(&path("CARGO_TARGET_DIR")?, &root)?;
    let versions = workspace_packages(&checkout, &root)?;
    fs::create_dir(&evidence)?;
    let mut work = Work {
        evidence,
        target,
        commands: Vec::new(),
    };
    let inventory = work.package_archives(&checkout, &versions)?;
    work.run_consumer(&versions)?;
    work.write_report(
        "receipt.json",
        &json!({
            "schema_version": 1,
            "source_revision": env::var("GITHUB_SHA")?,
            "run_id": env::var("GITHUB_RUN_ID")?,
            "run_attempt": env::var("GITHUB_RUN_ATTEMPT")?,
            "packages": inventory,
            "consumer_variants": ["scalar", "default", "parallel-rows"],
            "models_loaded": false,
            "registry_publication": false
        }),
    )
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
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn archive_members_cannot_escape_or_use_windows_devices() -> Result<()> {
        let package = "bonsai-prism-0.1.13";
        archive_member(&format!("{package}/src/lib.rs"), package, false)?;
        archive_member(&format!("{package}/"), package, true)?;
        for invalid in [
            "../outside",
            "/root",
            "src//lib.rs",
            "nul.rs",
            "aux/child",
            "src/NUL. ",
            "a:b",
            "a\\b",
        ] {
            assert!(archive_member(&format!("{package}/{invalid}"), package, false).is_err());
        }
        assert!(archive_member("outside/src/lib.rs", package, false).is_err());
        Ok(())
    }

    #[test]
    fn normalized_manifest_rejects_workspaces_and_checkout_paths() -> Result<()> {
        let header = "[package]\nname = 'fixture'\nversion = '0.1.0'\n";
        normalized_manifest(header, "fixture", "0.1.0")?;
        for tail in [
            "[workspace]",
            "[dependencies]\nfoo = {path = '../foo'}",
            "[target.'cfg(windows)'.dev-dependencies]\nfoo = {path = '../foo'}",
        ] {
            assert!(normalized_manifest(&format!("{header}{tail}"), "fixture", "0.1.0").is_err());
        }
        assert!(normalized_manifest(header, "fixture", "0.1.1").is_err());
        Ok(())
    }

    fn write_archive(path: &Path, members: &[(&str, &[u8])]) -> Result<()> {
        let compressed = GzEncoder::new(File::create_new(path)?, Compression::fast());
        let mut archive = tar::Builder::new(compressed);
        for &(name, data) in members {
            let mut header = tar::Header::new_ustar();
            header.set_mode(0o644);
            header.set_size(u64::try_from(data.len())?);
            header.set_entry_type(tar::EntryType::Regular);
            header.set_cksum();
            archive.append_data(&mut header, name, data)?;
        }
        archive.into_inner()?.finish()?;
        Ok(())
    }

    #[test]
    fn compressed_package_binds_archive_bytes_and_rejects_directory_aliases() -> Result<()> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let scratch = env::temp_dir().canonicalize()?.join(format!(
            "prism-source-package-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&scratch)?;
        let package = "fixture-0.1.0";
        let manifest = b"[package]\nname = 'fixture'\nversion = '0.1.0'\n";
        let archive = scratch.join("fixture.crate");
        let output = scratch.join("valid");
        fs::create_dir(&output)?;
        write_archive(&archive, &[("fixture-0.1.0/Cargo.toml", manifest)])?;
        let bytes = fs::read(&archive)?;
        assert_eq!(
            extract_archive(&archive, &output, package)?,
            (
                u64::try_from(bytes.len())?,
                const_hex::encode(bonsai_native_hash::hash_bytes(&bytes)?)
            )
        );
        let extracted = fs::read_to_string(output.join(package).join("Cargo.toml"))?;
        normalized_manifest(&extracted, "fixture", "0.1.0")?;

        let aliases = scratch.join("aliases.crate");
        let output = scratch.join("aliases");
        fs::create_dir(&output)?;
        write_archive(
            &aliases,
            &[
                ("fixture-0.1.0/src/lib.rs", b""),
                ("fixture-0.1.0/SRC/other.rs", b""),
            ],
        )?;
        assert!(
            extract_archive(&aliases, &output, package).is_err_and(|error| error
                .to_string()
                .contains("conflicting directory spellings"))
        );
        fs::remove_dir_all(scratch)?;
        Ok(())
    }
}
