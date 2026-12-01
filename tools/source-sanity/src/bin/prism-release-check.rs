//! Check the exact release package version and inspect executable metadata without loading images.
#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Write as _};
use std::path::Path;
use std::process::{Command, ExitCode};

use serde_json::Value;

#[path = "release_check/pe.rs"]
mod pe;

type Result<T> = std::result::Result<T, String>;

fn stable_version(version: &str) -> bool {
    let parts: Vec<_> = version.split('.').collect();
    parts.len() == 3
        && parts.iter().all(|part| {
            !part.is_empty()
                && (part.len() == 1 || !part.starts_with('0'))
                && part.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn release_version<'a>(metadata: &'a Value, root: &Path) -> Result<&'a str> {
    let packages = metadata["packages"]
        .as_array()
        .ok_or("Cargo metadata has no release package inventory.")?;
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or("Cargo metadata has no workspace members.")?;
    let package = |name: &str, manifest: &str| {
        let expected = root.join(manifest);
        packages
            .iter()
            .find(|package| {
                package["name"].as_str() == Some(name)
                    && members.contains(&package["id"])
                    && package["manifest_path"]
                        .as_str()
                        .is_some_and(|path| Path::new(path) == expected)
            })
            .ok_or_else(|| format!("Cargo metadata is missing workspace package {name}."))
    };
    let runtime = package("prism-inference", "Cargo.toml")?;
    let server = package("prism-inference-server", "server/Cargo.toml")?;
    let version = runtime["version"]
        .as_str()
        .filter(|version| stable_version(version) && server["version"].as_str() == Some(version))
        .ok_or("The package version differs between the runtime and server.")?;
    let exact = format!("={version}");
    let dependencies = server["dependencies"]
        .as_array()
        .ok_or("Cargo metadata has no server dependency inventory.")?;
    let Some(dependency) = dependencies.iter().find(|dependency| {
        dependency["rename"].as_str() == Some("bonsai-prism-runtime")
            && dependency["kind"].is_null()
            && dependency["target"].is_null()
    }) else {
        return Err("The server must pin the bundled runtime package version.".into());
    };
    if dependency["name"].as_str() != Some("prism-inference")
        || dependency["req"].as_str() != Some(exact.as_str())
        || dependency["path"]
            .as_str()
            .is_none_or(|path| Path::new(path) != root)
    {
        return Err("The server must pin the bundled runtime package version.".into());
    }
    Ok(version)
}

fn version(path: &Path) -> Result<String> {
    let output = Command::new("cargo")
        .current_dir(path)
        .args([
            "metadata",
            "--no-deps",
            "--offline",
            "--format-version",
            "1",
        ])
        .output()
        .map_err(|error| format!("Could not run Cargo metadata: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "Could not read release Cargo metadata: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let metadata: Value =
        serde_json::from_slice(&output.stdout).map_err(|error| error.to_string())?;
    let root = metadata["workspace_root"]
        .as_str()
        .map(Path::new)
        .ok_or("Cargo metadata has no workspace root.")?;
    let canonical = |directory: &Path| directory.canonicalize().map_err(|error| error.to_string());
    if canonical(root)? != canonical(path)? {
        return Err("The selected release source differs from the Cargo workspace root.".into());
    }
    Ok(release_version(&metadata, root)?.to_owned())
}

fn run(arguments: &[OsString]) -> Result<String> {
    match arguments {
        [action, root] if action == "version" => version(Path::new(root)),
        [action, target, mode, images @ ..] if action == "pe" && !images.is_empty() => {
            let machine = match target.to_str() {
                Some("aarch64-pc-windows-msvc") => 0xaa64,
                Some("x86_64-pc-windows-msvc") => 0x8664,
                _ => return Err("Unsupported Windows release target.".into()),
            };
            let check_imports = match mode.to_str() {
                Some("static-runtime") => true,
                Some("machine") => false,
                _ => return Err("Unsupported PE inspection mode.".into()),
            };
            for image in images {
                let path = Path::new(image);
                File::open(path)
                    .map_err(|error| error.to_string())
                    .and_then(|mut file| pe::verify(&mut file, machine, check_imports))
                    .map_err(|error| format!("{}: {error}", path.display()))?;
            }
            Ok(format!(
                "Release PE checks passed for {} executable(s).",
                images.len()
            ))
        }
        _ => Err(
            "Usage: prism-release-check version ROOT | pe TARGET (machine|static-runtime) IMAGE..."
                .into(),
        ),
    }
}

fn main() -> ExitCode {
    match run(&env::args_os().skip(1).collect::<Vec<_>>()) {
        Ok(response) => writeln!(io::stdout().lock(), "{response}")
            .map_or(ExitCode::FAILURE, |()| ExitCode::SUCCESS),
        Err(error) => {
            let _ = writeln!(io::stderr().lock(), "{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod version_tests {
    use super::*;
    use serde_json::json;

    fn fixture(version: &str) -> Value {
        json!({
            "workspace_members": ["path+file:/prism", "path+file:/prism/server"],
            "packages": [{
                "id": "path+file:/prism", "name": "prism-inference",
                "manifest_path": "source/Cargo.toml", "version": version
            }, {
                "id": "path+file:/prism/server", "name": "prism-inference-server",
                "manifest_path": "source/server/Cargo.toml", "version": version,
                "dependencies": [{
                    "name": "prism-inference", "rename": "bonsai-prism-runtime",
                    "path": "source", "req": format!("={version}")
                }]
            }]
        })
    }

    #[test]
    fn matching_version_tracks_manifests_instead_of_workflow_literal() -> Result<()> {
        for version in ["0.1.23", "0.1.24"] {
            assert_eq!(
                release_version(&fixture(version), Path::new("source"))?,
                version
            );
        }
        Ok(())
    }

    #[test]
    fn server_drift_nonexact_pin_and_invalid_versions_fail() {
        let root = Path::new("source");
        for (key, value) in [
            ("req", "^0.1.23"),
            ("req", "=0.1.22"),
            ("path", "elsewhere"),
        ] {
            let mut input = fixture("0.1.23");
            input["packages"][1]["dependencies"][0][key] = json!(value);
            assert!(release_version(&input, root).is_err());
        }
        let mut input = fixture("0.1.23");
        input["packages"][1]["version"] = json!("0.1.22");
        assert!(release_version(&input, root).is_err());
        assert!(release_version(&fixture("0.1.23-rc.1"), root).is_err());
        for change in [
            ("name", "different-server"),
            ("id", "registry+server"),
            ("manifest_path", "different/server/Cargo.toml"),
        ] {
            let mut input = fixture("0.1.23");
            input["packages"][1][change.0] = json!(change.1);
            assert!(release_version(&input, root).is_err());
        }
    }

    #[test]
    fn hosted_bundle_keeps_exact_source_controls_and_github_job_cap() {
        let workflow = include_str!("../../../../.github/workflows/foundation-bundle.yml")
            .replace("\r\n", "\n");
        for required in [
            "on:\n  workflow_dispatch:",
            "run-name: Foundation bundle / ${{ inputs.operation_id }}",
            "expected_revision:",
            "operation_id:",
            "$env:GITHUB_SHA -cne $env:EXPECTED_REVISION",
            "runs-on: windows-11-arm",
            "CARGO_BUILD_TARGET: aarch64-pc-windows-msvc",
            "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_RUSTFLAGS: '-C target-feature=+crt-static'",
            concat!(
                "bundle-efficiency-receipt-controls --expect-rust-test-count 6 -- ",
                "cargo +nightly-2026-11-09 test --manifest-path $manifest --locked --offline ",
                "-p prism-source-sanity --features inference-efficiency --bin prism-inference-efficiency",
            ),
            concat!(
                "bundle-release-check-controls --expect-rust-test-count 8 -- ",
                "cargo +nightly-2026-11-09 test --manifest-path $manifest --locked --offline ",
                "-p prism-source-sanity --bin prism-release-check",
            ),
            "fmt --manifest-path $manifest --all -- --check",
            "--all-targets --features prism-inference/parallel-rows,prism-inference-server/parallel-rows -- -D warnings",
            "--release -p prism-inference --lib --no-default-features",
            "scripts/New-ReleaseBundle.ps1",
            "-RequireStaticRuntime | ConvertTo-Json",
            "ReceiptControlsPassed = 9",
            "PeImportControlsPassed = 5",
            "StaticRuntimeUnwindControlsPassed = 2",
            "ScopedContextControlsPassed = 6",
            "FinalSourceChecksPassed = $true",
            "ExternalVcRuntimeImportsAbsent = $true",
            "FullFoundationQualified = $false",
            "if: failure() && env.PRISM_CHECK_EVIDENCE != ''",
            "/*.failure.log",
        ] {
            assert!(workflow.contains(required), "Workflow loses {required}.");
        }
        for forbidden in [
            "  push:",
            "timeout-minutes:",
            "timeout_minutes:",
            "BUNDLE_TIMEOUT",
            "matrix:",
            "2>&1 | Out-String",
        ] {
            assert!(
                !workflow.contains(forbidden),
                "Workflow introduces {forbidden}."
            );
        }
        let job_section = workflow.split_once("jobs:\n").map_or("", |(_, jobs)| jobs);
        let jobs = job_section.lines().filter(|line| {
            line.strip_prefix("  ")
                .is_some_and(|job| !job.starts_with(' ') && job.ends_with(':'))
        });
        assert_eq!(jobs.collect::<Vec<_>>(), ["  bundle:"]);
        let controls = [
            (
                "prism-inference",
                "--lib",
                "kernels::parallel_rows::tile::tests::tiled_parallel_rows_worker_panic_cannot_strand_caller",
            ),
            (
                "prism-inference",
                "--test backend",
                "threadpool::failed_worker_group_drains_before_the_plan_is_reused",
            ),
            (
                "prism-inference",
                "--lib",
                "graph::swift_state::tests::full_context_state_scope_is_geometry_derived_and_preserves_generic_cap",
            ),
            (
                "prism-inference",
                "--lib",
                "graph::swift_state::tests::state_scope_rejects_changed_counts_recurrence_and_mtp",
            ),
            (
                "prism-inference",
                "--lib",
                "graph::swift_state::tests::generic_constructors_and_excess_selected_budgets_reject_before_tensor_loading",
            ),
            (
                "prism-inference",
                "--lib",
                "swift_session::tests::selected_cache_capacity_covers_packed_geometry_and_staged_windows",
            ),
            (
                "prism-inference",
                "--lib",
                "swift_session::tests::selected_cache_speculation_reserves_full_scaled_checkpoint",
            ),
            (
                "prism-inference-server",
                "--lib",
                "native_child::tests::native_child_capacity_uses_final_cache_selection_in_either_argument_order",
            ),
        ];
        let actual: Vec<_> = workflow
            .lines()
            .filter_map(|line| line.split_once("--expect-rust-test ").map(|(_, test)| test))
            .collect();
        let expected = controls.map(|(package, target, test)| format!(
            "{test} -- cargo +nightly-2026-11-09 test --manifest-path $manifest --locked --offline --release -p {package} --features parallel-rows {target} {test} -- --exact"
        ));
        assert_eq!(actual, expected);
        let manifest = include_str!("../../../../Cargo.toml");
        assert!(!manifest.lines().any(|line| {
            line.split_once('=')
                .is_some_and(|(key, value)| key.trim() == "panic" && value.trim() == "\"abort\"")
        }));
    }
}
