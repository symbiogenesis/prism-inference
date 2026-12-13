//! Static contract for the hosted Windows ARM64 release-bundle lane.

const REQUIRED_WORKFLOW: &[&str] = &[
    "on:\n  workflow_dispatch:",
    "run-name: Foundation bundle / ${{ inputs.operation_id }}",
    "expected_revision:",
    "operation_id:",
    "$env:GITHUB_SHA -cne $env:EXPECTED_REVISION",
    "runs-on: windows-11-arm",
    "CARGO_BUILD_TARGET: aarch64-pc-windows-msvc",
    "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_RUSTFLAGS: '-C target-feature=+crt-static'",
    "fmt --manifest-path $manifest --all -- --check",
    "--all-targets --features prism-inference/parallel-rows,prism-inference-server/parallel-rows -- -D warnings",
    "--release -p prism-inference --lib --no-default-features",
    "scripts/New-ReleaseBundle.ps1",
    "-RequireStaticRuntime | ConvertTo-Json",
    "RequiredChecks = [ordered]@{",
    "EfficiencyReceiptControls = 6",
    "ReleaseCheckControls = 8",
    "StaticRuntimeUnwindControls = 2",
    "ScopedContextControls = 5",
    "FinalSourceChecks = $true",
    "ServerOrderingControlPassed = $true",
    "ExternalVcRuntimeImportsAbsent = $true",
    "FullFoundationQualified = $false",
    "if: failure() && env.PRISM_CHECK_EVIDENCE != ''",
    "/*.failure.log",
];

const COUNTED_CONTROLS: &[&str] = &[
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
];

const FORBIDDEN_WORKFLOW: &[&str] = &[
    "  push:",
    "timeout-minutes:",
    "timeout_minutes:",
    "BUNDLE_TIMEOUT",
    "matrix:",
    "2>&1 | Out-String",
];

const NAMED_CONTROLS: [(&str, &str, &str); 8] = [
    (
        "prism-inference",
        "--test bundle_controls",
        "tiled_parallel_rows_worker_panic_cannot_strand_caller",
    ),
    (
        "prism-inference",
        "--test bundle_controls",
        "failed_worker_group_drains_before_the_plan_is_reused",
    ),
    (
        "prism-inference",
        "--test bundle_controls",
        "full_context_state_scope_is_geometry_derived_and_preserves_generic_cap",
    ),
    (
        "prism-inference",
        "--test bundle_controls",
        "state_scope_rejects_changed_counts_recurrence_and_mtp",
    ),
    (
        "prism-inference",
        "--test bundle_controls",
        "generic_constructors_and_excess_selected_budgets_reject_before_tensor_loading",
    ),
    (
        "prism-inference",
        "--test bundle_controls",
        "selected_cache_capacity_covers_packed_geometry_and_staged_windows",
    ),
    (
        "prism-inference",
        "--test bundle_controls",
        "selected_cache_speculation_reserves_full_scaled_checkpoint",
    ),
    (
        "prism-inference-server",
        "--test bundle_controls",
        "native_child_capacity_uses_final_cache_selection_in_either_argument_order",
    ),
];

#[expect(
    clippy::redundant_pub_crate,
    reason = "The shared binary module exposes its verifier only to its parent."
)]
pub(super) fn verify(workflow: &str, manifest: &str) -> Result<(), String> {
    let workflow = workflow.replace("\r\n", "\n");
    for required in REQUIRED_WORKFLOW {
        if !workflow.contains(required) {
            return Err(format!("Workflow loses {required}."));
        }
    }
    let commands = || {
        workflow
            .lines()
            .filter_map(|line| line.trim().strip_prefix("& $command --label "))
    };
    for &required in COUNTED_CONTROLS {
        if !commands().any(|command| command == required) {
            return Err(format!("Workflow loses the exact {required} command."));
        }
    }
    for forbidden in FORBIDDEN_WORKFLOW {
        if workflow.contains(forbidden) {
            return Err(format!("Workflow introduces {forbidden}."));
        }
    }
    let job_section = workflow.split_once("jobs:\n").map_or("", |(_, jobs)| jobs);
    let jobs: Vec<_> = job_section
        .lines()
        .filter(|line| {
            line.strip_prefix("  ")
                .is_some_and(|job| !job.starts_with(' ') && job.ends_with(':'))
        })
        .collect();
    if jobs != ["  checks:", "  bundle:", "  publish:"] {
        return Err("Workflow must define only the checks, bundle, and publish jobs.".into());
    }
    if !workflow.contains("permissions:\n  contents: read\n") {
        return Err("Workflow top-level permissions must restrict contents to read.".into());
    }
    let write_count = workflow.matches("contents: write").count();
    let publish_section = job_section
        .split_once("\n  publish:\n")
        .map_or("", |(_, tail)| tail);
    if write_count != 1
        || !publish_section.contains("needs: [checks, bundle]")
        || !publish_section.contains("contents: write")
    {
        return Err(
            "Workflow publish job must require checks and bundle and uniquely own contents: write."
                .into(),
        );
    }
    let (checks, remainder) = job_section
        .split_once("\n  bundle:\n")
        .ok_or("Missing bundle job.")?;
    let (bundle, _) = remainder
        .split_once("\n  publish:\n")
        .ok_or("Missing publish job.")?;
    let waits_on_job = |section: &str| section.lines().any(|line| line.starts_with("    needs:"));
    if waits_on_job(checks)
        || waits_on_job(bundle)
        || checks.matches(" --expect-rust-test ").count() != 7
        || bundle.matches(" --expect-rust-test ").count() != 1
        || !bundle.contains(" --label bundle-ordering-control ")
    {
        return Err(
            "Run seven runtime controls in parallel with the server and bundle build.".into(),
        );
    }
    let actual: Vec<_> = commands()
        .filter_map(|command| {
            command
                .split_once(" --expect-rust-test ")
                .map(|(_, test)| test)
        })
        .collect();
    let expected = NAMED_CONTROLS.map(|(package, target, test)| format!(
        "{test} -- cargo +nightly-2026-11-09 test --manifest-path $manifest --locked --offline --release -p {package} --features parallel-rows {target} {test} -- --exact"
    ));
    if actual != expected {
        return Err("Workflow must retain the exact named runtime controls.".into());
    }
    if manifest.lines().any(|line| {
        line.split_once('=')
            .is_some_and(|(key, value)| key.trim() == "panic" && value.trim() == "\"abort\"")
    }) {
        return Err(
            "Cargo.toml introduces panic abort, which invalidates the unwind controls.".into(),
        );
    }
    Ok(())
}
