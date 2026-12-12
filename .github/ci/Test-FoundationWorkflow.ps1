#Requires -Version 7.6
[CmdletBinding()]
[OutputType([string])]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))

function Read-Workflow {
    [CmdletBinding()]
    [OutputType([string])]
    param([string]$Name)
    return [IO.File]::ReadAllText((Join-Path $root ".github/workflows/$Name.yml")).Replace("`r`n", "`n")
}

function Get-WorkflowJob {
    [CmdletBinding()]
    [OutputType([string])]
    param([string]$Workflow, [string]$Name)
    $pattern = '(?ms)^  ' + [regex]::Escape($Name) + ':\n(.+?)(?=^  [\w-]+:\n|\z)'
    $match = [regex]::Match($Workflow, $pattern)
    if (-not $match.Success) { throw "Missing workflow job $Name." }
    return $match.Groups[1].Value
}

function Get-WorkflowStep {
    [CmdletBinding()]
    [OutputType([string])]
    param([string]$Job, [string]$Name)
    $pattern = '(?ms)^      - name: ' + [regex]::Escape($Name) + '\n(.+?)(?=^      - |\z)'
    $match = [regex]::Match($Job, $pattern)
    if (-not $match.Success) { throw "Missing workflow step $Name." }
    return $match.Groups[1].Value
}

function Assert-ContainsText {
    [CmdletBinding()]
    [OutputType([void])]
    param([string]$Text, [string[]]$Expected)
    foreach ($value in $Expected) {
        if (-not $Text.Contains($value, [StringComparison]::Ordinal)) {
            throw "Expected workflow contract fragment: $value"
        }
    }
}

function Assert-OmitsText {
    [CmdletBinding()]
    [OutputType([void])]
    param([string]$Text, [string[]]$Unexpected)
    foreach ($value in $Unexpected) {
        if ($Text.Contains($value, [StringComparison]::Ordinal)) {
            throw "Unexpected workflow contract fragment: $value"
        }
    }
}

$foundation = Read-Workflow 'foundation'
$bundle = Read-Workflow 'foundation-bundle'
$changes = Get-WorkflowJob $foundation 'changes'
Assert-ContainsText $changes @("if: github.ref == 'refs/heads/main' || (github.event_name == 'workflow_dispatch' && github.ref_type == 'branch')")
$windows = Get-WorkflowJob $foundation 'windows'
$mutations = Get-WorkflowJob $foundation 'mutations'
$aggregate = Get-WorkflowJob $foundation 'foundation'
$cross = Get-WorkflowJob $foundation 'cross-native-arm64'
$package = Get-WorkflowJob $foundation 'source-package'

Assert-ContainsText $foundation @("CARGO_UNSTABLE_CHECKSUM_FRESHNESS: 'true'", 'CARGO_BUILD_FINGERPRINT: content')
Assert-ContainsText $windows @(
    'lane: [correctness-0, correctness-1, correctness-2, correctness-3, checks, scalar, parallel-rows, build]',
    'fail-fast: false',
    'target: aarch64-pc-windows-msvc',
    'target: x86_64-pc-windows-msvc',
    '--index $index --count 4',
    "needs.changes.outputs.windows == 'true'",
    'CARGO_BUILD_TARGET: ${{ matrix.target }}',
    'prism-foundation-shards.exe'
)
Assert-ContainsText $aggregate @('needs: [changes, windows, mutations, rust-regression, codec-native, source-package, cross-native-arm64]')
foreach ($job in @('windows','mutations','rust-regression','codec-native','source-package','cross-native-arm64')) {
    Assert-ContainsText (Get-WorkflowJob $foundation $job) @('CARGO_BUILD_TARGET:')
}

$owner = "if: matrix.lane == 'build'"
foreach ($step in @('Read the exact bundled package version', 'Package the five checked Windows executables', 'Retain the checked release bundle and source receipt')) {
    Assert-ContainsText (Get-WorkflowStep $windows $step) @("$owner && needs.changes.outputs.release == 'true'")
}
Assert-ContainsText (Get-WorkflowStep $windows 'Build selected default-feature executables') @(
    "$owner`n", 'tests/Test-ReleaseBundle.ps1', '--bins --locked --offline --release'
)
Assert-ContainsText (Get-WorkflowStep $windows 'Package the five checked Windows executables') @(
    'scripts/New-ReleaseBundle.ps1', '-SourceRevision $env:GITHUB_SHA', '-ReleaseCheckPath $env:PRISM_RELEASE_CHECK'
)
Assert-ContainsText (Get-WorkflowStep $windows 'Retain the checked release bundle and source receipt') @('if-no-files-found: error')
Assert-ContainsText (Get-WorkflowStep $windows 'Save locked downloads once per architecture') @(
    "if: matrix.lane == 'correctness-0' && steps.downloads.outputs.cache-hit != 'true'"
)
Assert-ContainsText (Get-WorkflowStep $windows 'Check feature variants and scalar fallback') @(
    "if: matrix.lane == 'scalar'", '-p bonsai-hexagon-runtime --locked --offline --release --all-targets',
    '-p prism-inference --locked --offline --release --no-default-features --features experimental-neon --lib',
    '--no-default-features --test backend simd::simd_', '-p bonsai-gguf --locked --offline --release --no-default-features --lib'
)
Assert-ContainsText (Get-WorkflowStep $windows 'Check the row-parallel feature and native kernels') @(
    "if: matrix.lane == 'parallel-rows'", 'prism-inference/parallel-rows', 'prism-inference-server/parallel-rows',
    "'kernels::packed_pq2::'", "'kernels::neon::tests::simd_neon_packed_consumption_'", "'kernels::parallel_rows::tests::'",
    "'native_child::tests::'", '--lib --no-fail-fast -- @libraryFilters',
    '--example swift_model_check tests::row_worker_prefix_is_bounded_and_composes_with_exact_profile_selection -- --exact',
    '--test backend parallel_rows::', '--test graph graph_parallel_rows_preserve_logits_checkpoints_and_recovery -- --exact',
    '-p prism-inference --locked --offline --release --features parallel-rows --test bundle_controls tiled_parallel_rows_worker_panic_cannot_strand_caller -- --exact',
    '--lib native_backend::tests::private_readiness_reports_engine_worker_budget_and_rejects_invalid_counts -- --exact'
)
Assert-ContainsText $mutations @(
    "if: needs.changes.outputs.mutations == 'true'", 'needs: changes',
    'runs-on: windows-11-arm', 'CARGO_BUILD_TARGET: aarch64-pc-windows-msvc', 'nightly-2026-11-09-aarch64-pc-windows-msvc'
)
Assert-ContainsText (Get-WorkflowStep $mutations 'Verify immutable reference fixtures and kill the bounded mutation catalog') @(
    'provenance.fixtureSha256', 'tests/Test-Mutations.ps1', '-EvidenceDirectory $evidence'
)
Assert-ContainsText (Get-WorkflowStep $mutations 'Retain the mutation verdicts and diagnostics') @(
    'if: always()', 'path: ${{ env.PRISM_MUTATION_EVIDENCE }}', 'if-no-files-found: error'
)
Assert-OmitsText $windows @('tests/Test-Mutations.ps1')
& (Join-Path $root 'tests/Test-Mutations.ps1') -CheckCatalog
$impact = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'impact.json') -Raw | ConvertFrom-Json -AsHashtable
if ($impact.workflows.foundation.mutations -cne 'mutations') {
    throw 'Foundation must require the independent mutation lane when mutation coverage is selected.'
}
# Version bumps change Cargo.lock on every release. Warm download caches remain
# scoped to the same platform. The primary save key still binds the current lock.
foreach ($job in @($windows, $package, $cross, (Get-WorkflowJob $bundle 'checks'), (Get-WorkflowJob $bundle 'bundle'),
        (Get-WorkflowJob (Read-Workflow 'source-checks') 'model-free'), (Get-WorkflowJob (Read-Workflow 'source-checks') 'cross-check'))) {
    $download = Get-WorkflowStep $job 'Reuse locked Cargo downloads'
    Assert-ContainsText $download @(
        'key: prism-downloads-v1-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles(''Cargo.lock'') }}',
        'restore-keys: prism-downloads-v1-${{ runner.os }}-${{ runner.arch }}-',
        '~/.cargo/registry/index', '~/.cargo/registry/cache', '~/.cargo/git/db'
    )
    Assert-OmitsText $download @('CARGO_TARGET_DIR', 'credentials', 'registry/src')
}
Assert-ContainsText $bundle @('prism-runtime-v2-aarch64-pc-windows-msvc-build-', '--expect-rust-test')
Assert-OmitsText $bundle @('prism-runtime-v2-aarch64-pc-windows-msvc-correctness-', 'timeout-minutes:')

$producer = Get-WorkflowJob $bundle 'bundle'
$publisher = Get-WorkflowJob $bundle 'publish'
Assert-ContainsText $producer @(
    'artifact_id: ${{ steps.archive.outputs.artifact-id }}', 'attempt: ${{ steps.tools.outputs.attempt }}',
    '"attempt=$env:GITHUB_RUN_ATTEMPT" >> $env:GITHUB_OUTPUT', '-attempt-${{ github.run_attempt }}'
)
Assert-ContainsText $publisher @(
    'needs: [checks, bundle]', 'actions: read', 'BUNDLE_ATTEMPT: ${{ needs.bundle.outputs.attempt }}',
    '$env:BUNDLE_ARTIFACT_ID -cnotmatch', '$receipt.RunAttempt -cne $env:BUNDLE_ATTEMPT',
    '$scope.RunAttempt -cne $env:BUNDLE_ATTEMPT', '$scope.OperationId -cne $env:OPERATION_ID'
)
$download = Get-WorkflowStep $publisher 'Download the verified foundation bundle artifact'
Assert-ContainsText $download @(
    'artifact-ids: ${{ needs.bundle.outputs.artifact_id }}', 'run-id: ${{ github.run_id }}',
    'github-token: ${{ github.token }}', 'merge-multiple: true'
)
Assert-OmitsText $download @('pattern:', 'name:')

Assert-ContainsText $publisher @(
    'group: prism-publication-${{ needs.bundle.outputs.version }}',
    '$PSNativeCommandUseErrorActionPreference = $true', 'gh api --paginate --slurp',
    'Get-PrismCollection "git/matching-refs/tags/$tag"', 'Get-PrismCollection ''releases?per_page=100''',
    '$release.target_commitish -cne $env:EXPECTED_REVISION', '$asset.digest -cne "sha256:$digest"',
    '$asset.size -ne $file.Length', 'gh release upload $tag @missing', '$state.Id -ne $releaseId'
)
Assert-OmitsText $publisher @('--clobber', 'gh release delete', '2>$null')

Assert-ContainsText $cross @(
    'runs-on: ubuntu-24.04', 'CARGO_BUILD_TARGET: aarch64-pc-windows-msvc', 'id: rust',
    'rustup target add --toolchain $toolchain aarch64-pc-windows-msvc',
    'check --manifest-path $manifest --target-dir $target --locked --release -p bonsai-hexagon-native --all-targets',
    'clippy --manifest-path $manifest --target-dir $target --locked --release -p bonsai-hexagon-native --all-targets -- -D warnings',
    'prism-hexagon-v1-cross-${{ runner.os }}-${{ runner.arch }}-aarch64-pc-windows-msvc-${{ steps.rust.outputs.image-identity }}-${{ steps.rust.outputs.compiler-identity }}-',
    "needs.changes.outputs.hexagon == 'true'"
)
Assert-OmitsText $cross @('cache-hit')
Assert-ContainsText $windows @(
    'clippy --manifest-path $manifest @selection --all-targets --locked --offline --release -- -D warnings',
    'doc --manifest-path $manifest @selection --no-deps --locked --offline --release'
)
if ([IO.File]::Exists((Join-Path $root '.github/workflows/hexagon-native.yml'))) {
    throw 'Foundation already owns native Hexagon validation.'
}

$packageCache = Get-WorkflowStep $package 'Reuse only source-package compiler outputs'
$cachePaths = [regex]::Match($packageCache, '(?m)^          path: \|\n((?:            .*\n)+)').Groups[1].Value
$expectedPaths = @(
    '${{ env.CARGO_TARGET_DIR }}/debug',
    '${{ env.CARGO_TARGET_DIR }}/release',
    '${{ env.CARGO_TARGET_DIR }}/${{ matrix.target }}/debug',
    '${{ env.CARGO_TARGET_DIR }}/${{ matrix.target }}/release'
)
$actualPaths = @($cachePaths.Trim() -split '\n' | ForEach-Object { $_.Trim() })
if (($actualPaths -join "`n") -cne ($expectedPaths -join "`n")) {
    throw 'Source-package cache must retain only compiler outputs.'
}
Assert-ContainsText $packageCache @(
    'id: package-compiler', 'steps.package-toolchain.outputs.image-identity',
    'steps.package-toolchain.outputs.compiler-identity', '-${{ github.sha }}-content-v1'
)
$validation = Get-WorkflowStep $package 'Verify normalized packages and an external library consumer'
Assert-ContainsText $validation @(
    'prism-source-package$extension', 'if ($IsWindows)',
    'PRISM_PACKAGE_COMPILER_CACHE_EXACT: ${{ steps.package-compiler.outputs.cache-hit }}'
)
Assert-OmitsText $validation @('if:')
Write-Output 'Foundation scheduling and native build contracts passed.'
