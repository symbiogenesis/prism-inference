#Requires -Version 7.6
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))

function Read-Workflow([string]$Name) {
    return [IO.File]::ReadAllText((Join-Path $root ".github/workflows/$Name.yml")).Replace("`r`n", "`n")
}

function Get-WorkflowJob([string]$Workflow, [string]$Name) {
    $pattern = '(?ms)^  ' + [regex]::Escape($Name) + ':\n(.+?)(?=^  [\w-]+:\n|\z)'
    $match = [regex]::Match($Workflow, $pattern)
    if (-not $match.Success) { throw "Missing workflow job $Name." }
    return $match.Groups[1].Value
}

function Get-WorkflowStep([string]$Job, [string]$Name) {
    $pattern = '(?ms)^      - name: ' + [regex]::Escape($Name) + '\n(.+?)(?=^      - |\z)'
    $match = [regex]::Match($Job, $pattern)
    if (-not $match.Success) { throw "Missing workflow step $Name." }
    return $match.Groups[1].Value
}

function Assert-ContainsText([string]$Text, [string[]]$Expected) {
    foreach ($value in $Expected) {
        if (-not $Text.Contains($value, [StringComparison]::Ordinal)) {
            throw "Expected workflow contract fragment: $value"
        }
    }
}

function Assert-OmitsText([string]$Text, [string[]]$Unexpected) {
    foreach ($value in $Unexpected) {
        if ($Text.Contains($value, [StringComparison]::Ordinal)) {
            throw "Unexpected workflow contract fragment: $value"
        }
    }
}

$foundation = Read-Workflow 'foundation'
$bundle = Read-Workflow 'foundation-bundle'
$windows = Get-WorkflowJob $foundation 'windows'
$aggregate = Get-WorkflowJob $foundation 'foundation'
$cross = Get-WorkflowJob $foundation 'cross-native-arm64'
$package = Get-WorkflowJob $foundation 'source-package'

Assert-ContainsText $foundation @("CARGO_UNSTABLE_CHECKSUM_FRESHNESS: 'true'", 'CARGO_BUILD_FINGERPRINT: content')
Assert-ContainsText $windows @(
    'lane: [correctness-0, correctness-1, correctness-2, correctness-3, checks, variants]',
    'fail-fast: false',
    'target: aarch64-pc-windows-msvc',
    'target: x86_64-pc-windows-msvc',
    '--index $index --count 4',
    "needs.changes.outputs.windows == 'true'",
    'CARGO_BUILD_TARGET: ${{ matrix.target }}',
    'prism-foundation-shards.exe'
)
Assert-ContainsText $aggregate @('needs: [changes, windows, rust-regression, codec-native, source-package, cross-native-arm64]')
foreach ($job in @('windows','rust-regression','codec-native','source-package','cross-native-arm64')) {
    Assert-ContainsText (Get-WorkflowJob $foundation $job) @('CARGO_BUILD_TARGET:')
}

$owner = "if: matrix.lane == 'correctness-2'"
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
Assert-ContainsText (Get-WorkflowStep $windows 'Verify immutable reference fixtures and kill the bounded mutation catalog') @(
    "if: matrix.lane == 'correctness-3' && matrix.target == 'aarch64-pc-windows-msvc' && needs.changes.outputs.mutations == 'true'",
    'provenance.fixtureSha256', 'tests/Test-Mutations.ps1'
)
Assert-ContainsText $bundle @('prism-runtime-v2-aarch64-pc-windows-msvc-correctness-2-', '--expect-rust-test')
Assert-OmitsText $bundle @('prism-runtime-v2-aarch64-pc-windows-msvc-correctness-0-', 'timeout-minutes:')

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
Assert-ContainsText $packageCache @('steps.package-toolchain.outputs.image-identity', 'steps.package-toolchain.outputs.compiler-identity')
$validation = Get-WorkflowStep $package 'Verify normalized packages and an external library consumer'
Assert-ContainsText $validation @('prism-source-package$extension', 'if ($IsWindows)')
Assert-OmitsText $validation @('if:')
Write-Output 'Foundation scheduling and native build contracts passed.'
