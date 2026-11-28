#requires -Version 7.6
<# .SYNOPSIS
Checks same-revision compiled tool handoff, rebasing and fail-closed provenance.
#>
[CmdletBinding()]
[OutputType([string])]
param([Parameter(Mandatory)][string]$SourceArchive)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = Split-Path $PSScriptRoot -Parent
Import-Module (Join-Path $PSScriptRoot 'Bonsai.TestSupport.psm1')
Import-Module (Join-Path $repo 'scripts/Bonsai.Common.psm1')
Import-Module (Join-Path $repo 'scripts/Bonsai.PrismBackendBundle.psm1')
Import-Module (Join-Path $repo 'scripts/Bonsai.PrismSource.psm1')
$runtimeSource = Resolve-PrismSource
$lock = Get-Content -LiteralPath (Join-Path $runtimeSource 'tools/prism/source.lock.json') -Raw | ConvertFrom-Json -AsHashtable
$archive = Resolve-ExternalPath $SourceArchive
Test-LockedArtifact -Path $archive -Bytes $lock.ArchiveBytes -Sha256 $lock.ArchiveSha256
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('SwiftBonsai-PrismBundleTest-' + [guid]::NewGuid().ToString('N'))
$source = Join-Path $scratch 'verified-source'
[void][IO.Directory]::CreateDirectory((Join-Path $source 'tests'))
$zip = [IO.Compression.ZipFile]::OpenRead($archive)
try {
    $entry = $zip.GetEntry($lock.ArchiveRoot + '/tests/test-backend-ops.cpp')
    if ($null -eq $entry) { throw 'The pinned archive has no backend source.' }
    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $source 'tests/test-backend-ops.cpp'))
} finally { $zip.Dispose() }
# These headers exercise the architecture verifier without executing any image.
$image = [byte[]]::new(128)
$image[0] = 0x4D; $image[1] = 0x5A; $image[60] = 64
$image[64] = 0x50; $image[65] = 0x45; $image[68] = 0x64; $image[69] = 0xAA
$harnessPath = Join-Path $scratch 'harness.exe'
[IO.File]::WriteAllBytes($harnessPath, $image)
$digest = (Get-FileHash -LiteralPath $harnessPath -Algorithm SHA256).Hash.ToLowerInvariant()
$revision = 'a' * 40
$toolchain = 'nightly-2026-11-09-aarch64-pc-windows-msvc'
$receipt = [ordered]@{
    NativePlatform='ARM64'; ProjectRevision=$revision; SourceCommit=$lock.Commit
    SourceArchiveSha256=$lock.ArchiveSha256; SourceDirectory=$source; Toolchain=$toolchain
    HarnessExecutable=$harnessPath; HarnessSha256=$digest; NativeBuilds=@()
}
$bundlePath = Join-Path $scratch 'bundle'
$manifest = New-BonsaiPrismBackendBundle -Receipt $receipt -Directory $bundlePath
Assert ($manifest.SchemaVersion -eq 1 -and $manifest.Files.Count -eq 1) 'Prepared tools did not include the Rust conformance harness.'
$manifestPath = Join-Path $bundlePath 'manifest.json'
$originalManifest = [IO.File]::ReadAllText($manifestPath)
$previousRevision = $env:GITHUB_SHA
try {
    $env:GITHUB_SHA = $revision
    $bundle = Import-BonsaiPrismBackendBundle -Directory $bundlePath -Repository $runtimeSource -Toolchain $toolchain
    Assert ($bundle.HarnessSha256 -ceq $digest -and $bundle.ManifestSha256 -cmatch '^[a-f0-9]{64}$') 'Harness provenance was lost.'
    $env:GITHUB_SHA = 'c' * 40
    Assert-Failure { Import-BonsaiPrismBackendBundle -Directory $bundlePath -Repository $runtimeSource } 'Foreign revision tools were accepted.'
    $env:GITHUB_SHA = $revision
    Assert-Failure { Import-BonsaiPrismBackendBundle -Directory $bundlePath -Repository $runtimeSource -Toolchain 'wrong' } 'A foreign compiler toolchain was accepted.'
    $executable = Join-Path $bundlePath 'upstream_prism.exe'
    $changed = $image.Clone(); $changed[100] = 1
    [IO.File]::WriteAllBytes($executable, $changed)
    Assert-Failure { Import-BonsaiPrismBackendBundle -Directory $bundlePath -Repository $runtimeSource } 'Modified same-length executable bytes were accepted.'
    [IO.File]::WriteAllBytes($executable, $image)
    foreach ($mutation in @('SchemaVersion', 'FileDigest', 'Architecture', 'SourcePin', 'ExtraFile')) {
        $record = $originalManifest | ConvertFrom-Json -AsHashtable
        switch -CaseSensitive ($mutation) {
            'SchemaVersion' { $record.SchemaVersion = 2 }
            'FileDigest' { $record.Files[0].Sha256 = 'd' * 64 }
            'Architecture' { $record.Files[0].PeMachine = '0x8664' }
            'SourcePin' { $record.SourceArchiveSha256 = 'e' * 64 }
            'ExtraFile' { $record.Files += $record.Files[0] }
        }
        [IO.File]::WriteAllText($manifestPath, ($record | ConvertTo-Json -Depth 10))
        Assert-Failure { Import-BonsaiPrismBackendBundle -Directory $bundlePath -Repository $runtimeSource } "Invalid $mutation provenance was accepted."
    }
    [IO.File]::WriteAllText($manifestPath, $originalManifest)
    $backendSource = Join-Path $bundlePath 'source/tests/test-backend-ops.cpp'
    [IO.File]::AppendAllText($backendSource, '// tampered')
    Assert-Failure { Import-BonsaiPrismBackendBundle -Directory $bundlePath -Repository $runtimeSource } 'Modified pinned source was accepted.'
} finally { $env:GITHUB_SHA = $previousRevision }
Write-Output "Prism compiled tool handoff and provenance checks passed. Evidence: $scratch"
