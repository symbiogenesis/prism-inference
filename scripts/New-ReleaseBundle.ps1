#requires -Version 7.6
<#
.SYNOPSIS
Packages checked Windows executables with licenses and an exact source receipt.
#>
[CmdletBinding()]
[OutputType([Collections.IDictionary])]
param(
    [Parameter(Mandatory)][string]$BuildDirectory,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][ValidateSet('aarch64-pc-windows-msvc','x86_64-pc-windows-msvc')][string]$Target,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$SourceRevision,
    [Parameter(Mandatory)][ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+$')][string]$Version,
    [Parameter(Mandatory)][string]$Toolchain,
    [Parameter(Mandatory)][string]$ReleaseCheckPath,
    [switch]$RequireStaticRuntime
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Import-Module (Join-Path $PSScriptRoot 'Bonsai.Common.psm1')
Import-Module (Join-Path $PSScriptRoot 'Bonsai.Native.psm1')
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$build = Resolve-ExternalPath $BuildDirectory
$output = Resolve-ExternalPath $OutputDirectory
$releaseCheck = Resolve-ExternalPath $ReleaseCheckPath
if (-not [IO.Directory]::Exists($build)) { throw 'The release build directory does not exist.' }
if (Test-Path -LiteralPath $output) { throw 'Use a new release bundle output directory.' }
$git = (Get-Command git -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$identity = Invoke-BonsaiNativeProcess -Executable $git -ArgumentList @('-C',$repo,'rev-parse','HEAD') -WorkingDirectory $build -TimeoutSeconds 30
if ($identity.ExitCode -or $identity.StandardOutput.Trim() -cne $SourceRevision) { throw 'The checked source revision differs from the release receipt.' }
$status = Invoke-BonsaiNativeProcess -Executable $git -ArgumentList @('-C',$repo,'status','--porcelain=v1','--untracked-files=normal') -WorkingDirectory $build -TimeoutSeconds 30
if ($status.ExitCode -or $status.StandardOutput.Trim()) { throw 'Release bundles require a clean source checkout.' }
$versionCheck = Invoke-BonsaiNativeProcess -Executable $releaseCheck -ArgumentList @('version', $repo) -WorkingDirectory $build
if ($versionCheck.ExitCode) { throw "Release package metadata rejected: $($versionCheck.StandardError.Trim())" }
if ($versionCheck.StandardOutput.Trim() -cne $Version) { throw 'The package version differs from the release receipt.' }
$toolchainPin = [IO.File]::ReadAllText((Join-Path $repo 'rust-toolchain.toml'))
$channel = [regex]::Match($toolchainPin, '(?m)^channel = "(?<Channel>nightly-[0-9]{4}-[0-9]{2}-[0-9]{2})"\r?$')
if (-not $channel.Success -or $Toolchain -cne "$($channel.Groups['Channel'].Value)-$Target") {
    throw 'The release toolchain must match the pinned channel and target.'
}
$executables = @('prism-inference.exe','bonsai-token-worker.exe','bonsai-swift-worker.exe','prism-inference-server.exe','bonsai-gguf.exe')
$mode = if ($RequireStaticRuntime) { 'static-runtime' } else { 'machine' }
$imageArguments = @('pe', $Target, $mode) + @($executables | ForEach-Object { Join-Path $build $_ })
$imageCheck = Invoke-BonsaiNativeProcess -Executable $releaseCheck -ArgumentList $imageArguments -WorkingDirectory $build
if ($imageCheck.ExitCode) { throw "Release PE verification rejected the bundle: $($imageCheck.StandardError.Trim())" }
[void][IO.Directory]::CreateDirectory($output)
$files = Join-Path $output 'files'
[void][IO.Directory]::CreateDirectory($files)
foreach ($name in $executables) {
    [IO.File]::Copy((Join-Path $build $name), (Join-Path $files $name), $false)
}
foreach ($name in @('LICENSE','NOTICE','PRISM-LICENSE.txt','CAMELID-LICENSE.txt')) {
    [IO.File]::Copy((Join-Path $repo $name), (Join-Path $files $name), $false)
}
$inventory = @(Get-ChildItem -LiteralPath $files -File | Sort-Object Name | ForEach-Object {
    [ordered]@{ Name = $_.Name; Bytes = $_.Length; Sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
})
$stem = "prism-inference-$Version-$Target"
$archive = Join-Path $output ($stem + '.zip')
Compress-Archive -LiteralPath @(Get-ChildItem -LiteralPath $files -File | ForEach-Object FullName) -DestinationPath $archive -CompressionLevel Fastest
$receipt = [ordered]@{
    SchemaVersion = 1
    Repository = 'https://github.com/symbiogenesis/prism-inference'
    SourceRevision = $SourceRevision
    Version = $Version
    Target = $Target
    Toolchain = $Toolchain
    Files = $inventory
    Archive = [ordered]@{ Name = [IO.Path]::GetFileName($archive); Bytes = (Get-Item -LiteralPath $archive).Length; Sha256 = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() }
    RunId = $env:GITHUB_RUN_ID
    RunAttempt = $env:GITHUB_RUN_ATTEMPT
}
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $output ($stem + '.receipt.json')) -Encoding utf8NoBOM
return $receipt
