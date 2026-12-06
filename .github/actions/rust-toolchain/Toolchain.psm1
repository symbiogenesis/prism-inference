#Requires -Version 7.6
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

function Install-VerifiedRustToolchain {
    <#
    .SYNOPSIS
    Installs or verifies an exact Rust toolchain and returns its compiler digest.
    .DESCRIPTION
    Checks the compiler host, exact rustup sysroot and required components.
    An invalid restored cache may be replaced once on a hosted runner; owner
    installations and failed fresh installations are never removed or retried.
    .PARAMETER Toolchain
    Exact dated or versioned toolchain including the expected host triple.
    .PARAMETER ExpectedHost
    Required native compiler host triple.
    .PARAMETER ToolchainPath
    Absolute path to the selected toolchain below rustup's toolchains directory.
    .PARAMETER Components
    Required rustup components to install and verify.
    .PARAMETER CacheRestored
    Indicates that the exact toolchain directory came from an optional cache.
    .PARAMETER HostedRunner
    Permits one replacement of an invalid restored cache on an ephemeral runner.
    .PARAMETER RunRustup
    Command adapter for rustup; focused controls may provide a deterministic fixture.
    .PARAMETER TestLinkerFile
    File-existence adapter for the required bundled Windows ARM64 linker.
    .OUTPUTS
    System.String. SHA-256 of the verified rustc verbose version lines.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)][string]$Toolchain,
        [Parameter(Mandatory)][string]$ExpectedHost,
        [Parameter(Mandatory)][string]$ToolchainPath,
        [string[]]$Components = @(),
        [switch]$CacheRestored,
        [switch]$HostedRunner,
        [scriptblock]$RunRustup = {
            param([string[]]$Arguments)
            & rustup @Arguments
            if ($LASTEXITCODE -ne 0) { throw "rustup $($Arguments -join ' ') exited with code $LASTEXITCODE." }
        },
        [scriptblock]$TestLinkerFile = { param([string]$Path) [IO.File]::Exists($Path) }
    )
    if ($Toolchain -cnotmatch '^(?:(?:stable|beta|nightly)-[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]+\.[0-9]+\.[0-9]+)-(?<host>[a-z0-9_]+(?:-[a-z0-9_]+){2,})$' -or $Matches.host -cne $ExpectedHost) {
        throw 'Expected an exact toolchain with its matching host triple.'
    }
    if (-not [IO.Path]::IsPathFullyQualified($ToolchainPath) -or
        [IO.Path]::GetFileName([IO.Path]::TrimEndingDirectorySeparator($ToolchainPath)) -cne $Toolchain -or
        [IO.Path]::GetFileName([IO.Path]::GetDirectoryName([IO.Path]::TrimEndingDirectorySeparator($ToolchainPath))) -cne 'toolchains') {
        throw 'Expected the exact pinned rustup toolchain directory.'
    }
    foreach ($component in $Components) {
        if ($component -cnotmatch '^[a-z0-9][a-z0-9-]*$') { throw 'Invalid Rust component name.' }
    }
    $install = {
        $arguments = @('toolchain', 'install', $Toolchain, '--profile', 'minimal', '--no-self-update')
        if ($Components.Count) { $arguments += @('--component', ($Components -join ',')) }
        & $RunRustup -Arguments $arguments | ForEach-Object { Write-Information -MessageData $_ -InformationAction Continue }
    }
    $verify = {
        param([scriptblock]$LinkerFileExists)
        # rustup run never installs a missing compiler implicitly.
        $identity = @(& $RunRustup -Arguments @('run', $Toolchain, 'rustc', '-vV'))
        if ($identity -cnotcontains "host: $ExpectedHost") { throw 'Rust compiler has an unexpected host.' }
        $sysroot = ((& $RunRustup -Arguments @('run', $Toolchain, 'rustc', '--print', 'sysroot')) | Out-String).Trim()
        if ([IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($sysroot)) -cne [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($ToolchainPath))) {
            throw 'Rust compiler resolved outside the exact toolchain directory.'
        }
        if ($ExpectedHost -ceq 'aarch64-pc-windows-msvc' -and
            -not (& $LinkerFileExists (Join-Path $ToolchainPath "lib/rustlib/$ExpectedHost/bin/rust-lld.exe"))) {
            throw 'The pinned Rust toolchain is missing its bundled Windows ARM64 linker.'
        }
        $installed = @(& $RunRustup -Arguments @('component', 'list', '--toolchain', $Toolchain, '--installed', '--quiet'))
        foreach ($component in $Components) {
            if ($installed -cnotcontains $component -and $installed -cnotcontains "$component-$ExpectedHost") {
                throw "Required Rust component is missing: $component"
            }
        }
        return ,$identity
    }
    if (-not $CacheRestored) { & $install }
    try {
        $identity = & $verify $TestLinkerFile
    } catch {
        # A bad optional cache may be discarded once on an ephemeral hosted
        # runner. Never uninstall an owner-managed installation or hide a bad
        # fresh install, and require the replacement to pass the same checks.
        if (-not ($CacheRestored -and $HostedRunner)) { throw }
        Write-Warning "Discarding the invalid restored compiler: $_"
        & $RunRustup -Arguments @('toolchain', 'uninstall', $Toolchain) | ForEach-Object { Write-Information -MessageData $_ -InformationAction Continue }
        & $install
        $identity = & $verify $TestLinkerFile
    }
    foreach ($line in $identity) { Write-Information -MessageData $line -InformationAction Continue }
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($identity -join "`n")))).ToLowerInvariant()
}

Export-ModuleMember -Function Install-VerifiedRustToolchain
