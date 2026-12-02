#Requires -Version 7.6
<# Repair or admit a source/digest-bound native checker and check immutable outgoing tips. #>
[CmdletBinding()]
[OutputType([string])]
param(
    [string]$Root = (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent),
    [string]$TargetDirectory = (Join-Path ([IO.Path]::GetTempPath()) 'Prism-Push-Sanity-Cargo'),
    [switch]$Prepare,
    [string]$Commit
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
function Test-PushCheckerReceipt {
    [CmdletBinding()]
    [OutputType([bool])]
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string]$Image, [Parameter(Mandatory)][string]$SourceIdentity, [Parameter(Mandatory)][string]$CheckImage)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf) -or -not (Test-Path -LiteralPath $Image -PathType Leaf)) { return $false }
    try {
        $receipt = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable
        $matchesSource = $receipt -is [Collections.IDictionary] -and $receipt.Count -eq 3 -and
            $receipt.Contains('SchemaVersion') -and $receipt.Contains('SourceIdentity') -and $receipt.Contains('Sha256') -and
            $receipt.SchemaVersion -is [long] -and $receipt.SchemaVersion -eq 1 -and
            $receipt.SourceIdentity -is [string] -and $receipt.Sha256 -is [string] -and
            $receipt.SourceIdentity -ceq $SourceIdentity
        if (-not $matchesSource) { return $false }
        # Verify the private copy that the hook will execute. Concurrent cache
        # repair can replace the shared Cargo output after this check.
        [IO.File]::Copy($Image, $CheckImage, $true)
        return $receipt.Sha256 -ceq (Get-FileHash -LiteralPath $CheckImage -Algorithm SHA256).Hash.ToLowerInvariant()
    } catch { return $false }
}
function Lock-PushCheckerCache {
    [CmdletBinding()]
    [OutputType([IO.FileStream])]
    param([string]$Target, [Diagnostics.Stopwatch]$Started)
    [void][IO.Directory]::CreateDirectory($Target)
    $lock = Join-Path $Target 'push-checker.lock'
    while ($Started.ElapsedMilliseconds -lt 180000) {
        try { return [IO.File]::Open($lock, 'OpenOrCreate', 'ReadWrite', 'None') }
        catch [IO.IOException] {
            if (($_.Exception.HResult -band 0xffff) -notin @(32, 33)) { throw }
            Start-Sleep -Milliseconds 100
        }
    }
    throw 'Push blocked: checker cache lock could not be acquired within the original allowance.'
}
function Invoke-PushCheckerRepair {
    [CmdletBinding()]
    [OutputType([void])]
    param([string]$Scratch, [string[]]$BuildArguments, [hashtable]$BuildEnvironment, [Diagnostics.Stopwatch]$Started)
    $supervisor = $env:BONSAI_TOOLS_PATH
    if (-not $supervisor -and $env:LOCALAPPDATA) {
        foreach ($product in @('SnapdragonBonsai', 'SwiftBonsai2')) {
            $build = Join-Path $env:LOCALAPPDATA "$product/build/maintenance"
            foreach ($cargoProfile in @('aarch64-pc-windows-msvc/release', 'release')) {
                $candidate = Join-Path $build "$cargoProfile/bonsai-tools.exe"
                if (Test-Path -LiteralPath $candidate -PathType Leaf) { $supervisor = $candidate; break }
            }
            if ($supervisor) { break }
        }
    }
    if (-not $supervisor) {
        $command = Get-Command bonsai-tools.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command) { $supervisor = $command.Source }
    }
    if (-not $supervisor -or -not [IO.Path]::IsPathFullyQualified($supervisor) -or
        [IO.Path]::GetExtension($supervisor) -ine '.exe' -or -not (Test-Path -LiteralPath $supervisor -PathType Leaf)) {
        throw 'Push blocked: automatic checker repair requires the prebuilt bonsai-tools native supervisor. Use the Runner maintenance install, PATH, or BONSAI_TOOLS_PATH.'
    }
    $cargo = Get-Command cargo.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $cargoPath = if ($cargo) { $cargo.Source } else {
        $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
        Join-Path $cargoHome 'bin/cargo.exe'
    }
    if (-not [IO.Path]::IsPathFullyQualified($cargoPath) -or -not (Test-Path -LiteralPath $cargoPath -PathType Leaf)) {
        throw 'Push blocked: automatic checker repair requires the installed native Cargo executable.'
    }
    # Reserve 30 seconds for outgoing checks and five for native tree teardown
    # inside the original 270-second work deadline.
    $seconds = [long][Math]::Min(175, [Math]::Floor((235000 - $Started.ElapsedMilliseconds) / 1000))
    if ($seconds -lt 1) { throw 'Push blocked: checker repair cannot fit in the original push allowance.' }
    $request = Join-Path $Scratch 'repair.json'
    @{
        operation = 'invoke'
        filePath = $cargoPath
        arguments = $BuildArguments
        environment = $BuildEnvironment
        timeoutSeconds = $seconds
        buildCommand = $false
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $request -Encoding utf8NoBOM
    Write-Information -MessageData 'Push sanity is rebuilding its committed checker offline.' -InformationAction Continue
    $result = (& $supervisor release-tool --request $request) | ConvertFrom-Json
    if ($LASTEXITCODE) { throw 'Push blocked: native checker repair failed.' }
    if ($result.stderr) { [Console]::Error.Write($result.stderr) }
}
function Get-PushPowerObservation {
    [CmdletBinding()]
    [OutputType([string])]
    param()
    try {
        [void][Reflection.Assembly]::Load('System.Windows.Forms')
        $power = [Windows.Forms.SystemInformation]::PowerStatus
        return "AC=$($power.PowerLineStatus); charge=$($power.BatteryLifePercent); flags=$($power.BatteryChargeStatus); battery saver unknown"
    } catch { return 'AC=unknown; charge=unknown; flags=unknown; battery saver unknown' }
}
$started = [Diagnostics.Stopwatch]::StartNew()
$updates = if (-not $Prepare -and -not $Commit -and [Console]::IsInputRedirected) { [Console]::In.ReadToEnd() } else { '' }
if (-not $updates.Trim() -and -not $Prepare -and -not $Commit) { return }
if (-not $IsWindows -or [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'Arm64') { throw 'Push sanity requires native Windows ARM64 PowerShell.' }
if ($Prepare -and $Commit) { throw 'Choose preparation or a commit check.' }
$originalPwsh = $env:PRISM_PUSH_PWSH_PATH
$originalChecksum = $env:CARGO_UNSTABLE_CHECKSUM_FRESHNESS
$originalFingerprint = $env:CARGO_BUILD_FINGERPRINT
$originalIncremental = $env:CARGO_INCREMENTAL
$originalAutoInstall = $env:RUSTUP_AUTO_INSTALL
$originalReplacements = $env:GIT_NO_REPLACE_OBJECTS
$gitEnvironment = @{}
foreach ($name in @('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_COMMON_DIR', 'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_NAMESPACE', 'GIT_CONFIG', 'GIT_CONFIG_COUNT', 'GIT_CONFIG_PARAMETERS', 'GIT_SHALLOW_FILE')) {
    $gitEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
    [Environment]::SetEnvironmentVariable($name, [NullString]::Value)
}
$env:GIT_NO_REPLACE_OBJECTS = '1'
$env:PRISM_PUSH_PWSH_PATH = [Environment]::ProcessPath
Write-Information -MessageData "Push sanity power before: $(Get-PushPowerObservation)." -InformationAction Continue
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('Prism-Push-Bootstrap-' + [guid]::NewGuid().ToString('N'))
try {
    [void][IO.Directory]::CreateDirectory($scratch)
    $target = [IO.Path]::GetFullPath($TargetDirectory)
    $tool = Join-Path $target 'aarch64-pc-windows-msvc/debug/prism-source-sanity.exe'
    $receipt = Join-Path $target 'push-checker.json'
    $checkImage = Join-Path $scratch 'prism-source-sanity.exe'
    $receiptArguments = @{ Path = $receipt; Image = $tool; SourceIdentity = ''; CheckImage = $checkImage }
    $head = (git -C $Root rev-parse --verify HEAD).Trim()
    $inputs = @('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'tools/source-sanity')
    $entries = [Collections.Generic.Dictionary[string, string]]::new([StringComparer]::Ordinal)
    foreach ($entry in (git -C $Root ls-tree $head -- @inputs .cargo)) {
        if ($entry -cnotmatch '^[0-9]+ (blob|tree) ([0-9a-f]{40}(?:[0-9a-f]{24})?)\t(.+)$') { throw 'Push blocked: invalid committed checker input.' }
        $type, $object, $path = $Matches[1], $Matches[2], $Matches[3]
        if ($path -cin @('tools/source-sanity', '.cargo')) {
            if ($type -cne 'tree') { throw 'Push blocked: expected a committed checker input directory.' }
        } elseif ($path -cnotin $inputs -or $type -cne 'blob') { throw 'Push blocked: unexpected committed checker input.' }
        $entries.Add($path, $object)
    }
    $objects = foreach ($path in $inputs) {
        if (-not $entries.ContainsKey($path)) { throw 'Push blocked: committed checker input identities are incomplete.' }
        $entries[$path]
    }
    $objects += if ($entries.ContainsKey('.cargo')) { $entries['.cargo'] } else { 'absent:.cargo' }
    $receiptArguments.SourceIdentity = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($objects -join "`n")))).ToLowerInvariant()
    $needsBuild = $Prepare -or -not (Test-PushCheckerReceipt @receiptArguments)
    if ($Commit -and $needsBuild) {
        throw 'Push blocked: native checker is missing, stale or corrupt. Run .github/ci/Check-PushSanity.ps1 -Prepare in a declared source-build allowance under native process-tree supervision.'
    }
    $archive = Join-Path $scratch 'policy.zip'
    $policy = Join-Path $scratch 'source'
    $arguments = @('-C', $Root, 'archive', '--format=zip', "--output=$archive", $head)
    if ($needsBuild) {
        $cacheLock = Lock-PushCheckerCache -Target $target -Started $started
        try {
            # A concurrent push may have repaired this exact identity while we waited.
            $needsBuild = $Prepare -or -not (Test-PushCheckerReceipt @receiptArguments)
            if ($needsBuild) {
                [IO.File]::Delete($receipt)
                git @arguments '-0'
                [IO.Compression.ZipFile]::ExtractToDirectory($archive, $policy)
                $pin = @(Get-Content -LiteralPath (Join-Path $policy 'rust-toolchain.toml') | Where-Object { $_ -cmatch '^channel\s*=\s*"nightly-[0-9]{4}-[0-9]{2}-[0-9]{2}"\s*$' })
                if ($pin.Count -ne 1) { throw 'Checker build requires one dated nightly compiler pin.' }
                $toolchain = ($pin[0] -split '"')[1] + '-aarch64-pc-windows-msvc'
                $buildEnvironment = @{
                    CARGO_UNSTABLE_CHECKSUM_FRESHNESS = 'true'
                    CARGO_BUILD_FINGERPRINT = 'content'
                    CARGO_INCREMENTAL = '1'
                    RUSTUP_AUTO_INSTALL = '0'
                }
                # Dirty just the checker target so Cargo cannot bless corrupted output.
                $metadata = 'prism_push_prepare_' + [guid]::NewGuid().ToString('N')
                $buildArguments = @("+$toolchain", '-Z', 'unstable-options', '-C', $policy,
                    'rustc', '--quiet', '--locked', '--offline', '--package', 'prism-source-sanity',
                    '--bin', 'prism-source-sanity', '--target', 'aarch64-pc-windows-msvc', '--target-dir', $target,
                    '--', '-C', "metadata=$metadata")
                if ($Prepare) {
                    foreach ($entry in $buildEnvironment.GetEnumerator()) { [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value) }
                    cargo @buildArguments
                } else {
                    Invoke-PushCheckerRepair -Scratch $scratch -BuildArguments $buildArguments -BuildEnvironment $buildEnvironment -Started $started
                }
                $pendingReceipt = "$receipt.tmp"
                try {
                    @{ SchemaVersion = 1; SourceIdentity = $receiptArguments.SourceIdentity; Sha256 = (Get-FileHash -LiteralPath $tool -Algorithm SHA256).Hash.ToLowerInvariant() } |
                        ConvertTo-Json | Set-Content -LiteralPath $pendingReceipt -Encoding utf8NoBOM
                    $receiptArguments.Path = $pendingReceipt
                    if (-not (Test-PushCheckerReceipt @receiptArguments)) { throw 'Push blocked: rebuilt checker failed receipt verification.' }
                    [IO.File]::Move($pendingReceipt, $receipt, $true)
                } finally { [IO.File]::Delete($pendingReceipt) }
            }
        } finally { $cacheLock.Dispose() }
        if ($Prepare) {
            'Prepared committed native source checker.'
            return
        }
    }
    if (-not $needsBuild) {
        git @arguments -- .github/ci/Check-SourceSnapshot.ps1 .github/ci/PowerShellContract.psm1 .github/ci/Test-Workflow.ps1
        [IO.Compression.ZipFile]::ExtractToDirectory($archive, $policy)
    }
    $arguments = @('--root', $Root, '--policy-root', $policy, '--bootstrap-milliseconds', $started.ElapsedMilliseconds)
    if ($Commit) { $arguments += @('--check-commit', $Commit) }
    $updates | & $checkImage @arguments
    if ($LASTEXITCODE) { throw 'Push blocked: immutable source sanity did not pass.' }
} finally {
    try {
        $temporary = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath([IO.Path]::GetTempPath())) + [IO.Path]::DirectorySeparatorChar
        $absolute = [IO.Path]::GetFullPath($scratch)
        if (-not $absolute.StartsWith($temporary, [StringComparison]::OrdinalIgnoreCase) -or -not [IO.Path]::GetFileName($absolute).StartsWith('Prism-Push-Bootstrap-', [StringComparison]::Ordinal)) { throw 'Push bootstrap cleanup escaped temporary storage.' }
        if (Test-Path -LiteralPath $absolute -PathType Container) { Remove-Item -LiteralPath $absolute -Recurse -Force }
    } finally {
        Write-Information -MessageData "Push sanity power after: $(Get-PushPowerObservation); aggregate elapsed=$($started.Elapsed)." -InformationAction Continue
        foreach ($entry in @(@{ Name = 'PRISM_PUSH_PWSH_PATH'; Value = $originalPwsh }, @{ Name = 'CARGO_UNSTABLE_CHECKSUM_FRESHNESS'; Value = $originalChecksum }, @{ Name = 'CARGO_BUILD_FINGERPRINT'; Value = $originalFingerprint }, @{ Name = 'CARGO_INCREMENTAL'; Value = $originalIncremental }, @{ Name = 'RUSTUP_AUTO_INSTALL'; Value = $originalAutoInstall }, @{ Name = 'GIT_NO_REPLACE_OBJECTS'; Value = $originalReplacements })) {
            if ($null -eq $entry.Value) { [Environment]::SetEnvironmentVariable($entry.Name, [NullString]::Value) }
            else { [Environment]::SetEnvironmentVariable($entry.Name, $entry.Value) }
        }
        foreach ($name in $gitEnvironment.Keys) {
            if ($null -eq $gitEnvironment[$name]) { [Environment]::SetEnvironmentVariable($name, [NullString]::Value) }
            else { [Environment]::SetEnvironmentVariable($name, $gitEnvironment[$name]) }
        }
    }
}
