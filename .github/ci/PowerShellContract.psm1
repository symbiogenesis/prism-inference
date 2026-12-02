#Requires -Version 7.6
<# Validate source-level PowerShell contracts without executing the parsed source. #>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

function Assert-ParameterContract {
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)][Management.Automation.Language.ParamBlockAst]$ParamBlock,
        [Parameter(Mandatory)][string]$Context
    )
    foreach ($parameter in $ParamBlock.Parameters) {
        if (-not $parameter.Attributes.Where({ $_ -is [Management.Automation.Language.TypeConstraintAst] }, 'First').Count) {
            throw "${Context}: parameter $($parameter.Name) must declare a type."
        }
    }
    $attributes = @(foreach ($attribute in $ParamBlock.Attributes) { $attribute.TypeName.Name })
    if ('CmdletBinding' -notin $attributes) { throw "${Context}: declare CmdletBinding." }
    if ('OutputType' -notin $attributes) { throw "${Context}: declare an explicit OutputType, including void for commands with no output." }
}

function Assert-PrismPowerShellContract {
    <#
    .SYNOPSIS
    Validates the PowerShell source contract against a parsed syntax tree.
    .PARAMETER ScriptAst
    The successfully parsed script or module syntax tree.
    .PARAMETER Path
    The source path used for extension checks and diagnostics.
    #>
    [CmdletBinding()]
    [OutputType([void])]
    param(
        [Parameter(Mandatory)][Management.Automation.Language.ScriptBlockAst]$ScriptAst,
        [Parameter(Mandatory)][string]$Path
    )
    $extension = [IO.Path]::GetExtension($Path)
    if ($extension -eq '.psd1') { return }
    if ($null -eq $ScriptAst.ScriptRequirements -or $ScriptAst.ScriptRequirements.RequiredPSVersion -lt [version]'7.6') {
        throw "${Path}: declare #requires -Version 7.6 or later."
    }
    if ($extension -eq '.ps1') {
        if ($null -eq $ScriptAst.ParamBlock) { throw "${Path}: declare a typed script param block." }
        Assert-ParameterContract -ParamBlock $ScriptAst.ParamBlock -Context $Path
    }
    if ($null -eq $ScriptAst.EndBlock) { throw "${Path}: declare the required script-scope statements." }
    $statements = $ScriptAst.EndBlock.Statements
    if (-not $statements.Where({ $_.Extent.Text -match '^Set-StrictMode\s+-Version\s+Latest$' }, 'First').Count) {
        throw "${Path}: enable Set-StrictMode -Version Latest at script scope."
    }
    foreach ($preference in @('ErrorActionPreference', 'PSNativeCommandUseErrorActionPreference')) {
        $expected = if ($preference -eq 'ErrorActionPreference') { "'Stop'" } else { '$true' }
        if (-not $statements.Where({
            $_ -is [Management.Automation.Language.AssignmentStatementAst] -and
            $_.Left.Extent.Text -ceq ('$' + $preference) -and $_.Right.Extent.Text -ceq $expected
        }, 'First').Count) { throw "${Path}: set `$$preference = $expected at script scope." }
    }
    $functions = $ScriptAst.FindAll({ param([Management.Automation.Language.Ast]$Node) $Node -is [Management.Automation.Language.FunctionDefinitionAst] }, $true)
    foreach ($function in $functions) {
        if ($null -eq $function.Body.ParamBlock -or ($null -ne $function.Parameters -and $function.Parameters.Count)) {
            throw "${Path}: $($function.Name) must use a typed advanced-function param block."
        }
        Assert-ParameterContract -ParamBlock $function.Body.ParamBlock -Context "$Path/$($function.Name)"
    }
}

Export-ModuleMember -Function Assert-PrismPowerShellContract
