[CmdletBinding()]
param([switch]$Offline, [switch]$InstallationOnly)

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"

$repositoryRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$pesterManifest = Join-Path $repositoryRoot "launcher\vendor\PowerShellModules\Pester\4.10.1\Pester.psd1"
if (-not (Test-Path -LiteralPath $pesterManifest -PathType Leaf)) {
    throw "Project-local Pester 4.10.1 is missing. Run tools\prepare-launcher-tests.ps1 first."
}
Import-Module -Name $pesterManifest -Force -ErrorAction Stop
$pesterCommand = Get-Command Invoke-Pester -ErrorAction Stop
if ($pesterCommand.Module.Version -ne [Version]"4.10.1") {
    throw "Launcher tests require Pester 4.10.1."
}
$testsRoot = Join-Path $repositoryRoot "launcher\tests"
$scripts = $testsRoot
if ($InstallationOnly) {
    $scripts = @((Join-Path $testsRoot 'install-project.Tests.ps1'),
                 (Join-Path $testsRoot 'bootstrap-repair-routing.Tests.ps1'))
} elseif ($Offline) {
    # Leave SDK extraction, the real venv probe and the persistent .runtime
    # preparation audit to the full verification run in a candidate checkout.
    $fullOnly = @('build-host.Tests.ps1', 'pt-runtime.Tests.ps1', 'webui-preparation.Tests.ps1')
    $scripts = @(Get-ChildItem -LiteralPath $testsRoot -Filter '*.Tests.ps1' -File |
        Where-Object { $_.Name -notin $fullOnly } | Sort-Object Name | ForEach-Object FullName)
    if (-not $scripts.Count) { throw 'No isolated launcher tests found.' }
}
$oldProfile = $env:DFL_PT_LAUNCHER_DATA_DIR
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$profilePath = Join-Path $tempRoot ('pt-launcher-tests-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $profilePath | Out-Null
try {
    $env:DFL_PT_LAUNCHER_DATA_DIR = $profilePath
    $result = Invoke-Pester -Script $scripts -PassThru -Show Failed,Summary
} finally {
    $env:DFL_PT_LAUNCHER_DATA_DIR = $oldProfile
    $directory = Get-Item -LiteralPath $profilePath -Force
    if ($directory.FullName -eq $profilePath -and $directory.Parent.FullName -eq $tempRoot.TrimEnd('\') -and
        -not ($directory.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        Remove-Item -LiteralPath $directory.FullName -Recurse -Force
    }
}
if ($null -eq $result -or $result.TotalCount -eq 0 -or $result.FailedCount -ne 0) {
    throw "Launcher Pester tests failed."
}
if ($InstallationOnly -and $result.PassedCount -ne $result.TotalCount) { throw 'Mandatory installation or upgrade tests were skipped.' }
Write-Host "Launcher Pester tests passed: $($result.PassedCount)/$($result.TotalCount)"
