[CmdletBinding()]
param(
    [ValidateSet('Configuration', 'Offline', 'Full')][string]$Mode = 'Full',
    [string]$UpdateManifest = '',
    [string]$MirrorManifest = '',
    [switch]$CheckSourceSnapshot,
    [switch]$InstallDependencies,
    [switch]$SkipWebuiTests,
    [switch]$SkipLauncherTests,
    [switch]$SkipPythonTests,
    [switch]$SkipBuild,
    [switch]$SkipSmoke
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$repositoryRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$webuiRoot = Join-Path $repositoryRoot "webui"
$versionSource = Get-Content -LiteralPath (Join-Path $repositoryRoot "release\version.json") -Raw -Encoding UTF8 | ConvertFrom-Json

function Write-Step {
    param([string]$Text)
    Write-Host "[verify-release] $Text" -ForegroundColor Cyan
}

function Assert-ExitCode {
    param([string]$Label)
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE."
    }
}

function Find-Node {
    $candidate = Join-Path $repositoryRoot "_internal\node\bin\node.exe"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
        $actual = & $candidate -p "process.versions.node"
        if ($LASTEXITCODE -eq 0 -and [String]::Equals($actual, [string]$versionSource.nodeVersion, [StringComparison]::Ordinal)) {
            return $candidate
        }
    }
    throw "Project-local Node.js $($versionSource.nodeVersion) is required."
}

function Find-Corepack {
    param([string]$Node)
    $alongside = Join-Path (Split-Path -Parent $Node) "corepack.cmd"
    if (Test-Path -LiteralPath $alongside -PathType Leaf) { return $alongside }
    throw "corepack is required to run pnpm $($versionSource.pnpmVersion)."
}

if ($Mode -ne 'Full' -and $InstallDependencies) {
    throw 'Dependency installation is only available in Full mode.'
}
if ($MirrorManifest -and -not $UpdateManifest) { throw '-MirrorManifest requires -UpdateManifest.' }
$node = Find-Node

Write-Step "Checking synchronized product/runtime versions"
& $node (Join-Path $PSScriptRoot "verify-version.mjs")
Assert-ExitCode "Version verification"

Write-Step "Checking UI translation keys and placeholder parity"
& $node (Join-Path $PSScriptRoot "check-i18n.mjs")
Assert-ExitCode "i18n verification"

Write-Step "Checking launcher configuration and Ed25519 with temporary test keys"
& $node --test (Join-Path $PSScriptRoot "tests\update-channel-signature.test.mjs")
Assert-ExitCode "Ed25519 signature tests"
& $node --test (Join-Path $PSScriptRoot "tests\dist-provenance.test.mjs")
Assert-ExitCode "Dist provenance regressions"

if ($UpdateManifest) {
    $policyArguments = @('verify-policy', '--manifest', $UpdateManifest, '--expected-version', $versionSource.launcherVersion)
    if ($MirrorManifest) { $policyArguments += @('--mirror', $MirrorManifest) }
    & $node (Join-Path $PSScriptRoot "update-channel-signature.mjs") @policyArguments
    Assert-ExitCode "Launcher candidate policy"
} else {
    Write-Step "No candidate supplied. Remote launcher manifest and production signature NOT verified."
}
if ($CheckSourceSnapshot -or $Mode -eq 'Full') {
    & $node (Join-Path $PSScriptRoot "release-snapshot.mjs")
    Assert-ExitCode "Source snapshot"
}
if ($Mode -eq 'Configuration') {
    Write-Step "Local configuration checks passed."
    return
}

if ($Mode -eq 'Full') {
    $env:PATH = (Split-Path -Parent $node) + [IO.Path]::PathSeparator + $env:PATH
    $corepack = Find-Corepack -Node $node
    Write-Step "Activating pinned pnpm $($versionSource.pnpmVersion)"
    & $corepack prepare "pnpm@$($versionSource.pnpmVersion)" --activate
    Assert-ExitCode "pnpm activation"
    $actualPnpm = (& $corepack pnpm --version | Select-Object -First 1)
    if (-not [String]::Equals($actualPnpm, [string]$versionSource.pnpmVersion, [StringComparison]::Ordinal)) {
        throw "Expected pnpm $($versionSource.pnpmVersion), but corepack selected $actualPnpm."
    }
    Write-Step "Validating the independent Python / PyTorch runtime"
    & (Join-Path $repositoryRoot "launcher\setup-runtime.ps1") -ProjectRoot $repositoryRoot -NoNetwork
    if (-not $?) { throw "Independent Python runtime validation failed." }
}
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
if ($InstallDependencies) {
    Write-Step "Installing pinned Python test dependencies"
    & $python -m pip install --disable-pip-version-check -r (Join-Path $repositoryRoot "requirements-test.txt")
    Assert-ExitCode "Python test dependency install"
}
if (-not $SkipPythonTests) {
    Write-Step "Running $Mode Python regressions with synthetic data and no GPU acceptance"
    $backendTests = @(
        '_internal/DeepFaceLab/tests/test_aligned_read_once.py',
        '_internal/DeepFaceLab/tests/test_batch_assembly.py',
        '_internal/DeepFaceLab/tests/test_data_reuse.py',
        '_internal/DeepFaceLab/tests/test_dfm_image_alignment.py',
        '_internal/DeepFaceLab/tests/test_dfm_exports.py',
        '_internal/DeepFaceLab/tests/test_dfm_reuse.py',
        '_internal/DeepFaceLab/tests/test_dfm_validation.py',
        '_internal/DeepFaceLab/tests/test_main_tae_cli.py',
        '_internal/DeepFaceLab/tests/test_me_data_features.py',
        '_internal/DeepFaceLab/tests/test_media_timeline.py',
        '_internal/DeepFaceLab/tests/test_merge_sequence.py',
        '_internal/DeepFaceLab/tests/test_pretrained_parent.py',
        '_internal/DeepFaceLab/tests/test_video_delivery.py',
        '_internal/DeepFaceLab/tests/test_sample_array_reuse.py',
        '_internal/DeepFaceLab/tests/test_tae_batch_reuse.py'
    )
    $toolTests = @(
        'tools/tests/test_download_sources.py',
        'tools/tests/test_batch_timing.py',
        'tools/tests/test_merge_preview.py',
        'tools/tests/test_package_launcher.py',
        'tools/tests/test_release_dependency_contract.py',
        'tools/tests/test_runtime_switch_entry_guards.py',
        'tools/tests/test_tae_adapter.py',
        'tools/tests/test_tae_data.py',
        'tools/tests/test_tae_initialization.py',
        'tools/tests/test_tae_evaluation.py',
        'tools/tests/test_temporal_merge_probe.py',
        'tools/tests/test_torch_runtime_profiles.py',
        'tools/tests/test_torch_runtime_switch.py',
        'tools/tests/test_windows_script_source_export.py',
        '-k', 'not test_prefix_install_generates_record_paths'
    )
    if ($Mode -eq 'Full') {
        # Full includes bounded synthetic CPU training tests. Never pick up
        # workstation evidence, real model caches or dual-GPU acceptance.
        $backendTests = @('_internal/DeepFaceLab/tests', '-k',
            'not test_real_two_gpu_ and not test_real_runner_waits_for_current_producer_stream')
        $toolTests = @('tools/tests', '-k',
            'not test_actual_production_ and not RealOfficialMetrics and not test_offline_lpips_load_is_strict and not test_scan_matches_official_serial_reference')
    }
    $priorDevices = $env:CUDA_VISIBLE_DEVICES
    $priorBytecode = $env:PYTHONDONTWRITEBYTECODE
    Push-Location $repositoryRoot
    try {
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $env:PYTHONDONTWRITEBYTECODE = '1'
        & $python -I -B -m pytest -p no:cacheprovider --rootdir=. -o pythonpath=_internal/DeepFaceLab/tests -q @backendTests
        Assert-ExitCode "PyTorch backend tests"
        & $python -I -B -m pytest -p no:cacheprovider --rootdir=. -q @toolTests
        Assert-ExitCode "Tool and release tests"
    } finally {
        $env:CUDA_VISIBLE_DEVICES = $priorDevices
        $env:PYTHONDONTWRITEBYTECODE = $priorBytecode
        Pop-Location
    }
}
if ($Mode -eq 'Full' -and -not $SkipSmoke) {
    Write-Step "Checking Python dependency health, pinned helper weights and native routes"
    & $python (Join-Path $PSScriptRoot "smoke_test.py")
    Assert-ExitCode "Python and native-tool smoke tests"
}

if ($InstallDependencies) {
    Write-Step "Installing locked WebUI dependencies"
    Push-Location $webuiRoot
    try {
        & $corepack pnpm install --frozen-lockfile
        Assert-ExitCode "WebUI dependency install"
    } finally {
        Pop-Location
    }
}

$requiredWebuiDependencies = @(
    "node_modules\vite\bin\vite.js",
    "node_modules\react\package.json",
    "node_modules\node-pty\package.json"
)
foreach ($relative in $requiredWebuiDependencies) {
    if ($SkipWebuiTests -and $Mode -eq 'Offline') { break }
    if (-not (Test-Path -LiteralPath (Join-Path $webuiRoot $relative) -PathType Leaf)) {
        throw "WebUI dependencies are incomplete ($relative). Stop the local preview, then run the pinned pnpm install explicitly or rerun with -InstallDependencies."
    }
}

if (-not $SkipWebuiTests) {
    Write-Step "Running isolated WebUI tests with generated DFL fixtures"
    $priorPython = $env:DFLSN_TEST_PYTHON
    $priorBytecode = $env:PYTHONDONTWRITEBYTECODE
    Push-Location $webuiRoot
    try {
        $env:DFLSN_TEST_PYTHON = $python
        # The temporary project reuses backend and package trees by junction.
        $env:PYTHONDONTWRITEBYTECODE = '1'
        & $node (Join-Path $webuiRoot "tests\run-isolated.mjs")
        Assert-ExitCode "WebUI tests"
    } finally {
        $env:DFLSN_TEST_PYTHON = $priorPython
        $env:PYTHONDONTWRITEBYTECODE = $priorBytecode
        Pop-Location
    }
}

if (-not $SkipLauncherTests) {
    Write-Step "Running launcher runtime UI and terminal-bridge tests"
    & $node --test (Join-Path $repositoryRoot "launcher\ui\tests\cuda-runtime.test.mjs")
    Assert-ExitCode "Launcher runtime UI tests"
    $bridgeTests = @(Get-ChildItem -LiteralPath (Join-Path $repositoryRoot "launcher\server\tests") -Filter *.test.mjs -File | Sort-Object Name | ForEach-Object FullName)
    & $node --test @bridgeTests
    Assert-ExitCode "Launcher terminal-bridge tests"

    Write-Step "Running launcher Pester tests under Windows PowerShell"
    $windowsPowerShell = Join-Path $env:WINDIR "System32\WindowsPowerShell\v1.0\powershell.exe"
    if (-not (Test-Path -LiteralPath $windowsPowerShell -PathType Leaf)) {
        throw "Windows PowerShell is required for launcher compatibility tests."
    }
    $launcherArguments = @('-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        (Join-Path $PSScriptRoot "run-launcher-tests.ps1"))
    if ($Mode -eq 'Offline') { $launcherArguments += '-Offline' }
    & $windowsPowerShell @launcherArguments
    Assert-ExitCode "Launcher Pester tests"
}

if ($Mode -eq 'Offline') {
    Write-Step "Selected offline checks passed. Build, smoke and hardware acceptance not performed."
    return
}

if (-not $SkipBuild) {
    Write-Step "Building WebUI production and Sites artifacts"
    Push-Location $webuiRoot
    try {
        & $corepack pnpm run build
        Assert-ExitCode "WebUI production build"
        & $corepack pnpm run test:sites
        Assert-ExitCode "Sites artifact tests"
    } finally {
        Pop-Location
    }
}

Write-Step "Checking that dist matches the current build inputs"
& $node (Join-Path $PSScriptRoot "dist-provenance.mjs") check
Assert-ExitCode "Dist freshness"

if (-not $SkipSmoke) {
    Write-Step "Smoke-testing the built WebUI over loopback HTTP"
    & $node (Join-Path $PSScriptRoot "smoke-dist.mjs")
    Assert-ExitCode "Built WebUI smoke test"
}

Write-Step "Selected local checks passed. This does not qualify or publish a release."
