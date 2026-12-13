$ErrorActionPreference = 'Stop'

Describe 'isolated native launcher replacement and startup rollback' {
    BeforeAll {
        $script:updateTestRoot = Join-Path $TestDrive 'native update'
        New-Item -ItemType Directory -Path $script:updateTestRoot | Out-Null
        $framework = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319'
        $compiler = Join-Path $framework 'csc.exe'
        $wpf = Join-Path $framework 'WPF'
        $padding = Join-Path $script:updateTestRoot 'padding.bin'
        [IO.File]::WriteAllBytes($padding, (New-Object byte[] (1024 * 1024)))
        $policy = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../update-signing-policy.json'))
        $refs = @('/r:System.Web.Extensions.dll', '/r:System.Xaml.dll',
            ('/r:' + (Join-Path $wpf 'PresentationFramework.dll')), ('/r:' + (Join-Path $wpf 'PresentationCore.dll')),
            ('/r:' + (Join-Path $wpf 'WindowsBase.dll')), ('/resource:' + $padding),
            ('/resource:' + $policy + ',DflPtWebUi.Launcher.UpdatePolicy'))
        $sources = @('launcher-self-update.Harness.cs', '../host/LauncherSelfUpdater.cs',
            '../host/LauncherUpdateMetadata.cs', '../host/LauncherUpdateSignature.cs',
            '../host/LauncherUpdateFileSystem.cs') | ForEach-Object { [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $_)) }
        $script:updateImage = Join-Path $script:updateTestRoot 'helper.exe'
        $script:policyImage = Join-Path $script:updateTestRoot 'policy.exe'
        $constants = Join-Path $PSScriptRoot '../host/LauncherConstants.cs'
        $compilerOutput = & $compiler /nologo /target:exe /define:PRODUCTION_POLICY ("/out:" + $script:policyImage) @refs @sources $constants 2>&1
        if ($LASTEXITCODE -ne 0) { throw ('Launcher policy compilation failed: ' + ($compilerOutput -join ' ')) }
        $script:previousImage = Join-Path $script:updateTestRoot 'old.exe'
        foreach ($output in @($script:previousImage, $script:updateImage)) {
            $symbol = if ($output -eq $script:previousImage) { '/define:OLD_BUILD' } else { '/define:NEW_BUILD' }
            $compilerOutput = & $compiler /nologo /target:exe $symbol ("/out:" + $output) @refs @sources 2>&1
            if ($LASTEXITCODE -ne 0) { throw ('Native updater compilation failed: ' + ($compilerOutput -join ' ')) }
        }
        $script:newHash = (Get-FileHash -LiteralPath $script:updateImage).Hash.ToLowerInvariant()
        $script:oldHash = (Get-FileHash -LiteralPath $script:previousImage).Hash.ToLowerInvariant()
        function New-TestManifest {
            return @{ schemaVersion = 1; product = 'DFL-PT-WEBUI Launcher'; version = '0.2.1'
                sha256 = $script:newHash; size = (Get-Item -LiteralPath $script:updateImage).Length
                sources = @(@{ provider = 'github'
                    url = 'https://github.com/LeoSasion/DFL-PT-WEBUI/releases/download/v0.2.1/fixture.exe' }) }
        }
        function Invoke-TestImage([string]$Image, [string]$Arguments, [string]$Settings, [string]$Mode, [string]$RequestHash) {
            $start = New-Object Diagnostics.ProcessStartInfo
            $start.FileName = $Image
            $start.WorkingDirectory = $Settings
            $start.Arguments = $Arguments
            $start.UseShellExecute = $false
            $start.CreateNoWindow = $true
            $start.RedirectStandardError = $true
            $start.EnvironmentVariables['DFL_UPDATE_TEST_SETTINGS'] = $Settings
            $start.EnvironmentVariables['DFL_UPDATE_TEST_MODE'] = $Mode
            $start.EnvironmentVariables['DFL_PT_UPDATE_REQUEST_SHA256'] = $RequestHash
            $process = [Diagnostics.Process]::Start($start)
            try {
                $stderr = $process.StandardError.ReadToEndAsync()
                if (-not $process.WaitForExit(15000)) { throw 'Isolated updater exceeded acceptance bound' }
                if ($process.ExitCode -ne 0 -and $Mode -eq 'success') { throw $stderr.GetAwaiter().GetResult() }
                return $process.ExitCode
            } finally { $process.Dispose() }
        }
        function Invoke-UpdateCase([string]$Mode) {
            $case = Join-Path $script:updateTestRoot $Mode
            $settings = Join-Path $case 'settings'
            $updates = Join-Path $settings 'updates'
            New-Item -ItemType Directory -Path $updates -Force | Out-Null
            $target = Join-Path $case 'launcher.exe'
            $helper = Join-Path $updates 'helper.exe'
            Copy-Item -LiteralPath $script:previousImage -Destination $target
            Copy-Item -LiteralPath $script:updateImage -Destination $helper
            $metadata = New-TestManifest
            $manifest = Join-Path $case 'candidate.json'
            [IO.File]::WriteAllText($manifest, ($metadata | ConvertTo-Json -Depth 5))
            if ($Mode -in @('success', 'failed-start', 'bad-receipt')) {
                $exitCode = Invoke-TestImage $target ('--begin "' + $helper + '" "' + $manifest + '"') $settings $Mode
                if ($exitCode -ne 0) { throw "Synthetic launcher failed to start helper ($exitCode)" }
            } else {
                if ($Mode -eq 'unsigned') { $metadata.version = '0.3.0' }
                if ($Mode -eq 'wrong-build') { $metadata.version = '0.2.2' }
                if ($Mode -eq 'source') { $metadata.sources[0].url = 'https://github.com/other/repo/releases/download/v1/other.exe' }
                if ($Mode -eq 'digest') { $metadata.sha256 = '0' * 64 }
                $request = Join-Path $updates 'apply-invalid.json'
                $details = @{ SchemaVersion = 2; ManifestJson = ($metadata | ConvertTo-Json -Depth 5)
                    TargetPath = $target; HelperPath = $helper; OldProcessId = 2147483647
                    ExpectedCurrentSha256 = $script:oldHash; ExpectedNewSha256 = $script:newHash
                    ExpectedNewSize = (Get-Item -LiteralPath $helper).Length }
                [IO.File]::WriteAllText($request, ($details | ConvertTo-Json))
                $hash = (Get-FileHash -LiteralPath $request).Hash
                if ($Mode -eq 'changed-request') { [IO.File]::AppendAllText($request, ' ') }
                $exitCode = Invoke-TestImage $helper ('--apply-update "' + $request + '"') $settings $Mode $hash
                $exitCode | Should Be 7
            }
            $result = Join-Path $settings 'result'
            $restarted = Join-Path $settings 'restarted'
            $timer = [Diagnostics.Stopwatch]::StartNew()
            while ($timer.ElapsedMilliseconds -lt 10000) {
                if ((Test-Path -LiteralPath $result) -and
                    ($Mode -ne 'success' -or -not (Test-Path -LiteralPath $helper)) -and
                    ($Mode -notin @('failed-start','bad-receipt') -or (Test-Path -LiteralPath $restarted))) { break }
                Start-Sleep -Milliseconds 50
            }
            $outcome = [IO.File]::ReadAllText($result)
            if ($Mode -eq 'success' -and $outcome -ne 'ok') { throw $outcome }
            return @{ result = $outcome; actual = (Get-FileHash -LiteralPath $target).Hash.ToLowerInvariant()
                started = (Test-Path -LiteralPath (Join-Path $settings 'started')); restarted = $restarted
                requestCount = @(Get-ChildItem -LiteralPath $updates -Filter 'apply-*.json').Count
                partialCount = @(Get-ChildItem -LiteralPath $case -Filter '*.tmp').Count
                backupCount = @(Get-ChildItem -LiteralPath $case -Filter '*.previous-*.exe').Count }
        }
        function Invoke-OfflineCheck([string]$Variant) {
            $manifest = New-TestManifest
            $inputFile = Join-Path $script:updateTestRoot ($Variant + '.json')
            $secondFile = $inputFile + '.part'
            [IO.File]::WriteAllText($inputFile, ($manifest | ConvertTo-Json -Depth 5))
            if ($Variant -like 'mirror-*') {
                switch ($Variant) {
                    'mirror-other' { $manifest.sources[0].provider = 'gitee'; $manifest.sources[0].url = $manifest.sources[0].url.Replace('github.com','gitee.com') }
                    'mirror-version' { $manifest.version = '0.2.0' }
                    'mirror-sha' { $manifest.sha256 = 'a' * 64 }
                    'mirror-size' { $manifest.size += 1 }
                    'mirror-unsigned' { $manifest.version = '0.3.0' }
                    'mirror-signature' { $manifest.signature = @{keyId='unknown'; value='invalid'} }
                }
                [IO.File]::WriteAllText($secondFile, ($manifest | ConvertTo-Json -Depth 5))
            }
            $arguments = '--offline ' + $Variant + ' "' + $inputFile + '" "' + $secondFile + '"'
            if ($Variant -eq 'mirror-offline') { $arguments = '--offline ' + $Variant + ' "' + $inputFile + '"' }
            return Invoke-TestImage $script:updateImage $arguments $script:updateTestRoot $Variant
        }
    }

    It 'skips checks and refuses replacement with the shipped launcher constants' {
        Invoke-TestImage $script:policyImage '--check-policy' $script:updateTestRoot 'policy' | Should Be 0
    }
    It 'replaces once and cleans backup only after the new process reports readiness' {
        $result = Invoke-UpdateCase 'success'
        $result.result | Should Be 'ok'
        $result.started | Should Be $true
        $result.actual | Should Be $script:newHash
        $result.requestCount | Should Be 0
        $result.partialCount | Should Be 0
        $result.backupCount | Should Be 0
        Test-Path -LiteralPath $result.restarted | Should Be $false
    }

    It 'restores and actually starts the exact old build after <Mode>' -TestCases @(
        @{Mode='failed-start'}, @{Mode='bad-receipt'}
    ) {
        param($Mode)
        $result = Invoke-UpdateCase $Mode
        $result.result | Should Not Be 'ok'
        $result.started | Should Be $true
        $result.actual | Should Be $script:oldHash
        [IO.File]::ReadAllText($result.restarted) | Should Be $script:oldHash
        $result.requestCount | Should Be 1
        $result.partialCount | Should Be 0
        $result.backupCount | Should Be 0
    }

    It 'revalidates the helper request before touching the old image for <Mode>' -TestCases @(
        @{Mode='unsigned'}, @{Mode='wrong-build'}, @{Mode='source'}, @{Mode='changed-request'}, @{Mode='digest'}
    ) {
        param($Mode)
        $result = Invoke-UpdateCase $Mode
        $result.started | Should Be $false
        $result.actual | Should Be $script:oldHash
        $result.requestCount | Should Be 1
        $result.backupCount | Should Be 0
        Test-Path -LiteralPath $result.restarted | Should Be $false
    }

    It 'rechecks cached image <Fault> before starting the helper' -TestCases @(
        @{Fault='hash'}, @{Fault='size'}
    ) {
        param($Fault)
        $settings = Join-Path $script:updateTestRoot ('cache-' + $Fault)
        $updates = Join-Path $settings 'updates'
        New-Item -ItemType Directory -Path $updates -Force | Out-Null
        $helper = Join-Path $updates 'helper.exe'
        $candidate = Join-Path $settings 'candidate.json'
        [IO.File]::WriteAllText($candidate, ((New-TestManifest) | ConvertTo-Json -Depth 5))
        $bytes = [IO.File]::ReadAllBytes($script:updateImage)
        $bytes[$bytes.Length - 1] = $bytes[$bytes.Length - 1] -bxor 1
        [IO.File]::WriteAllBytes($helper, $bytes)
        if ($Fault -eq 'size') { [IO.File]::AppendAllText($helper, 'changed') }
        $arguments = '--begin "' + $helper + '" "' + $candidate + '"'
        Invoke-TestImage $script:previousImage $arguments $settings $Fault | Should Be 9
        @(Get-ChildItem -LiteralPath $updates -Filter 'apply-*.json').Count | Should Be 0
        (Get-FileHash -LiteralPath $script:previousImage).Hash | Should Be $script:oldHash
    }

    It 'accepts verified local bytes or an available trusted mirror for <Variant>' -TestCases @(
        @{Variant='direct'}, @{Variant='chunked'}, @{Variant='cdn'}, @{Variant='mirror-other'}, @{Variant='mirror-offline'}
    ) {
        param($Variant)
        Invoke-OfflineCheck $Variant | Should Be 0
    }

    It 'rejects invalid bytes, redirects and conflicting mirrors for <Variant>' -TestCases @(
        @{Variant='truncated'}, @{Variant='oversized'}, @{Variant='wrong-digest'}, @{Variant='wrong-length'},
        @{Variant='bad-redirect'}, @{Variant='foreign-cdn'}, @{Variant='mirror-version'}, @{Variant='mirror-sha'},
        @{Variant='mirror-size'}, @{Variant='mirror-unsigned'}, @{Variant='mirror-signature'}
    ) {
        param($Variant)
        Invoke-OfflineCheck $Variant | Should Be 9
    }
}
