$ErrorActionPreference = "Stop"

$sourcePath = Join-Path $PSScriptRoot "..\host\LauncherUpdateFileSystem.cs"

Describe "launcher self-update file replacement" {
    BeforeAll {
        $source = Get-Content -LiteralPath $sourcePath -Raw -Encoding UTF8
        $source = $source.Replace(
            "internal static class LauncherUpdateFileSystem",
            "public static class LauncherUpdateFileSystem")
        Add-Type -TypeDefinition $source
    }

    It "atomically publishes a verified replacement and can restore the backup" {
        $directory = Join-Path $TestDrive "replace"
        New-Item -ItemType Directory -Path $directory | Out-Null
        $target = Join-Path $directory "launcher.exe"
        $staging = Join-Path $directory "launcher.updating.tmp"
        $backup = Join-Path $directory "launcher.previous.exe"
        [IO.File]::WriteAllText($target, "old-launcher")
        [IO.File]::WriteAllText($staging, "new-launcher")
        $oldHash = [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::ComputeFileSha256($target)
        $newHash = [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::ComputeFileSha256($staging)

        [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::ReplaceWithBackup(
            $staging, $target, $backup, $oldHash, $newHash, (Get-Item -LiteralPath $staging).Length)

        [IO.File]::ReadAllText($target) | Should Be "new-launcher"
        [IO.File]::ReadAllText($backup) | Should Be "old-launcher"
        Test-Path -LiteralPath $staging | Should Be $false

        [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::RestoreBackup($target, $backup, $oldHash, $newHash)
        [IO.File]::ReadAllText($target) | Should Be "old-launcher"
        Test-Path -LiteralPath $backup | Should Be $false
    }

    It "refuses to replace a target whose hash changed" {
        $directory = Join-Path $TestDrive "changed"
        New-Item -ItemType Directory -Path $directory | Out-Null
        $target = Join-Path $directory "launcher.exe"
        $staging = Join-Path $directory "launcher.updating.tmp"
        $backup = Join-Path $directory "launcher.previous.exe"
        [IO.File]::WriteAllText($target, "changed-launcher")
        [IO.File]::WriteAllText($staging, "new-launcher")
        $newHash = [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::ComputeFileSha256($staging)

        { [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::ReplaceWithBackup(
            $staging, $target, $backup,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            $newHash, (Get-Item -LiteralPath $staging).Length) } | Should Throw

        [IO.File]::ReadAllText($target) | Should Be "changed-launcher"
        [IO.File]::ReadAllText($staging) | Should Be "new-launcher"
        Test-Path -LiteralPath $backup | Should Be $false
    }

    It "refuses to overwrite or lose files when <Fault> changes" -TestCases @(
        @{Fault='staged-hash'}, @{Fault='staged-length'}, @{Fault='backup-exists'}, @{Fault='target-locked'}
    ) {
        param($Fault)
        $directory = Join-Path $TestDrive $Fault
        New-Item -ItemType Directory -Path $directory | Out-Null
        $target = Join-Path $directory "launcher.exe"
        $staging = Join-Path $directory "launcher.updating.tmp"
        $backup = Join-Path $directory "launcher.previous.exe"
        [IO.File]::WriteAllText($target, "old-launcher")
        [IO.File]::WriteAllText($staging, "new-launcher")
        $oldHash = (Get-FileHash -LiteralPath $target).Hash
        $newHash = (Get-FileHash -LiteralPath $staging).Hash
        $length = (Get-Item -LiteralPath $staging).Length
        $guard = $null
        switch ($Fault) {
            'staged-hash' { [IO.File]::WriteAllText($staging, "bad-launcher") }
            'staged-length' { $length += 1 }
            'backup-exists' { [IO.File]::WriteAllText($backup, "unrelated") }
            'target-locked' { $guard = [IO.File]::OpenRead($target) }
        }
        try {
            { [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::ReplaceWithBackup(
                $staging, $target, $backup, $oldHash, $newHash, $length) } | Should Throw
        } finally { if ($guard) { $guard.Dispose() } }
        [IO.File]::ReadAllText($target) | Should Be "old-launcher"
        Test-Path -LiteralPath $staging | Should Be $true
        if ($Fault -eq 'backup-exists') { [IO.File]::ReadAllText($backup) | Should Be 'unrelated' }
        else { Test-Path -LiteralPath $backup | Should Be $false }
    }

    It "retains both files if the <Side> changes before rollback" -TestCases @(
        @{Side='target'}, @{Side='backup'}
    ) {
        param($Side)
        $directory = Join-Path $TestDrive ('rollback-' + $Side)
        New-Item -ItemType Directory -Path $directory | Out-Null
        $target = Join-Path $directory "launcher.exe"
        $backup = Join-Path $directory "launcher.previous.exe"
        [IO.File]::WriteAllText($target, "new-launcher")
        [IO.File]::WriteAllText($backup, "old-launcher")
        $oldHash = (Get-FileHash -LiteralPath $backup).Hash
        $newHash = (Get-FileHash -LiteralPath $target).Hash
        if ($Side -eq 'target') { [IO.File]::WriteAllText($target, "external") }
        else { [IO.File]::WriteAllText($backup, "external") }
        $expectedTarget = [IO.File]::ReadAllText($target)
        $expectedBackup = [IO.File]::ReadAllText($backup)
        { [DflPtWebUi.Launcher.LauncherUpdateFileSystem]::RestoreBackup(
            $target, $backup, $oldHash, $newHash) } | Should Throw
        [IO.File]::ReadAllText($target) | Should Be $expectedTarget
        [IO.File]::ReadAllText($backup) | Should Be $expectedBackup
    }
}
