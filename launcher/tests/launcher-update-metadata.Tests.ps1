$ErrorActionPreference = "Stop"

$sourcePath = Join-Path $PSScriptRoot "..\host\LauncherUpdateMetadata.cs"
$channelPath = Join-Path $PSScriptRoot "..\update-channel.json"
$assemblyInfoPath = Join-Path $PSScriptRoot "..\host\AssemblyInfo.cs"

Describe "launcher self-update metadata" {
    BeforeAll {
        $source = Get-Content -LiteralPath $sourcePath -Raw -Encoding UTF8
        $source = $source.Replace("internal sealed class LauncherUpdateSource", "public sealed class LauncherUpdateSource")
        $source = $source.Replace("internal sealed class LauncherUpdateManifest", "public sealed class LauncherUpdateManifest")
        $source = $source.Replace("internal static class LauncherUpdatePolicy", "public static class LauncherUpdatePolicy")
        $source += [Environment]::NewLine + (Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\host\LauncherUpdateSignature.cs') -Raw -Encoding UTF8)
        $compiler = New-Object System.CodeDom.Compiler.CompilerParameters
        $compiler.GenerateInMemory = $true
        $compiler.ReferencedAssemblies.Add("System.Web.Extensions.dll") | Out-Null
        $compiler.ReferencedAssemblies.Add("System.dll") | Out-Null
        $compiler.ReferencedAssemblies.Add("System.Core.dll") | Out-Null
        $policy = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\update-signing-policy.json'))
        $compiler.CompilerOptions = '/resource:"' + $policy + '",DflPtWebUi.Launcher.UpdatePolicy'
        Add-Type -TypeDefinition $source -CompilerParameters $compiler
    }

    It "accepts a pinned dual-source HTTPS manifest" {
        $json = @'
{
  "schemaVersion": 1,
  "product": "DFL-PT-WEBUI Launcher",
  "version": "0.2.0",
  "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "size": 2419712,
  "sources": [
    { "provider": "github", "url": "https://github.com/LeoSasion/DFL-PT-WEBUI/releases/download/v0.2.0/launcher.exe" },
    { "provider": "gitee", "url": "https://gitee.com/LeoSasion/DFL-PT-WEBUI/releases/download/v0.2.0/launcher.exe" }
  ]
}
'@
        $manifest = [DflPtWebUi.Launcher.LauncherUpdateManifest]::Parse($json)
        $manifest.Version.ToString() | Should Be "0.2.0.0"
        $manifest.Size | Should Be 2419712
        $manifest.Sources.Count | Should Be 2
    }

    It "rejects HTTP, credentials, lookalike hosts, and custom ports" {
        [DflPtWebUi.Launcher.LauncherUpdatePolicy]::IsTrustedDownloadUri(
            [Uri]"http://github.com/example/file.exe") | Should Be $false
        [DflPtWebUi.Launcher.LauncherUpdatePolicy]::IsTrustedDownloadUri(
            [Uri]"https://user:secret@gitee.com/example/file.exe") | Should Be $false
        [DflPtWebUi.Launcher.LauncherUpdatePolicy]::IsTrustedDownloadUri(
            [Uri]"https://github.com.evil.example/file.exe") | Should Be $false
        [DflPtWebUi.Launcher.LauncherUpdatePolicy]::IsTrustedDownloadUri(
            [Uri]"https://gitee.com:8443/example/file.exe") | Should Be $false
    }

    It "rejects unpinned or implausibly sized updates" {
        $badHash = '{"schemaVersion":1,"version":"0.2.0","sha256":"abc","size":2419712,"sources":[{"provider":"github","url":"https://github.com/example/file.exe"}]}'
        { [DflPtWebUi.Launcher.LauncherUpdateManifest]::Parse($badHash) } | Should Throw

        $tooSmall = '{"schemaVersion":1,"version":"0.2.0","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":100,"sources":[{"provider":"github","url":"https://github.com/example/file.exe"}]}'
        { [DflPtWebUi.Launcher.LauncherUpdateManifest]::Parse($tooSmall) } | Should Throw
    }

    It "compares normalized launcher versions" {
        [DflPtWebUi.Launcher.LauncherUpdatePolicy]::IsNewer(
            [Version]"0.2.0",
            [Version]"0.1.0.0") | Should Be $true
        [DflPtWebUi.Launcher.LauncherUpdatePolicy]::IsNewer(
            [Version]"0.2.0",
            [Version]"0.2.0.0") | Should Be $false
    }

    It "uses independent PT manifest endpoints without enabling source auto-updates" {
        $channelJson = Get-Content -LiteralPath $channelPath -Raw -Encoding UTF8
        $channel = $channelJson | ConvertFrom-Json
        $channel.enabled | Should Be $true
        @($channel.sources).Count | Should Be 2
        foreach($url in $channel.sources){$url | Should Match '/LeoSasion/DFL-PT-WEBUI/'}
        { [DflPtWebUi.Launcher.LauncherUpdateManifest]::Parse($channelJson) } | Should Throw
    }
}
