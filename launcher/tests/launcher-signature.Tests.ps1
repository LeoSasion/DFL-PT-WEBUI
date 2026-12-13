$ErrorActionPreference = 'Stop'
Describe 'Ed25519 interop between project Node and the Windows host' {
    BeforeAll {
        $launcher = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
        $node = Join-Path $launcher '..\_internal\node\bin\node.exe'
        $compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
        $library = & (Join-Path $launcher 'prepare-update-verifier.ps1') -NoDownload
        $script:vectors = Join-Path $TestDrive 'vectors'
        New-Item -ItemType Directory -Path $script:vectors | Out-Null
        & $node (Join-Path $PSScriptRoot 'launcher-signature-vectors.mjs') $script:vectors
        if ($LASTEXITCODE -ne 0) { throw 'Node signing vectors failed' }
        $script:verifier = Join-Path $TestDrive 'verify.exe'
        $inputs = @((Join-Path $PSScriptRoot 'launcher-signature.Harness.cs'),
                    (Join-Path $launcher 'host\LauncherUpdateMetadata.cs'),
                    (Join-Path $launcher 'host\LauncherUpdateSignature.cs'))
        $messages = & $compiler /nologo /target:exe /langversion:5 /r:System.Web.Extensions.dll ("/out:" + $script:verifier) @inputs ("/resource:" + (Join-Path $script:vectors 'policy.json') + ',DflPtWebUi.Launcher.UpdatePolicy') ("/resource:" + $library.Assembly + ',DflPtWebUi.Launcher.Ed25519')
        if ($LASTEXITCODE -ne 0) { throw ($messages -join ' ') }
    }
    It 'accepts canonical signed metadata, signed legacy and unsigned history below threshold' {
        foreach ($name in @('signed', 'signedLegacy')) {
            & $script:verifier (Join-Path $script:vectors ($name + '.json')) 'verbose' | Should Be 'trusted'
        }
        & $script:verifier (Join-Path $script:vectors 'legacy.json') | Should Be 'legacy'
    }
    It 'rejects missing signatures, unknown keys, wrong keys, altered bytes and metadata' {
        foreach ($name in @('missing','altered','substituted','unknownField','wrongKey','unknownKey','badEncoding',
                            'wrongAlgorithm','badLegacySignature','fourthVersion','numericString','badSource','pathAlias')) {
            $actual = & $script:verifier (Join-Path $script:vectors ($name + '.json'))
            $actual | Should Be 'rejected'
            $LASTEXITCODE | Should Be 0
        }
    }
}
