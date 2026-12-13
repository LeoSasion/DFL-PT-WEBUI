[CmdletBinding()]
param([switch]$NoDownload)

Set-StrictMode -Version 2
$ErrorActionPreference = 'Stop'
$version = '2.7.0'
$name = "bouncycastle.cryptography.$version.nupkg"
$url = "https://api.nuget.org/v3-flatcontainer/bouncycastle.cryptography/$version/$name"
$vendor = Join-Path $PSScriptRoot 'vendor'
$package = Join-Path $vendor $name
$directory = Join-Path $vendor "bouncycastle\$version"
$packageHash = 'F091FFCCAB4D03993E660BACE277659A79DEE0972F54D7F1F4BD46D680966241'
$expected = @{
    'lib/net461/BouncyCastle.Cryptography.dll' = '4F96977E9C67334742C683410B3A361258219F0D3084A5E0BC10FBA96CF23A0D'
    'LICENSE.md' = 'BE0592A6C76F398356FBF252A4FB43476FB3CA3C45331428C2F4F22C499E8311'
}
function Assert-PinnedFile([string]$Path, [string]$Sha256) {
    $file = Get-Item -LiteralPath $Path -Force
    if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Sha256) {
        throw "Update verifier hash mismatch or invalid file: $Path"
    }
}
if (-not (Test-Path -LiteralPath $package -PathType Leaf)) {
    if ($NoDownload) { throw "Pinned update verifier missing. Prepare the launcher dependencies first: $name" }
    New-Item -ItemType Directory -Path $vendor -Force | Out-Null
    $temp = Join-Path $vendor ([Guid]::NewGuid().ToString('N') + '.download')
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $temp -TimeoutSec 120
        Assert-PinnedFile $temp $packageHash
        [IO.File]::Move($temp, $package)
    } finally {
        if (Test-Path -LiteralPath $temp -PathType Leaf) { Remove-Item -LiteralPath $temp -Force }
    }
}
Assert-PinnedFile $package $packageHash
Add-Type -AssemblyName System.IO.Compression.FileSystem
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$archive = [IO.Compression.ZipFile]::OpenRead($package)
try {
    foreach ($key in $expected.Keys) {
        $target = Join-Path $directory ([IO.Path]::GetFileName($key))
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            $temp = Join-Path $directory ([Guid]::NewGuid().ToString('N') + '.tmp')
            try {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry($key), $temp)
                Assert-PinnedFile $temp $expected[$key]
                [IO.File]::Move($temp, $target)
            } finally {
                if (Test-Path -LiteralPath $temp -PathType Leaf) { Remove-Item -LiteralPath $temp -Force }
            }
        }
        Assert-PinnedFile $target $expected[$key]
    }
} finally { $archive.Dispose() }
[PSCustomObject]@{
    Assembly = Join-Path $directory 'BouncyCastle.Cryptography.dll'
    License = Join-Path $directory 'LICENSE.md'
}
