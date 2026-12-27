Describe "WebUI dependency validation with pnpm isolation" {
    BeforeAll {
        $repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
        $source = (Get-Content (Join-Path $repo 'launcher\host\WebUiDependencies.cs') -Raw -Encoding UTF8).Replace('namespace DflPtWebUi.Launcher', 'namespace DependencyProbeTests').Replace('internal static class', 'public static class').Replace('internal sealed class', 'public sealed class')
        Add-Type -TypeDefinition $source
        $script:probeNode = Join-Path $repo '_internal\node\bin\node.exe'
        if (-not (Test-Path $script:probeNode)) { $script:probeNode = (Get-Command node.exe -ErrorAction Stop).Source }
        $script:actualWebui = Join-Path $repo 'webui'
    }

    function Invoke-Probe([string]$Directory) {
        $start = New-Object Diagnostics.ProcessStartInfo
        $start.FileName = $script:probeNode
        $start.Arguments = '-e "' + [DependencyProbeTests.WebUiDependencies]::ProbeScript + '"'
        $start.WorkingDirectory = $Directory
        $start.UseShellExecute = $false
        $start.CreateNoWindow = $true
        $start.RedirectStandardOutput = $true
        $start.RedirectStandardError = $true
        $process = [Diagnostics.Process]::Start($start)
        try {
            $output = $process.StandardOutput.ReadToEnd()
            $errorText = $process.StandardError.ReadToEnd()
            $process.WaitForExit()
            return @{ Code = $process.ExitCode; Output = $output; Error = $errorText }
        } finally { $process.Dispose() }
    }

    function New-IsolatedDependencies([string]$Root) {
        $modules = Join-Path $Root 'webui\node_modules'
        foreach ($part in @('vite\bin', 'vite\node_modules\esbuild', 'node-pty', 'ws')) {
            New-Item -ItemType Directory -Path (Join-Path $modules $part) -Force | Out-Null
        }
        [IO.File]::WriteAllText((Join-Path $modules 'vite\package.json'), '{"name":"vite","main":"index.js"}')
        [IO.File]::WriteAllText((Join-Path $modules 'vite\bin\vite.js'), '')
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\package.json'), '{"main":"index.js"}')
        [IO.File]::WriteAllText((Join-Path $modules 'ws\package.json'), '{"main":"index.js"}')
        [IO.File]::WriteAllText((Join-Path $modules 'ws\index.js'), 'exports.WebSocketServer=class {};')
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\index.js'), @'
exports.spawn=(file,args)=>{
  if(file!==process.execPath || args[0]!=='-e') throw Error('unexpected child');
  let data,exit;
  return {onData(f){data=f},onExit(f){exit=f},write(s){
    if(s==='DFL_PING\r'){data('DFL_');data('PONG')}
    exit({exitCode:0});
  }};
};
'@)
        [IO.File]::WriteAllText((Join-Path $modules 'vite\node_modules\esbuild\index.js'), 'exports.transformSync=()=>({code:"ready"});')
        return $modules
    }

    It "accepts Vite-owned esbuild without a top-level esbuild or prebuild path" {
        $root = Join-Path $TestDrive 'isolated'
        $modules = New-IsolatedDependencies $root
        Test-Path (Join-Path $modules 'esbuild') | Should Be $false
        Test-Path (Join-Path $modules '@esbuild\win32-x64\esbuild.exe') | Should Be $false
        [DependencyProbeTests.WebUiDependencies]::EntryPointsPresent($root) | Should Be $true
        $result = Invoke-Probe (Join-Path $root 'webui')
        $result.Code | Should Be 0
        $result.Output | Should Match 'node-pty: OK'
        $result.Output | Should Match 'ws: OK'
        $result.Output | Should Match 'node-pty echo: OK'
        $result.Output | Should Match 'vite/esbuild: OK'
    }

    It "reports both module failures with their actual errors" {
        $root = Join-Path $TestDrive 'broken'
        $modules = New-IsolatedDependencies $root
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\index.js'), 'throw new Error("native ABI mismatch");')
        [IO.File]::WriteAllText((Join-Path $modules 'vite\node_modules\esbuild\index.js'), 'exports.transformSync=()=>{throw new Error("binary missing")};')
        $result = Invoke-Probe (Join-Path $root 'webui')
        $result.Code | Should Be 1
        $result.Error | Should Match 'node-pty: Error: native ABI mismatch'
        $result.Error | Should Match 'vite/esbuild: Error: binary missing'
    }

    It "loads the actual installed node-pty and runs Vite's esbuild" {
        $result = Invoke-Probe $script:actualWebui
        $result.Code | Should Be 0
        $result.Output | Should Match 'node-pty: OK'
        $result.Output | Should Match 'ws: OK'
        $result.Output | Should Match 'node-pty echo: OK'
        $result.Output | Should Match 'vite/esbuild: OK'
    }
    function Add-ProbeNode([string]$Root) {
        $bin = Join-Path $Root '_internal\node\bin'
        New-Item -ItemType Directory -Path $bin -Force | Out-Null
        Copy-Item -LiteralPath $script:probeNode -Destination (Join-Path $bin 'node.exe')
    }

    It "requires a local ws and checks the server export" {
        $root = Join-Path $TestDrive 'missing-ws'
        $modules = New-IsolatedDependencies $root
        Add-ProbeNode $root
        Rename-Item -LiteralPath (Join-Path $modules 'ws') -NewName 'ws-hidden'
        [DependencyProbeTests.WebUiDependencies]::EntryPointsPresent($root) | Should Be $false
        [DependencyProbeTests.WebUiDependencies]::Inspect($root, $null).Detail | Should Match 'ws'
        Rename-Item -LiteralPath (Join-Path $modules 'ws-hidden') -NewName 'ws'
        [IO.File]::WriteAllText((Join-Path $modules 'ws\index.js'), 'module.exports={};')
        $result = Invoke-Probe (Join-Path $root 'webui')
        $result.Code | Should Be 1
        $result.Error | Should Match 'WebSocketServer unavailable'
    }

    It "rejects native spawn failure and terminal input echo without a child response" {
        $root = Join-Path $TestDrive 'broken-pty'
        $modules = New-IsolatedDependencies $root
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\index.js'), 'exports.spawn=()=>{throw Error("ConPTY unavailable")}')
        $result = Invoke-Probe (Join-Path $root 'webui')
        $result.Code | Should Be 1
        $result.Error | Should Match 'ConPTY unavailable'
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\index.js'), 'exports.spawn=()=>({onData(f){f("DFL_PING")},onExit(f){this.exit=f},write(){this.exit({exitCode:0})}})')
        $result = Invoke-Probe (Join-Path $root 'webui')
        $result.Code | Should Be 1
        $result.Error | Should Match 'echo failed'
    }

    It "does not report a present but unloadable dependency as healthy" {
        $root = Join-Path $TestDrive '健康检查 broken'
        $modules = New-IsolatedDependencies $root
        Add-ProbeNode $root
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\index.js'), 'throw new Error("ABI mismatch");')
        [DependencyProbeTests.WebUiDependencies]::EntryPointsPresent($root) | Should Be $true
        $health = [DependencyProbeTests.WebUiDependencies]::Inspect($root, $null, 10000)
        $health.Ready | Should Be $false
        $health.Detail | Should Match 'ABI mismatch'
    }

    It "returns promptly when a dependency hangs during loading" {
        $root = Join-Path $TestDrive 'hung'
        $modules = New-IsolatedDependencies $root
        Add-ProbeNode $root
        [IO.File]::WriteAllText((Join-Path $modules 'node-pty\index.js'), 'while(true){}')
        $watch = [Diagnostics.Stopwatch]::StartNew()
        $health = [DependencyProbeTests.WebUiDependencies]::Inspect($root, $null, 500)
        $watch.Stop()
        $health.Ready | Should Be $false
        $health.Detail | Should Match '超时'
        $watch.ElapsedMilliseconds | Should BeLessThan 5000
    }

    It "accepts a healthy dependency tree in a path with spaces and Chinese characters" {
        $root = Join-Path $TestDrive '健康检查 ready'
        New-IsolatedDependencies $root | Out-Null
        Add-ProbeNode $root
        [DependencyProbeTests.WebUiDependencies]::Inspect($root, $null, 10000).Ready | Should Be $true
    }

}
