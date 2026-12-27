"""Exercise the isolated candidate's managed host without Main, WebView or an installer."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROBE = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
$root = [IO.Path]::GetFullPath((Join-Path $PWD '迁移 项目'))
$assembly = [Reflection.Assembly]::LoadFrom((Join-Path $PWD 'DFL-PT-WEBUI.Launcher.exe'))
function Get-HostClass([string]$Name) { $assembly.GetType("DflPtWebUi.Launcher.$Name", $true) }
$payload = (Get-HostClass 'PayloadRuntime')::Prepare()
if ($payload.Root -ne (Join-Path $env:DFL_PT_LAUNCHER_DATA_DIR ('payload-'+$env:DFL_TEST_BUILD))) { throw 'Payload escaped the isolated profile' }
$settings = [Activator]::CreateInstance((Get-HostClass 'SettingsStore'))
if ($settings.Current.ProjectRoot -ne $root) { throw 'Settings selected an unexpected project' }
$logs = [Activator]::CreateInstance((Get-HostClass 'LogBuffer'))
$controller = [Activator]::CreateInstance((Get-HostClass 'HostController'),[object[]]@($settings,$logs))
try {
    $bridgeType = Get-HostClass 'RpcBridge'
    $trusted = $bridgeType.GetMethod('IsTrustedMessageSource',[Reflection.BindingFlags]'Static,NonPublic')
    if (-not $trusted.Invoke($null,@('https://launcher.local/')) -or $trusted.Invoke($null,@('https://other.invalid/'))) { throw 'RPC origin policy failed' }
    # No WebView is created. Dispatch only the two read-only methods.
    $bridge = [Runtime.Serialization.FormatterServices]::GetUninitializedObject($bridgeType)
    $bridgeType.GetField('controller',[Reflection.BindingFlags]'NonPublic,Instance').SetValue($bridge,$controller)
    $dispatch = $bridgeType.GetMethod('DispatchAsync',[Reflection.BindingFlags]'NonPublic,Instance')
    $params = [System.Collections.Generic.Dictionary[string,object]]::new()
    foreach ($method in @('inspectEnvironment','getState')) {
        $state = $dispatch.Invoke($bridge,@($method,$params)).GetAwaiter().GetResult()
        if (-not $state['relocationPending'] -or $state['projectDir'] -ne $root) { throw 'Missing relocation warning' }
    }
    [IO.File]::WriteAllText((Join-Path $root '.launcher-install/upgrade-last.json'),$env:DFL_TEST_POINTER)
    $state = $dispatch.Invoke($bridge,@('inspectEnvironment',$params)).GetAwaiter().GetResult()
    if ($state['upgradeStatus'] -ne 'completed' -or !$state['upgradeCanFinish'] -or $state['upgradeCanRollback']) { throw 'Final upgrade recovery not offered' }
    Write-Output 'HOST_PROBE_OK'
} finally { $controller.Dispose() }
"""


def run():
    check = runpy.run_path(str(ROOT / "tools/package-launcher.py"))
    exe = ROOT / "launcher/bin/workstation-upgrade/DFL-PT-WEBUI.Launcher.exe"
    check["verify_pe"](exe)
    info, verifier = check["verify_update_resources"](ROOT, check["inspect_assembly"](exe))
    version = json.loads((ROOT / "release/version.json").read_text("utf-8-sig"))["launcherVersion"]
    build, entries = check["verify_payload"](info, check["payload_sources"](ROOT), version)
    sources = check["verify_build_receipt"](ROOT, exe, build)
    with tempfile.TemporaryDirectory(prefix="pt-host-") as temp:
        folder = Path(temp).resolve()
        copied = Path(shutil.copy2(exe, folder))
        if check["digest_file"](copied) != check["digest_file"](exe):
            raise RuntimeError("Unexpected candidate copy")
        profile = folder / "profile"
        root = folder / "迁移 项目"
        profile.mkdir()
        (profile / "settings.json").write_text(json.dumps({"ProjectRoot": str(root)}), "utf8")
        pointer = dict(schemaVersion=1, product="DFL-PT-WEBUI", status="completing", history="upgrade-backup-" + "1"*32)
        journal = dict(schemaVersion=1, product=pointer["product"], status="completed", sourceCommit="1"*40,
                       dependenciesMoved=True, files=[dict(path="README.md", existed=False, newSha256="a"*64)])
        files = {
            "webui/package.json": "{}",
            "webui/scripts/local-manager.mjs": "// placeholder",
            "_internal/DeepFaceLab/me.py": "",
            "_internal/DeepFaceLab/me_backend/engine.py": "",
            "_internal/DeepFaceLab/me_backend/network.py": "",
            "release/version.json": json.dumps(dict(schemaVersion=1, product=pointer["product"], version="0.1.7-preview")),
            ".venv/Scripts/python.exe": "do not execute",
            "_internal/python_base/python.exe": "do not execute",
            ".venv/pyvenv.cfg": "home = ../_internal/python_base\n",
            "webui/.runtime/projects.json": "{damaged",
            ".launcher-install/" + pointer["history"] + "/journal.json": json.dumps(journal),
        }
        for relative, text in files.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode("utf8"))
        probe = folder / "probe.ps1"
        probe.write_text(PROBE, encoding="utf-8-sig")
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                 "-File", str(probe)], cwd=folder, timeout=60, check=True, stdout=subprocess.PIPE,
                                creationflags=subprocess.CREATE_NO_WINDOW,
                                env=dict(os.environ, DFL_PT_LAUNCHER_DATA_DIR=str(profile),
                                         DFL_TEST_BUILD=build, DFL_TEST_POINTER=json.dumps(pointer)))
        if b"HOST_PROBE_OK" not in result.stdout:
            raise RuntimeError("The embedded host did not finish its checks")
        if (root / "workspace").exists() or (root / "workspaces").exists():
            raise RuntimeError("State probes created an unexpected project")
        for name, expected in files.items():
            if (root / name).read_bytes() != expected.encode("utf8"):
                raise RuntimeError("Unexpected file change: " + name)
        print(json.dumps(dict(build=build, payload=len(entries), trust=len(verifier), sources=len(sources),
                              reads=["inspectEnvironment", "getState", "upgradeStatus"], unchanged=True)))


if __name__ == "__main__":
    run()
