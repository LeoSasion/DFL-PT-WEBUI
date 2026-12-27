"""Real processes with project state exclusively below pytest's tmp_path."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / '_internal' / 'DeepFaceLab'
sys.path.insert(0, str(BACKEND))
from core import faceset_transaction as tx
from DFLIMG import DFLIMG
from mainscripts import Util


def fixture(root, side='src'):
    folder = root / ('data_' + side) / 'aligned'
    folder.mkdir(parents=True)
    path = folder / 'test.jpg'
    path.write_bytes(cv2.imencode('.jpg', np.zeros((64, 64, 3), np.uint8))[1].tobytes())
    image = DFLIMG.load(path)
    image.set_face_type('whole_face')
    image.set_landmarks(np.arange(136, dtype=np.float32).reshape(68, 2) / 4)
    image.save()
    return folder


def rename(folder):
    return tx.execute_plan(folder, [dict(source='test.jpg', target='new.jpg')], operation='sort')


@pytest.mark.parametrize('kind', ['edit', 'quarantine', 'restore', 'role', 'broken-role'])
def test_pending_state_blocks_writes_and_recovery(tmp_path, kind):
    folder = fixture(tmp_path)
    receipt = rename(folder)['receipt_path']
    state = tmp_path / '.webui'
    if kind.endswith('role'):
        token = '20261212093000-1234567890'
        manifest = state / 'role-assignments' / token / 'manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{' if kind == 'broken-role' else json.dumps(
            dict(token=token, state='recovery-required', targetSide='src')))
    else:
        (state / f'{kind}-intent-src.json').write_bytes(b'{}')
    assert tx.recover_transaction(receipt, dry_run=True)['conflicts']
    with pytest.raises(tx.TransactionConflict):
        tx.recover_transaction(receipt)
    with pytest.raises(tx.TransactionConflict):
        tx.execute_plan(folder, [dict(source='new.jpg', target='test.jpg')], operation='sort')
    assert (folder / 'new.jpg').exists()
    for write in (Util.add_landmarks_debug_images, Util.export_faceset_mask):
        with pytest.raises(tx.TransactionConflict):
            write(folder)
    if kind != 'broken-role':
        assert rename(fixture(tmp_path, 'dst'))['state'] == 'committed'


def test_abrupt_cli_exit_blocks_side_until_recovery(tmp_path):
    folder = fixture(tmp_path)
    person = folder / 'person'
    person.mkdir()
    (person / 'x.jpg').write_bytes(b'original')
    crash = """
import sys,os
sys.path.insert(0,sys.argv[1])
from core import faceset_transaction as tx
publish=tx._exclusive_publish
def stop(source,target):
    if target.name=='y.jpg': os._exit(77)
    publish(source,target)
tx._exclusive_publish=stop
tx.execute_plan(sys.argv[2],[dict(source='x.jpg',target='y.jpg')],operation='recover-filenames')
"""
    assert subprocess.run([sys.executable, '-I', '-B', '-c', crash, BACKEND, person],
                          cwd=tmp_path, timeout=20).returncode == 77
    receipt = next((folder / 'person_history').glob('faceset-*/receipt.json'))
    def cli(directory, *args):
        return subprocess.run([sys.executable, '-B', BACKEND / 'main.py', 'util', '--input-dir',
                               directory, *args], cwd=tmp_path, capture_output=True, timeout=30)
    blocked = cli(folder, '--save-faceset-metadata')
    assert blocked.returncode and b'mutation lock' in blocked.stderr, blocked
    assert not (folder / 'meta.dat').exists()
    assert cli(person, '--recover-receipt', receipt).returncode == 0
    assert (person / 'x.jpg').read_bytes() == b'original'
    assert cli(folder, '--save-faceset-metadata').returncode == 0
    assert (folder / 'meta.dat').is_file()


@pytest.mark.skipif(os.name != 'nt', reason='project-local Windows Node and Python')
def test_real_web_occupancy_allows_only_registered_worker(tmp_path):
    project = tmp_path / 'workspace'
    folder = fixture(project)
    (project / '.webui').mkdir()
    for name in ['server', 'shared']:
        shutil.copytree(ROOT / 'webui' / name, tmp_path / 'webui' / name)
    script = """
import { saveOccupancy } from './webui/server/job-occupancy.mjs';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { promisify } from 'node:util';
import { execFile } from 'node:child_process';
const [python,backend,folder,evidence] = process.argv.slice(2);
const probe = async pids => JSON.parse((await promisify(execFile)(python,
    ['-I','-B','-S',evidence,...pids.map(String)])).stdout);
const job={id:'job-12345',createdAt:new Date().toISOString(),commandId:'src.metadata_save',
    identities:{},workspaceAccess:[{path:'data_src/aligned',mode:'write'}],state:'starting'};
const args=['-B',backend,'util','--input-dir',folder,'--save-faceset-metadata'];
const run=()=>spawn(python,args,{env:{...process.env,DFL_WEB_JOB_ID:job.id},stdio:'inherit'});
await saveOccupancy(job,probe);
const child=run(),done=once(child,'exit');
job.pid=child.pid;job.state='running';
await saveOccupancy(job,probe);
if ((await done)[0]!==0) throw Error('Registered worker failed');
if ((await once(run(),'exit'))[0]===0) throw Error('Impersonation succeeded');
"""
    runner = tmp_path / 'guard.mjs'
    runner.write_text(script)
    result = subprocess.run([ROOT / '_internal/node/bin/node.exe', runner, sys.executable,
                             BACKEND / 'main.py', folder, ROOT / 'webui/python/job_process_evidence.py'],
                            cwd=tmp_path, capture_output=True, timeout=45)
    assert result.returncode == 0 and b'WebUI job occupies' in result.stderr, result.stderr
    assert (folder / 'meta.dat').exists()
    with pytest.raises(tx.TransactionConflict, match='occupies'):
        rename(folder)


@pytest.mark.skipif(os.name != 'nt', reason='real Windows PowerShell and cmd.exe')
def test_menu_rejects_changed_project_then_accepts_fresh_selection(tmp_path):
    root = tmp_path / 'test project'
    for folder in ['workspaces/a', 'workspaces/b', 'webui/.runtime', '.venv/Scripts']:
        (root / folder).mkdir(parents=True)
    for path in ['legacy-cli/menu.ps1', 'launcher/resolve-active-project.py', '_internal/setenv.bat']:
        (root / path).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / path, root / path)
    shutil.copyfile(sys.executable, root / '.venv/Scripts/python.exe')
    shutil.copyfile(Path(sys.prefix) / 'pyvenv.cfg', root / '.venv/pyvenv.cfg')
    (root / 'legacy-cli/commands.json').write_text('[{"file":"test.bat","category":1,"title":"test"}]')
    (root / 'legacy-cli/test.bat').write_text(
        '@echo off\ncall "%~dp0..\\_internal\\setenv.bat"\nif errorlevel 1 exit /b 2\n'
        'echo %DFL_ACTIVE_PROJECT_ID%>>ran.txt\n')
    for filename, active in [('projects.json', 'a'), ('next.json', 'b')]:
        (root / 'webui/.runtime' / filename).write_text(json.dumps(
            dict(activeId=active, projects=[dict(id='a'), dict(id='b')])))
    driver = """
$global:step = 0
function Read-Host($prompt) {
    $global:step++
    if ($global:step -eq 2) { Copy-Item webui/.runtime/next.json webui/.runtime/projects.json -Force }
    if ($global:step -ge 5) { return 'q' }
    return '1'
}
& ./legacy-cli/menu.ps1
"""
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', driver],
                            cwd=root, capture_output=True, timeout=25)
    assert b'Active project changed' in result.stderr and result.returncode == 0, result
    assert (root / 'ran.txt').read_text().splitlines() == ['b']
