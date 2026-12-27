"""Offline Windows source installer acceptance. No release, runtime or live project writes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / '_internal/node/bin/node.exe'
# Keep an actual pre-workstation baseline. The current pin advances at release
# and will itself contain the files the rollback test expects to be removed.
BASELINE = '86bec04ee55f45f73332465f12266584d42e8c5e'
SCOPE = ['_internal/DeepFaceLab', '_internal/setenv.bat', 'launcher', 'legacy-cli', 'tools',
         'release', 'docs', 'webui', '.github', ':(top,glob)*']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(condition, description):
    if not condition:
        raise RuntimeError(description)


TUTORIAL = 'docs/tutorials/me-e2e-20261212/'
# The installer receipt is generated *after* this test and stays outside its archive.
BENCHMARKS = {'docs/evidence/recovery-' + name for name in (
    'browser.json', 'delivery.json', 'frames.json', 'roles.json', 'qa.json', 'summary.csv')}
BENCHMARKS.update(f'docs/evidence/{run}-20261226.{ext}' for run in ('latency', 'pipeline') for ext in ('json', 'csv'))


def tutorial_images(root):
    guide = (root / TUTORIAL / 'README.md').read_text('utf-8')
    names = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', guide)
    check(names, 'Tutorial contains no images')
    for name in names:
        check(re.fullmatch(r'images/[a-zA-Z0-9_.-]+\.png', name), 'Unexpected tutorial image ' + name)
        image = root / TUTORIAL / name
        check(image.resolve() == image and image.is_file(), 'Missing or redirected tutorial image ' + name)
        with image.open('rb') as source:
            check(source.read(8) == b'\x89PNG\r\n\x1a\n', 'Invalid PNG ' + name)
    return [TUTORIAL + name for name in names]


def candidate(directory):
    # This scratch copy lets the production inventory writer see additions
    # without altering the developer's working tree, index, or release pin.
    stage = directory / 'tree'
    stage.mkdir()
    listing = subprocess.check_output(['git', 'ls-files', '-coz', '--exclude-standard', '--', *SCOPE], cwd=ROOT)
    clips = dict(re.findall(r'"([^"]+\.mp4)"\s*:\s*"([a-f0-9]{64})"',
                            (ROOT / 'webui/server/practice-project.mjs').read_text('utf-8')))
    check(set(clips) == {'src-demo.mp4', 'dst-demo.mp4', 'result.mp4', 'result_mask.mp4'}, 'Unexpected practice set')
    images = set(tutorial_images(ROOT))
    selected = []
    for name in sorted(set(listing.decode().split('\0')) - {''}):
        if name.startswith('docs/') and not name.endswith('.md') and name not in images | BENCHMARKS:
            if not name.startswith('docs/tutorials/me-e2e-20261212/media/') or Path(name).name not in clips:
                continue
        if '/.openai/' in name:
            continue
        check(not re.search(r'(^|/)(\.runtime|\.env[^/]*|node_modules|workspace[s]?)(/|$)|'
                            r'\.(?:pt|pth|onnx|npy|safetensors|exe|dll|zip)$', name, re.I), name)
        source = ROOT / name
        check(source.resolve() == source, 'Redirected source ' + name)
        if not source.is_file():
            continue
        if name.endswith('.mp4'):
            check(digest(source) == clips.pop(source.name), name)
        target = stage / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
        selected.append(name)
    check(not clips, 'Missing practice clips')
    check(images.issubset(selected), 'Missing tutorial images in candidate')
    check(BENCHMARKS.issubset(selected), 'Missing recovery measurements in candidate')
    subprocess.run(['git', 'init', '--quiet'], cwd=stage, check=True)
    subprocess.run([NODE, 'tools/release-snapshot.mjs', 'write'], cwd=stage, check=True)
    # A local, content-derived test ID for the installer's archive-root
    # contract. Never write this to the checkout or claim it as a Git commit.
    identity = hashlib.sha256(json.dumps([(name, digest(stage / name)) for name in selected]).encode()).hexdigest()[:40]
    archive = directory / 'candidate.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as package:
        for name in selected:
            package.write(stage / name, f'DFL-PT-WEBUI-{identity}/{name}')
    return pin(archive, identity, upgrade_from=[BASELINE])


def pin(archive, identity, *, upgrade_from=None):
    with zipfile.ZipFile(archive) as package:
        prefix = 'DFL-PT-WEBUI-' + identity
        version = json.loads(package.read(prefix + '/release/version.json'))['version']
        info = dict(schemaVersion=1, product='DFL-PT-WEBUI', applicationVersion=version,
                    sourceCommit=identity, archiveSha256=digest(archive), archiveRoot=prefix)
        if upgrade_from:
            # Only this temporary candidate is authorized to replace the test baseline.
            info['upgradeFrom'] = upgrade_from
        archive.with_suffix('.json').write_text(json.dumps(info))
        return info


def verify(root, archive):
    info = json.loads(archive.with_suffix('.json').read_bytes())
    receipt = json.loads((root / 'release/installation.json').read_bytes())
    check(receipt['archiveSha256'] == info['archiveSha256'] and receipt['sourceCommit'] == info['sourceCommit']
          and receipt['manifestSha256'] == digest(root / 'release/source-files.json'), 'Installation identity')
    with zipfile.ZipFile(archive) as package:
        for entry in package.infolist():
            if entry.is_dir():
                continue
            name = entry.filename.split('/', 1)[1]
            check((root / name).read_bytes() == package.read(entry), name)
        return len(package.infolist())


def invoke(root, archive, action, *, failure=False):
    install = action == 'install'
    script = ROOT / 'launcher' / ('install-project.ps1' if install else 'upgrade-project.ps1')
    args = ['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
            '-File', script, '-ProjectRoot', root, '-SourcePinPath', archive.with_suffix('.json'),
            '-SourceArchivePath', archive, *(['-NoNetwork'] if install else ['-Action', action])]
    print(root.name, archive.name, action, flush=True)
    result = subprocess.run(args, cwd=root.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
    with (root.parent / (root.name + '.log')).open('ab') as log:
        log.write(result.stdout)
    check((result.returncode != 0) == failure, result.stdout.decode('utf8', 'replace'))
    return result.stdout


def run():
    directory = Path(tempfile.mkdtemp(prefix='dfl-qa-')).resolve()
    print(directory, flush=True)
    old, new = directory / 'old.zip', directory / 'candidate.zip'
    baseline = BASELINE
    subprocess.run(['git', 'archive', '--format=zip', '--prefix=DFL-PT-WEBUI-' + baseline + '/',
                    '-o', old, baseline, '--', *SCOPE], cwd=ROOT, check=True)
    report = {'scope': 'offline source only, local archive hashes, simulated dependency and build sentinels',
              'previous': pin(old, baseline), 'candidate': candidate(directory)}

    def validate_tutorial(root):
        references = tutorial_images(root)
        return dict(references=len(references), screenshots=len(set(references)))

    def clean():
        root = directory / '全新 安装'
        invoke(root, new, 'install')
        files = verify(root, new)
        results = dict(files=files, tutorial=validate_tutorial(root))
        if '--browser' in sys.argv:
            env = dict(os.environ, DFL_CANDIDATE_TOOLS=str(ROOT),
                       DFLSN_TEST_PYTHON=str(ROOT / '.venv/Scripts/python.exe'))
            for case in ('practice', 'delivery-recovery'):
                run_case = [NODE, 'webui/tests/run-isolated.mjs', '--' + case, '--build', '--no-guide']
                output = subprocess.run(run_case, cwd=root, env=env, timeout=750, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT)
                (directory / (case + '.log')).write_bytes(output.stdout)
                check(output.returncode == 0, output.stdout.decode('utf8', 'replace')[-2500:])
                results[case] = 'passed'
        return results

    def upgrade(rollback):
        root = directory / ('rollback' if rollback else 'upgrade')
        invoke(root, old, 'install')
        verify(root, old)
        sentinels = ['workspace/qa.txt', 'workspaces/sample/qa.txt', '_internal/config.txt', 'webui/.env.local']
        frontend = ['webui/dist/client/index.html', 'webui/node_modules/qa.txt']
        for name in sentinels + frontend:
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text('original ' + name)
        if rollback:
            bad = directory / 'wrong.zip'
            bad.write_bytes(b'invalid')
            shutil.copyfile(new.with_suffix('.json'), bad.with_suffix('.json'))
            check(b'SHA-256' in invoke(root, bad, 'apply', failure=True), 'Expected digest rejection')
            verify(root, old)
        invoke(root, new, 'apply')
        verify(root, new)
        if rollback:
            # Exercise the host's rollback branch after a failed build.
            (root / frontend[0]).write_text('partial build')
            invoke(root, new, 'rollback')
            check(not (root / 'webui/server/practice-project.mjs').exists(), 'New source left behind')
            sentinels.extend(frontend)
        else:
            invoke(root, new, 'complete')
            invoke(root, new, 'apply', failure=True)
            invoke(root, old, 'apply', failure=True)
            check(not (root / '.launcher-install/upgrade-current').exists(), 'Rejected upgrade left a transaction')
        for name in sentinels:
            check((root / name).read_text() == 'original ' + name, name)
        state = json.loads((root / '.launcher-install/upgrade-last.json').read_bytes())
        check(state['status'] == ('rolled-back' if rollback else 'complete'), 'Unexpected final state')
        check((root / '.launcher-install' / state['history'] / 'journal.json').is_file(), 'Missing history')
        verify(root, old if rollback else new)
        if not rollback:
            state['tutorial'] = validate_tutorial(root)
        return state

    with ThreadPoolExecutor(max_workers=3) as workers:
        results = {'cleanInstall': workers.submit(clean), 'upgrade': workers.submit(upgrade, False),
                   'digestRejectionAndRollback': workers.submit(upgrade, True)}
        for name, task in results.items():
            report[name] = task.result()
            (directory / 'acceptance.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    run()
