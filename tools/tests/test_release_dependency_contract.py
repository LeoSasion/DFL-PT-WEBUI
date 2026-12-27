import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('release_dependency_contract', ROOT / 'tools/build-release.py')
RELEASE = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = RELEASE
spec.loader.exec_module(RELEASE)


def test_runtime_cannot_alias_private_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(RELEASE, 'REPO', tmp_path.resolve())
    private = tmp_path / 'WorkSpaces' / 'fixture'
    private.mkdir(parents=True)
    (private / 'synthetic.txt').write_bytes(b'private fixture')
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    link = runtime / 'alias'
    if sys.platform == 'win32':
        import _winapi
        _winapi.CreateJunction(str(private), str(link))
    else:
        link.symlink_to(private, target_is_directory=True)
    plan = RELEASE.Plan('portable', {'runtimeExclude': [], 'portableExclude': []}, 'local', 'bundled')
    try:
        with pytest.raises(RELEASE.ReleaseError, match='[Pp]rivate'):
            plan.tree('runtime')
        with pytest.raises(RELEASE.ReleaseError, match='[Pp]rivate'):
            plan.file('runtime/alias/synthetic.txt')
        entry = RELEASE.Entry('runtime/file', 15, 'runtime', source=link / 'synthetic.txt')
        with pytest.raises(RELEASE.ReleaseError, match='[Pp]rivate'):
            with entry.content():
                pass
        assert not plan.entries
    finally:
        if sys.platform == 'win32':
            link.rmdir()
        else:
            link.unlink()
    assert (private / 'synthetic.txt').read_bytes() == b'private fixture'


def test_checksums_cover_selected_archive_and_sidecars(tmp_path):
    names = ['test.archive.json', 'test.manifest.json', 'test.zip.part001',
             'test.zip.part002', 'restore-release.ps1', 'XSeg_256.pth']
    lines = []
    for name in names:
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        lines.append(hashlib.sha256(data).hexdigest() + '  ' + name + '\n')
    sums = tmp_path / 'SHA256SUMS'
    sums.write_text(''.join(lines), encoding='utf8')
    RELEASE.verify_sums(sums, set(names))
    for omitted in lines:
        sums.write_text(''.join(line for line in lines if line != omitted), encoding='utf8')
        with pytest.raises(RELEASE.ReleaseError, match='missing'):
            RELEASE.verify_sums(sums, set(names))
    sums.write_text(''.join(lines + lines[:1]), encoding='utf8')
    with pytest.raises(RELEASE.ReleaseError, match='[Dd]uplicate'):
        RELEASE.verify_sums(sums, set(names))


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(RELEASE, 'REPO', tmp_path)
    directory = tmp_path / 'launcher/bin'
    directory.mkdir(parents=True)
    binary = b'original native compiled artifact'
    source = b'current active project contract'
    (directory / 'DFL-PT-WEBUI.Launcher.exe').write_bytes(binary)
    record = {'schemaVersion': 1, 'executable': {'file': 'DFL-PT-WEBUI.Launcher.exe',
        'sha256': hashlib.sha256(binary).hexdigest(), 'bytes': len(binary)},
        'sources': [{'path': 'launcher/host/DflEnvironment.cs', 'sha256': hashlib.sha256(source).hexdigest(),
                     'bytes': len(source)}]}
    (directory / 'launcher-build.json').write_text(json.dumps(record), encoding='utf-8')
    entry = SimpleNamespace(blob='snapshot-blob', content=lambda: io.BytesIO(source))
    return SimpleNamespace(entries={'launcher/host/DflEnvironment.cs': entry}, config={}), directory


def test_portable_launcher_must_match_the_verified_host_and_include_verifier_sources(tmp_path, monkeypatch):
    plan, directory = fixture(tmp_path, monkeypatch)
    plan.config['runtimeFiles'] = ['DFL-PT-WEBUI.exe']
    entrypoint = tmp_path / 'DFL-PT-WEBUI.exe'
    entrypoint.write_bytes(b'old host')
    with pytest.raises(RELEASE.ReleaseError, match='entry point differs'):
        RELEASE.verify_launcher_build(plan)
    shutil.copyfile(directory / 'DFL-PT-WEBUI.Launcher.exe', entrypoint)
    RELEASE.verify_launcher_build(plan)
    plan.entries['launcher/update-signing-policy.json'] = plan.entries['launcher/host/DflEnvironment.cs']
    with pytest.raises(RELEASE.ReleaseError, match='verification inputs'):
        RELEASE.verify_launcher_build(plan)


def test_stale_native_environment_code_cannot_ship_with_new_source(tmp_path, monkeypatch):
    plan, directory = fixture(tmp_path, monkeypatch)
    RELEASE.verify_launcher_build(plan)
    plan.entries['launcher/host/DflEnvironment.cs'].content = lambda: io.BytesIO(b'changed project context contract')
    with pytest.raises(RELEASE.ReleaseError, match='different source'):
        RELEASE.verify_launcher_build(plan)


def test_mixed_windows_line_endings_require_exact_recorded_build_bytes(tmp_path, monkeypatch):
    plan, directory = fixture(tmp_path, monkeypatch)
    mixed = b'class ActiveProject {\r\n    public string Workspace;\n}\r\n'
    record_path = directory / 'launcher-build.json'
    record = json.loads(record_path.read_text(encoding='utf-8'))
    record['sources'][0].update(bytes=len(mixed), sha256=hashlib.sha256(mixed).hexdigest())
    record_path.write_text(json.dumps(record), encoding='utf-8')
    working = tmp_path / 'launcher/host/DflEnvironment.cs'
    working.parent.mkdir(parents=True)
    working.write_bytes(mixed)
    entry = plan.entries['launcher/host/DflEnvironment.cs']
    entry.content = lambda: io.BytesIO(mixed.replace(b'\r\n', b'\n'))
    RELEASE.verify_launcher_build(plan)
    working.write_bytes(mixed.replace(b'Workspace', b'OldSource'))
    with pytest.raises(RELEASE.ReleaseError, match='different source'):
        RELEASE.verify_launcher_build(plan)


def test_changed_binary_or_missing_source_cannot_satisfy_build_record(tmp_path, monkeypatch):
    plan, directory = fixture(tmp_path, monkeypatch)
    plan.entries.clear()
    with pytest.raises(RELEASE.ReleaseError, match='absent from the release snapshot'):
        RELEASE.verify_launcher_build(plan)
    (directory / 'DFL-PT-WEBUI.Launcher.exe').write_bytes(b'other native executable')
    with pytest.raises(RELEASE.ReleaseError, match='differs from its build record'):
        RELEASE.verify_launcher_build(plan)


def test_git_text_line_endings_are_allowed_without_ignoring_code_changes(tmp_path, monkeypatch):
    plan, directory = fixture(tmp_path, monkeypatch)
    windows_source = b'class ActiveProject {\r\n    public string Workspace;\r\n}\r\n'
    record_path = directory / 'launcher-build.json'
    record = json.loads(record_path.read_text(encoding='utf-8'))
    record['sources'][0].update(bytes=len(windows_source), sha256=hashlib.sha256(windows_source).hexdigest())
    record_path.write_text(json.dumps(record), encoding='utf-8')
    git_source = windows_source.replace(b'\r\n', b'\n')
    entry = plan.entries['launcher/host/DflEnvironment.cs']
    entry.content = lambda: io.BytesIO(git_source)
    RELEASE.verify_launcher_build(plan)
    entry.content = lambda: io.BytesIO(git_source.replace(b'Workspace', b'OldSource'))
    with pytest.raises(RELEASE.ReleaseError, match='different source'):
        RELEASE.verify_launcher_build(plan)


def runtime_fixture(tmp_path, monkeypatch, files):
    monkeypatch.setattr(RELEASE, 'REPO', tmp_path)
    site_packages = tmp_path / '.venv/Lib/site-packages'
    site_packages.mkdir(parents=True)
    module = site_packages / 'cv2/__init__.py'
    module.parent.mkdir()
    module.write_bytes(b'wheel-owned import module')
    distribution = SimpleNamespace(version='4.12.0.88', files=files,
        locate_file=lambda name: site_packages / name)
    monkeypatch.setattr(RELEASE.importlib.metadata, 'distribution', lambda name: distribution)
    config = {'runtimeExclude': ['**/tests/**', '**/*.pyc'], 'portableExclude': [],
              'pythonRuntimeInclude': ['numpy/_core/tests/_natype.py']}
    plan = RELEASE.Plan('portable', config, 'fixture-commit', 'bundled')
    item = {'name': 'opencv-python', 'version': distribution.version}
    return plan, item, distribution, site_packages


@pytest.mark.parametrize('missing', ['cv2/cv2.pyd', 'timm/models/vision_transformer.py'])
def test_locked_runtime_missing_import_files_fail_before_archiving(tmp_path, monkeypatch, missing):
    plan, item, _, _ = runtime_fixture(tmp_path, monkeypatch, ['cv2/__init__.py', missing])
    with pytest.raises(RELEASE.ReleaseError, match='runtime file is missing'):
        RELEASE.add_python_runtime_distribution(plan, item)


def test_explicitly_excluded_record_files_and_non_import_wheel_paths_can_be_absent(tmp_path, monkeypatch):
    files = ['cv2/__init__.py', 'cv2/tests/test_runtime.py', 'cv2/__pycache__/cached.pyc',
             '../../Scripts/tool.exe', '../../share/man/man1/tool.1']
    plan, item, _, _ = runtime_fixture(tmp_path, monkeypatch, files)
    RELEASE.add_python_runtime_distribution(plan, item)
    assert list(plan.entries) == ['.venv/Lib/site-packages/cv2/__init__.py']


def test_runtime_allowlist_cannot_silently_omit_a_missing_module_under_tests(tmp_path, monkeypatch):
    plan, item, _, _ = runtime_fixture(tmp_path, monkeypatch, ['cv2/__init__.py', 'numpy/_core/tests/_natype.py'])
    with pytest.raises(RELEASE.ReleaseError, match='runtime file is missing'):
        RELEASE.add_python_runtime_distribution(plan, item)


def test_same_version_distribution_from_another_environment_is_rejected(tmp_path, monkeypatch):
    plan, item, distribution, _ = runtime_fixture(tmp_path, monkeypatch, ['cv2/__init__.py'])
    distribution.locate_file = lambda name: tmp_path / 'foreign-runtime/site-packages' / name
    with pytest.raises(RELEASE.ReleaseError, match='outside the project runtime'):
        RELEASE.add_python_runtime_distribution(plan, item)


def test_record_entry_outside_the_project_environment_is_rejected(tmp_path, monkeypatch):
    plan, item, _, _ = runtime_fixture(tmp_path, monkeypatch, ['cv2/__init__.py', '../../../outside.py'])
    with pytest.raises(RELEASE.ReleaseError, match='escapes the project runtime'):
        RELEASE.add_python_runtime_distribution(plan, item)


@pytest.mark.parametrize('files', [None, []])
def test_locked_distribution_requires_a_wheel_file_inventory(tmp_path, monkeypatch, files):
    plan, item, _, _ = runtime_fixture(tmp_path, monkeypatch, files)
    with pytest.raises(RELEASE.ReleaseError, match='no file inventory'):
        RELEASE.add_python_runtime_distribution(plan, item)


def test_legacy_portable_uses_the_selected_git_snapshot_and_rejects_modern_installation(tmp_path, monkeypatch):
    base = (ROOT / 'release/python-sbom.json').read_bytes()
    variants = (ROOT / 'release/torch-runtimes.json').read_bytes()
    responses = {'fixed:release/python-sbom.json': base, 'fixed:release/torch-runtimes.json': variants}
    monkeypatch.setattr(RELEASE, 'git', lambda command, name: responses[name])
    selected = RELEASE.release_python_sbom({'pythonSbomManifest':'release/python-sbom.json'}, 'fixed', 'cu126')
    assert selected['torchRuntime'] == 'cu126'
    assert selected['packages']['torch']['version'] == '2.9.1+cu126'
    plan, _, distribution, _ = runtime_fixture(tmp_path, monkeypatch, ['cv2/__init__.py'])
    distribution.version = '2.9.1+cu128'
    with pytest.raises(RELEASE.ReleaseError, match='version'):
        RELEASE.add_python_runtime_distribution(plan, selected['packages']['torch'])


@pytest.mark.parametrize('kind', ['portable', 'both'])
@pytest.mark.parametrize('command', ['preview', 'build'])
def test_portable_rejects_base_python_before_planning_or_building(tmp_path, monkeypatch, command, kind):
    monkeypatch.setattr(RELEASE, 'REPO', tmp_path)
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / '_internal/python_base'))
    monkeypatch.setattr(sys, 'argv', ['build-release.py', command, '--kind', kind])
    with pytest.raises(RELEASE.ReleaseError, match='venv/Scripts/python.exe'):
        RELEASE.main()
    assert not (tmp_path / 'release-output').exists()


@pytest.mark.parametrize('variant', ['cu126', 'cu128'])
def test_archive_and_manifest_distinguish_portable_variants(tmp_path, variant):
    # No installed packages, actual executables or model assets in this fixture.
    plan = RELEASE.Plan('portable', {}, 'commit', 'download', cuda_runtime=variant)
    inventory = b'{"schemaVersion":1,"files":[]}'
    plan.add(RELEASE.Entry('release/source-files.json', len(inventory), 'source', data=inventory))
    version = {'product': 'Fixture', 'version': '0.1.0-preview'}
    assert plan.summary()['torchRuntime'] == variant
    assert RELEASE.Plan('source', {}, 'commit', 'download', cuda_runtime=variant).artifact_kind == 'source'
    index = RELEASE.build(plan, tmp_path, version, '0' * 64, 1024 ** 2,
                          RELEASE.zipfile.ZIP_STORED, '1' * 40, '2' * 40)
    assert index['archiveFile'] == f'Fixture-0.1.0-preview-portable-{variant}.zip'
    with RELEASE.zipfile.ZipFile(tmp_path / index['archiveFile']) as archive:
        receipt = json.loads(archive.read("Fixture/release/installation.json"))
        assert receipt["manifestSha256"] == hashlib.sha256(inventory).hexdigest()
    assert json.loads((tmp_path / index['manifestFile']).read_bytes())['torchRuntime'] == variant
    index_file = tmp_path / index['archiveFile'].replace('.zip', '.archive.json')
    RELEASE.verify(index_file, None)
    index_file.write_text(json.dumps({**index, 'torchRuntime': 'other'}), encoding='utf-8')
    with pytest.raises(RELEASE.ReleaseError, match='disagree on Torch runtime'):
        RELEASE.verify(index_file, None)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows PowerShell entry point')
@pytest.mark.parametrize('command,variant', [('preview', 'cu126'), ('build', 'cu128')])
def test_powershell_uses_project_venv_and_passes_cuda_choice(tmp_path, command, variant):
    # The copied venv redirector only prints arguments. Neither packaging nor
    # any installation command can run inside this synthetic repository.
    tools = tmp_path / 'tools'
    tools.mkdir()
    wrapper = tools / 'package_release.ps1'
    shutil.copyfile(ROOT / 'tools/package_release.ps1', wrapper)
    (tools / 'build-release.py').write_text(
        'import json, sys\nprint(json.dumps([sys.prefix, *sys.argv[1:]]))\n', encoding='utf-8')
    base = tmp_path / '_internal/python_base/python.exe'
    base.parent.mkdir(parents=True)
    base.write_bytes(b'never use base Python')
    args = ['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
            '-File', str(wrapper), '-Command', command, '-Kind', 'both', '-CudaRuntime', variant]
    missing = subprocess.run(args, capture_output=True, timeout=15)
    assert missing.returncode != 0 and b'.venv/Scripts/python.exe' in missing.stderr
    venv = tmp_path / '.venv'
    (venv / 'Scripts').mkdir(parents=True)
    shutil.copyfile(sys.executable, venv / 'Scripts/python.exe')
    (venv / 'pyvenv.cfg').write_text(f'home = {sys.base_prefix}\n', encoding='utf-8')
    actual = subprocess.run(args, capture_output=True, check=True, timeout=15)
    prefix, action, *values = json.loads(actual.stdout)
    assert Path(prefix) == venv
    assert action == command
    assert values[values.index('--kind') + 1] == 'both'
    assert values[values.index('--cuda-runtime') + 1] == variant
