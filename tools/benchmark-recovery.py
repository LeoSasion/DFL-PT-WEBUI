"""Reproduce the workstation safety benchmarks on isolated fixtures."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / '.validation'
SCENARIOS = ('frames', 'review', 'draft', 'roles', 'delivery', 'desk')


def snapshot(target):
    # No models, project state, dependency tree or binaries enter a baseline.
    target.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for top in ('webui', '_internal/DeepFaceLab'):
        for directory, dirs, names in os.walk(ROOT / top):
            here = Path(directory)
            dirs[:] = [d for d in dirs if d not in {
                '.runtime', '__pycache__', 'node_modules', 'workspace', 'workspaces',
                '.pytest_cache', 'dist', 'pretrained', '.git', 'build'
            } and not (here / d).is_symlink() and not (here / d).is_junction()]
            for name in names:
                path = here / name
                if path.is_symlink() or path.suffix.lower() not in {
                    '.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs', '.json', '.css', '.py',
                    '.html', '.svg', '.toml', '.txt', '.yaml', '.yml', '.ico', '.bat', '.woff2'
                }:
                    continue
                relative = path.relative_to(ROOT)
                (target / relative).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, target / relative)
                hashes[relative.as_posix()] = hashlib.sha256((target / relative).read_bytes()).hexdigest()
    (target / 'snapshot.json').write_text(json.dumps(hashes, sort_keys=True), encoding='utf-8')


def sampled_run(command, env, log):
    """Only inspect descendants of this isolated benchmark, never live jobs."""
    import psutil
    peaks = {'python': 0, 'media': 0}
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
        parent = psutil.Process(process.pid)
        while process.poll() is None:
            sizes = dict.fromkeys(peaks, 0)
            try:
                children = parent.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            for child in children:
                try:
                    name = child.name().lower().removesuffix('.exe')
                    if name in ('python', 'ffmpeg', 'ffprobe'):
                        sizes['python' if name == 'python' else 'media'] += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            for key in peaks:
                peaks[key] = max(peaks[key], sizes[key])
            time.sleep(.05)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    return {name + 'PeakMiB': round(size / 2**20, 2) for name, size in peaks.items()}


def metrics(case, run):
    """Keep each trial independent. Aggregate within a trial before taking medians."""
    if case in ('fluid', 'history', 'retention'):
        return run['metrics']
    if case == 'frames':
        return dict(replaceMs=run['replace']['ms'], restoreMs=run['restore']['ms'],
                    nodePeakMiB=run['maxRssKiB'] / 1024, peakMetadataBytes=run['peakMetadataBytes'])
    if case == 'roles':
        return {stage + '.' + key: run[stage][key]
                for stage in ('preview', 'apply', 'undoPreview', 'undo') if stage in run
                for key in ('ms', 'rssPeakMiB')}
    rows = run['rows']
    if case == 'delivery':
        return dict(exportMs=sum(r['exportMs'] for r in rows), preserveMs=sum(r['preserveMs'] for r in rows),
                    verifyMs=run['verifyMs'], nodePeakMiB=run['peakNodeRSSKiB'] / 1024,
                    amplification=run['amplification'], attachedBytes=run['attached'])
    if case == 'desk':
        if [r['project'] for r in rows] != ['default', 'alternate', 'default', 'alternate', 'default']:
            raise ValueError('Incomplete project switch sequence')
        timings = {key: median(r[key] for r in rows[::2])
                   for key in ('firstQueueMs', 'loadHistoryMs', 'fullHistoryBytes') if key in rows[0]}
        return dict(**timings, activateMs=median(r['activateMs'] for r in rows[:4:2]),
                    initializeMs=median(r['initializeMs'] for r in rows[::2]),
                    serviceBootMs=median(r['bootMs'] for r in rows[::2]),
                    firstOpenMs=rows[0]['openMs'],
                    switchesMs=sum(r['openMs'] for r in rows[1:]),
                    refreshMs=median(t for r in rows[::2] for t in r['refreshMs']),
                    nodePeakMiB=max(r['nodePeakMiB'] for r in rows),
                    jsHeapPeakMiB=max(r['jsHeapPeakMiB'] for r in rows))
    if case == 'draft':
        return {str(row['total']) + '.' + key: row[key] for row in rows
                for key in ('analyzeMs', 'markMs', 'returnMs', 'nodePeakMiB', 'jsHeapPeakMiB')}
    if case == 'review':
        return {key: rows[0][key] for key in ('analyzeMs', 'commitMs', 'commitP50', 'commitP95',
                                              'ms', 'nodePeakMiB', 'jsHeapPeakMiB')}
    if case == 'analysis':
        return {key: rows[0][key] for key in ('analyzeMs', 'analyzeNodePeakMiB', 'cudaPeakMiB', 'jsHeapPeakMiB',
                                               'roleCancelMs', 'similarityCancelMs', 'cancelledGpuRequests')}
    if case == 'cancel':
        return {key: rows[0][key] for key in ('requestMs', 'stopMs', 'refreshMs', 'visibleMs')}
    if case == 'terminal':
        return {key: median(row[key] for row in rows)
                for key in ('ms', 'tabs', 'nodes', 'initialMiB', 'expandedMiB')} | {
                    'wide.' + key: median(row[key] for row in run['wide']) for key in ('ms', 'bytes', 'records')}
    raise ValueError(case)


def write_summary(output, cases, rounds):
    with output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['case', 'metric', 'revision', 'median', *[f'run{i+1}' for i in range(rounds)]])
        for case, runs in cases.items():
            for before in (True, False):
                group = [metrics(case, run) | run.get('processPeaks', {}) for run in runs if run['before'] is before]
                if len(group) != rounds or any(r.keys() != group[0].keys() for r in group):
                    raise ValueError('Incomplete results for ' + case)
                for key in group[0]:
                    values = [r[key] for r in group]
                    writer.writerow([case, key, 'before' if before else 'after', round(median(values), 4),
                                     *[round(x, 4) for x in values]])


def run(args):
    stage = SCRATCH / args.baseline
    if args.capture:
        snapshot(stage)
        print('Captured', stage)
        return
    if not (stage / 'snapshot.json').is_file():
        raise SystemExit('Capture a pre-change snapshot first or select an existing baseline.')
    output = SCRATCH / time.strftime('recovery-%Y%m%d-%H%M%S')
    output.mkdir(exist_ok=False)
    print(output, flush=True)
    cases = {name: [] for name in args.cases or SCENARIOS}
    for index in range(1, args.rounds + 1):
        for case in cases:
            for revision in (('old', 'new') if index % 2 else ('new', 'old')):
                name = f'{case}-{revision}-{index}'
                env = dict(os.environ,
                           DFLSN_TEST_PYTHON=str(ROOT / '.venv/Scripts/python.exe'),
                           DFL_RECOVERY_BASELINE=str(stage), DFL_RECOVERY_BEFORE=str(int(revision == 'old')),
                           DFL_RECOVERY_OUTPUT=str(output / (name + '.json')))
                command = [ROOT / '_internal/node/bin/node.exe', 'webui/tests/run-isolated.mjs',
                           '--recovery-bench', case, '--no-guide']
                print(name, flush=True)
                with (output / (name + '.log')).open('xb') as log:
                    if args.sample_gpu:
                        from benchmark_resources import measure
                        env['DFL_BENCH_PHASE'] = str(output / (name + '.active'))
                        peaks = measure(command, ROOT, env, log)
                    elif args.sample_memory:
                        peaks = sampled_run(command, env, log)
                    else:
                        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                result_path = output / (name + '.json')
                result = json.loads(result_path.read_bytes())
                if args.sample_memory or args.sample_gpu:
                    result['processPeaks'] = peaks
                    result_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
                if result.get('before') != (revision == 'old'):
                    raise ValueError('Benchmark did not run the requested version: ' + name)
                if case == 'analysis' and cases[case] and (
                        any(result['rows'][0][key] != cases[case][0]['rows'][0][key]
                            for key in ('membership', 'candidates', 'windowDigest', 'device'))):
                    raise ValueError('Analysis changed inputs, candidates or device: ' + name)
                cases[case].append(result)
    write_summary(output / 'summary.csv', cases, args.rounds)
    print(output / 'summary.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default='recovery-before')
    parser.add_argument('--capture', action='store_true', help='Capture source before development, refuse overwrites')
    parser.add_argument('--rounds', default=3, type=int)
    parser.add_argument('--cases', nargs='+', choices=SCENARIOS + ('analysis', 'terminal', 'cancel', 'fluid', 'history', 'retention'))
    parser.add_argument('--sample-memory', action='store_true', help='Sample Python and FFmpeg child RSS with psutil')
    parser.add_argument('--sample-gpu', action='store_true', help='Sample Windows process-tree RSS and dedicated GPU memory')
    options = parser.parse_args()
    if options.sample_gpu and (not options.cases or set(options.cases) - {'analysis', 'desk'}):
        parser.error('Use --sample-gpu with --cases analysis desk, or either one alone')
    if (options.rounds < 1 or not options.baseline or options.baseline in ('.', '..')
            or Path(options.baseline).name != options.baseline):
        parser.error('Expected a positive round count and a direct subdirectory of .validation')
    run(options)
