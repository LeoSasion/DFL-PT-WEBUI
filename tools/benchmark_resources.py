"""Windows process-tree working set and dedicated GPU memory for isolated tests."""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
from pathlib import Path
import re
import subprocess
import time


class _Value(c.Structure):
    _fields_ = [('status', w.DWORD), ('value', c.c_longlong)]


class _Item(c.Structure):
    _fields_ = [('name', w.LPWSTR), ('reading', _Value)]


def _check(code):
    if code:
        raise OSError(f'PDH error 0x{code & 0xffffffff:08x}')


@contextmanager
def dedicated_memory():
    """Measure per-process WDDM allocations, not adapter-wide activity."""
    pdh = c.WinDLL('pdh.dll')
    query, counter = w.HANDLE(), w.HANDLE()
    _check(pdh.PdhOpenQueryW(None, 0, c.byref(query)))
    try:
        _check(pdh.PdhAddEnglishCounterW(query, r'\GPU Process Memory(*)\Dedicated Usage', 0, c.byref(counter)))

        def read(pids):
            _check(pdh.PdhCollectQueryData(query))
            size, count = w.DWORD(), w.DWORD()
            get = pdh.PdhGetFormattedCounterArrayW
            code = get(counter, 0x400, c.byref(size), c.byref(count), None)
            if code & 0xffffffff != 0x800007d2:
                _check(code)
            data = c.create_string_buffer(size.value)
            _check(get(counter, 0x400, c.byref(size), c.byref(count), data))
            result = {}
            for item in c.cast(data, c.POINTER(_Item))[:count.value]:
                match = re.match(r'pid_(\d+)_', item.name, re.I)
                if match and (pid := int(match[1])) in pids:
                    if item.reading.status not in (0, 1):
                        continue  # A process that left between counter samples.
                    result[pid] = result.get(pid, 0) + item.reading.value
            return result

        yield read
    finally:
        pdh.PdhCloseQuery(query)


def measure(command, cwd, env, log):
    import psutil
    categories = ('python', 'media', 'node', 'browser')
    known = dict(python='python', pythonw='python', ffmpeg='media', ffprobe='media',
                 node='node', chrome='browser', msedge='browser', chrome_headless_shell='browser')
    peaks = {group + metric: 0 for group in (*categories, 'tree') for metric in ('Rss', 'Dedicated')}
    phase = Path(env['DFL_BENCH_PHASE']) if env.get('DFL_BENCH_PHASE') else None
    samples = 0
    with dedicated_memory() as gpu, subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                                    stderr=subprocess.STDOUT) as proc:
        parent = psutil.Process(proc.pid)
        while proc.poll() is None:
            if phase is None or phase.exists():
                try:
                    processes = [parent, *parent.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                allocations = gpu({p.pid for p in processes})
                current = dict.fromkeys(peaks, 0)
                for p in processes:
                    try:
                        name = p.name().lower().removesuffix('.exe')
                        rss = p.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                    for category in (known.get(name), 'tree'):
                        if category:
                            current[category + 'Rss'] += rss
                            current[category + 'Dedicated'] += allocations.get(p.pid, 0)
                samples += 1
                for key, value in current.items():
                    peaks[key] = max(peaks[key], value)
            time.sleep(.08)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    if samples == 0:
        raise RuntimeError('No resource observations in the measured phase')
    return dict(samples=samples, **{k+'MiB': round(v/2**20, 2) for k, v in peaks.items()})
