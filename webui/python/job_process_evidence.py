"""Read lifetime identities for specific recorded PIDs. No process control."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_internal" / "DeepFaceLab"))
from core.process_identity import process_identity


def boot_id():
    if os.name == "nt":
        import ctypes
        # SystemBootEnvironmentInformation starts with the boot GUID.
        data = ctypes.create_string_buffer(64)
        query = ctypes.WinDLL("ntdll").NtQuerySystemInformation
        if query(90, data, len(data), None) == 0 and any(data.raw[:16]):
            return data.raw[:16].hex()
    else:
        source = Path("/proc/sys/kernel/random/boot_id")
        if source.exists():
            return source.read_text().strip().replace("-", "")
    return None


def windows_tree(roots):
    """Read parent links once, then look up creation times only for the requested trees."""
    import ctypes
    from ctypes import wintypes as win

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("size", win.DWORD), ("usage", win.DWORD), ("pid", win.DWORD),
            ("heap", ctypes.c_size_t), ("module", win.DWORD), ("threads", win.DWORD),
            ("parent", win.DWORD), ("priority", win.LONG), ("flags", win.DWORD),
            ("image", win.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = (win.DWORD, win.DWORD)
    kernel.CreateToolhelp32Snapshot.restype = win.HANDLE
    kernel.CloseHandle.argtypes = (win.HANDLE,)
    for call in (kernel.Process32FirstW, kernel.Process32NextW):
        call.argtypes = (win.HANDLE, ctypes.POINTER(ProcessEntry))
        call.restype = win.BOOL
    snapshot = kernel.CreateToolhelp32Snapshot(0x02, 0)  # TH32CS_SNAPPROCESS
    if snapshot == win.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    parents, children = {}, {}
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        if not kernel.Process32FirstW(snapshot, ctypes.byref(entry)):
            raise ctypes.WinError(ctypes.get_last_error())
        while True:
            parents[entry.pid] = entry.parent
            children.setdefault(entry.parent, []).append(entry.pid)
            if not kernel.Process32NextW(snapshot, ctypes.byref(entry)):
                if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    raise ctypes.WinError(ctypes.get_last_error())
                break
    finally:
        kernel.CloseHandle(snapshot)

    # Include children whose launcher exited during cancellation. They still
    # have its parent ID even if that ID no longer appears in the snapshot.
    pending, seen, rows = list(roots), set(), []
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        pending.extend(children.get(pid, ()))
        if pid in parents:
            created = process_identity(pid)
            if created == "unknown":
                raise OSError("Unable to confirm helper identity")
            if created is not None:
                rows.append({"pid": pid, "parent": parents[pid], "created": created})
    return rows


if __name__ == "__main__":
    if sys.argv[1:2] == ["--tree"]:
        print(json.dumps(windows_tree([int(pid) for pid in sys.argv[2:]])))
    else:
        print(json.dumps({"boot": boot_id(), "processes": {
            pid: process_identity(int(pid)) for pid in sys.argv[1:]
        }}))
