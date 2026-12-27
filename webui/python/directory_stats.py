"""Aggregate the exact files selected by the workspace, without opening images."""
import hashlib
import json
import os
import sys


def summarize(directory, names, versions=False):
    rows = {}
    # On Windows readdir already returns sizes and write times. DirEntry.stat
    # reuses these fields, avoiding a separate filesystem request per image.
    pending = set(names)
    total = 0
    newest = None
    if pending:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name not in pending:
                    continue
                if not entry.is_file(follow_symlinks=False):
                    raise OSError("Workspace file changed type during inspection")
                info = entry.stat(follow_symlinks=False)
                if versions:
                    rows[entry.name] = [entry.name, info.st_size, str(info.st_mtime_ns)]
                pending.remove(entry.name)
                total += info.st_size
                if newest is None or newest < info.st_mtime_ns:
                    newest = info.st_mtime_ns
    if pending:
        raise OSError("Workspace files disappeared during inspection")
    extra = {}
    if versions:
        digest = hashlib.sha256()
        # Preserve the exact Node JSON.stringify byte stream. Avoid rebuilding a
        # JSONEncoder and copying a digest input buffer for every file.
        encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode
        for start in range(0, len(names), 1024):
            digest.update("".join(encode(rows[name]) for name in names[start:start + 1024]).encode())
        extra["version"] = digest.hexdigest()
    return {**extra, "count": len(names), "bytes": total,
            "mtimeMs": newest / 1_000_000 if newest is not None else None}


if __name__ == "__main__":
    groups = json.load(sys.stdin.buffer)
    print(json.dumps([summarize(group["directory"], group["names"], True) for group in groups]))
