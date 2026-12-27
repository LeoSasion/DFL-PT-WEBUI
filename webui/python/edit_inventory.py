"""Read a whole Windows directory including file IDs, without a stat per JPG."""
import ctypes
import hashlib
import json
import os
import struct
from ctypes import wintypes as win


def _files(directory, *, roles=False):
    # FILE_ID_BOTH_DIR_INFO, variable UTF-16 names after the 104-byte header.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_dir = kernel.CreateFileW
    open_dir.argtypes = [win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID, win.DWORD, win.DWORD, win.HANDLE]
    open_dir.restype = win.HANDLE
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [win.HANDLE, ctypes.c_int, win.LPVOID, win.DWORD]
    query.restype = win.BOOL
    close = kernel.CloseHandle
    close.argtypes = [win.HANDLE]
    handle = open_dir(str(directory), 1, 7, None, 3, 0x02000000, None)
    if handle in (None, win.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        block = ctypes.create_string_buffer(65536)
        header = struct.Struct("<I20xqqq8xII32xQ")
        while query(handle, 10, block, len(block)):
            offset = 0
            while True:
                step, modified, changed, size, attrs, length, file_id = header.unpack_from(block, offset)
                start = offset + header.size
                if (not length or length % 2 or start + length > len(block)
                        or (step and (step < header.size + length or step % 8))):
                    raise ValueError("invalid file metadata")
                if roles or not attrs & 0x10:
                    name = block[start:start + length].decode("utf-16-le")
                    accepted = (name.lower().endswith((".jpg", ".jpeg", ".png")) if roles else
                                not name.startswith(".") and name.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))
                    if accepted and not attrs & 0x10:
                        if attrs & 0x400 or not file_id:
                            raise ValueError("unsupported file identity")
                        yield name, size, (modified - 116444736000000000) * 100, file_id, changed
                    elif roles and accepted:
                        raise ValueError("unexpected image directory")
                if not step:
                    break
                offset += step
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        close(handle)


def edit_snapshot(directory, target):
    if os.name != "nt":
        return None
    try:
        rows = sorted(_files(directory), key=lambda row: row[0].encode("utf-16-be"))
        version, others = hashlib.sha256(), hashlib.sha256()
        last, found = None, False
        for name, size, mtime, file_id, changed in rows:
            if name == last:
                return None
            last = name
            # Match server/directory-files.mjs JSON.stringify and JS name ordering.
            entry = f'[{json.encoder.encode_basestring(name)},{size},"{mtime}"]'.encode("utf-8")
            version.update(entry)
            if name == target:
                found = True
            else:
                others.update(entry)
                others.update(struct.pack("<Qq", file_id, changed))
        return dict(count=len(rows), version=version.hexdigest(), others=others.hexdigest(), found=found)
    except (OSError, ValueError, struct.error):
        # Unsupported filesystems fall back to the full per-file check.
        return None

def role_inventory(directory):
    """Fresh, bounded file metadata for review marks only. Never authorizes a move."""
    if os.name != "nt":
        return None
    try:
        rows = []
        for name, size, mtime, _, changed in _files(directory, roles=True):
            if len(rows) >= 50000:
                return None
            rows.append([name, str(size), str(mtime), str((changed - 116444736000000000) * 100)])
        # Do not send tens of thousands of metadata records through JSON IPC.
        # The Node caller verifies both the exact name order and old fingerprint.
        # Locale-specific ordering differences use the existing full verifier.
        rows.sort()
        def digest(values):
            data = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
            return hashlib.sha256(data.encode("utf-8")).hexdigest()
        return dict(namesSha256=digest([row[0] for row in rows]), fingerprint=digest(rows))
    except (ValueError, OSError, struct.error):
        return None
