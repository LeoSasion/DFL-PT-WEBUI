"""One-shot consent and recoverable changes to existing media files."""
import os
from pathlib import Path
import secrets
import stat
import sys

from core.faceset_transaction import execute_plan, TransactionConflict
from core.file_hash import file_sha256
from core.interact import interact as io


def ordinary_directory(path):
    """Expand Windows 8.3 aliases only after rejecting redirected parents."""
    path = Path(path).absolute()
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise TransactionConflict(f'目录不能经过链接或重解析点 {part}')
    return path.resolve()


def _discard_pending_keys():
    if not sys.stdin.isatty():
        return
    if os.name == 'nt':
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getwch()
    else:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def confirm(operation, question, *, optional=False):
    """Web replies are bound to this prompt. Never retry or default to yes."""
    try:
        silent = os.environ.get('DFL_SILENT_INPUT', '').strip().lower()
        web = os.environ.get('DFL_WEB_CONFIRM', '')
        if silent in ('', '0', 'no', 'off', 'false', 'n') and web in ('', '0', '1'):
            if web != '1':
                _discard_pending_keys()
            token = secrets.token_hex(4)
            print(f'\n[DFL_CONFIRM:{operation}:{token}]', flush=True)
            answer = io.input(f'[n] {question} ( y/n ) : ')
            if isinstance(answer, str) and answer.lower() == (f'y:{token}' if web == '1' else 'y'):
                return True
    except (Exception, KeyboardInterrupt):
        pass
    if optional:
        print('\n已保留原始图片。', flush=True)
    else:
        print('\n[DFL_CANCELLED]', flush=True)
    return False


def snapshot(paths):
    """Bind approval to the ordinary files present before the prompt."""
    originals = {}
    for path in map(Path, paths):
        if path.resolve() != path.absolute() or not path.is_file():
            raise TransactionConflict(f'只支持普通文件，无法操作 {path}')
        originals[path] = file_sha256(path)
    return originals


def publish(directory, operation, originals, outputs, *, remove_missing=False, group_id=None,
            cancel_check=None, replacement_hashes=None, source_stats=None):
    """Replace/remove only approved originals. New files never overwrite.

    outputs maps final paths to ordinary files staged on the same volume.
    The existing receipt format supports direct children of one directory.
    """
    changes = []
    for path, digest in originals.items():
        if path.parent != directory:
            raise TransactionConflict('归档目录与原件不匹配')
        if path in outputs:
            changes.append(dict(source=path.name, source_sha256=digest, target=path.name,
                                source_stat=source_stats[path] if source_stats is not None else None,
                                payload_path=outputs[path],
                                payload_sha256=replacement_hashes[path] if replacement_hashes is not None else None))
        elif remove_missing:
            changes.append(dict(source=path.name, source_sha256=digest, target=None))
    additions = {}
    for path, staged in outputs.items():
        if path not in originals:
            if path.parent != directory or path.parent.resolve() != directory.absolute():
                raise TransactionConflict('输出目录已改变')
            additions[path.name] = staged
    if changes or additions:
        receipt = execute_plan(directory, changes, operation=operation, additions=additions,
                               group_id=group_id, cancel_check=cancel_check)
        print('已记录素材变更，恢复回执 ' + receipt['receipt_path'], flush=True)
        return receipt


def remove_originals(operation, originals, *, group_id=None):
    groups = {}
    for path, digest in originals.items():
        groups.setdefault(path.parent, {})[path] = digest
    for directory, files in groups.items():
        publish(directory, operation, files, {}, remove_missing=True, group_id=group_id)
