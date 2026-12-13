"""Verified restart for fixed, noninteractive full-sequence merges."""
import hashlib
import json
from pathlib import Path

from .quality_merge import sha256


class MergeProgress:
    def __init__(self, output, masks, audit, model, runtime):
        self.output, self.masks = Path(output), Path(masks)
        self.path = self.output / '.merge-progress.jsonl'
        if self.path.is_symlink() or self.path.is_junction():
            raise ValueError('Invalid merge progress link')
        signature = json.dumps([1, audit, model, runtime], sort_keys=True, allow_nan=False)
        key = hashlib.sha256(signature.encode()).hexdigest()
        self.done = {}
        self.reused = set()
        if self.path.exists():
            if not self.path.is_file() or self.path.stat().st_nlink != 1:
                raise ValueError('Invalid merge progress file')
            with self.path.open('rb') as stream:
                if stream.readline(128) != (key + '\n').encode():
                    raise ValueError('Merge inputs or settings changed. Start a new full merge instead.')
                for line in stream:
                    # Ignore a torn tail, never import paths from the journal.
                    if not line.endswith(b'\n') or not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if isinstance(row, dict) and isinstance(row.get('file'), str):
                            self.done[row['file']] = row
                    except (ValueError, UnicodeError):
                        continue
        else:
            with self.path.open('xb') as stream:
                stream.write((key + '\n').encode())

    def _row(self, name):
        image, mask = self.output / name, self.masks / name
        if any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
               for p in (image, mask)):
            raise ValueError('Unexpected link in merge output')
        if not image.exists() or not mask.exists():
            return None
        return dict(file=name, image=sha256(image), mask=sha256(mask))

    def pending(self, frames):
        result = []
        for frame in frames:
            name = frame.frame_info.filepath.stem + '.png'
            row = self._row(name)
            if row is not None and self.done.get(name) == row:
                self.reused.add(name)
            else:
                result.append(frame)
        return result

    def record(self, frame):
        name = frame.output_filepath.name
        row = self._row(name)
        if row is None:
            raise ValueError('Both the merged frame and its mask are required')
        with self.path.open('ab') as stream:
            stream.write(b'\n' + json.dumps(row).encode() + b'\n')
        self.done[name] = row
