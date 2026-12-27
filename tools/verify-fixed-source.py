"""Compare an actual pinned source download with its application commit, without extracting it."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def require(value, detail):
    if not value:
        raise ValueError(detail)


def verify(archive):
    pin = json.loads((ROOT / 'release/source-pin.json').read_bytes())
    commit = pin['sourceCommit']
    require(re.fullmatch('[0-9a-f]{40}', commit), 'Invalid application commit')
    prefix = 'DFL-PT-WEBUI-' + commit + '/'
    require(pin['product'] == 'DFL-PT-WEBUI' and pin['archiveRoot'] + '/' == prefix, 'Invalid source root')
    tree = subprocess.check_output(['git', 'rev-parse', commit + '^{tree}'], cwd=ROOT, text=True).strip()
    require(tree == pin['sourceTree'], 'Unexpected application tree')
    with archive.open('rb') as stream, tempfile.TemporaryFile() as reference:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(digest == pin['archiveSha256'], 'Source archive SHA-256 mismatch')
        # Use a Linux-style checkout for text=auto while honoring explicitly
        # declared CRLF scripts. ZIP compression and timestamps are immaterial.
        subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'core.eol=lf', 'archive',
                        '--format=zip', '--prefix=' + prefix, commit], cwd=ROOT, stdout=reference, check=True)
        with zipfile.ZipFile(stream) as actual, zipfile.ZipFile(reference) as expected:
            names = actual.namelist()
            require(len(set(n.casefold() for n in names)) == len(names), 'Duplicate archive entry')
            require(set(names) == set(expected.namelist()), 'Archive paths differ from the pinned commit')
            require(actual.comment == commit.encode('ascii'), 'Unexpected archive commit')
            for entry in expected.infolist():
                name = entry.filename
                incoming = actual.getinfo(name)
                require(incoming.file_size == entry.file_size and actual.read(name) == expected.read(entry),
                        'Source file differs from pinned commit: ' + name)
            app = json.loads(actual.read(prefix + 'release/version.json'))
            require(app['version'] == pin['applicationVersion'] and app['product'] == pin['product'],
                    'Pinned application version mismatch')
            inventory = actual.read(prefix + 'release/source-files.json')
            require(inventory == (ROOT / 'release/source-files.json').read_bytes(),
                    'Checkout inventory differs from the fixed download')
            return dict(application=app['version'], commit=commit, tree=tree, archiveSha256=digest,
                        files=sum(not item.is_dir() for item in actual.infolist()),
                        manifestSha256=hashlib.sha256(inventory).hexdigest(),
                        manifestFiles=len(json.loads(inventory)['files']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2))
