"""Restore only the two trusted model checkpoints from the Phase 07 demo ZIP."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def restore(archive, root=ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / 'artifacts_manifest.json').read_text(encoding='utf-8'))
    if digest(Path(archive)) != manifest['demo_zip_sha256']:
        raise ValueError('Demo ZIP hash does not match the recorded Phase 07 archive.')
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        staged = []
        for rel, expected in manifest['model_files'].items():
            p = PurePosixPath(rel)
            if p.is_absolute() or '..' in p.parts or '\\' in rel or ':' in rel or p.parts[0] != 'models':
                raise ValueError(f'Invalid model path: {rel}')
            dest = root.joinpath(*p.parts)
            if not dest.resolve().is_relative_to(root):
                raise ValueError(f'Unsafe destination: {dest}')
            local = Path(tmp).joinpath(*p.parts)
            local.parent.mkdir(parents=True, exist_ok=True)
            with z.open(rel) as source, local.open('wb') as target:
                shutil.copyfileobj(source, target)
            if digest(local) != expected:
                raise ValueError(f'Model integrity check failed: {rel}')
            staged.append((local, dest))
        for local, dest in staged:
            if dest.exists() and digest(dest) != digest(local):
                raise ValueError(f'Refusing to replace a different existing file: {dest}')
        for local, dest in staged:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists(): shutil.copy2(local, dest)
    print('Frozen model restore: PASS')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    restore(parser.parse_args().archive)
