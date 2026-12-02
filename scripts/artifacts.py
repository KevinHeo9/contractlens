"""Restore and verify the published frozen artifacts; never execute archive code."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts_manifest.json"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))

def verify_files(root=ROOT, sections=("research_files", "model_files")):
    manifest = load_manifest()
    for section in sections:
        for rel, expected in manifest[section].items():
            path = root / rel
            if not path.is_file() or sha256(path) != expected:
                raise RuntimeError(f"Missing or modified frozen artifact: {rel}")

def restore(archive):
    manifest = load_manifest()
    if sha256(archive) != manifest["archive_sha256"]:
        raise RuntimeError("Archive hash does not match the published manifest. Do not load this file.")
    files = manifest["model_files"]
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist()) != len(files) or set(z.namelist()) != set(files):
                raise RuntimeError("Unexpected ZIP contents.")
            for rel, expected in files.items():
                p = Path(rel)
                if p.is_absolute() or ".." in p.parts or p.parts[0] != "models":
                    raise RuntimeError("Unsafe archive path.")
                target = tmp / p
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(rel) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if sha256(target) != expected:
                    raise RuntimeError(f"Invalid member: {rel}")
        # Check all existing destinations before writing anything.
        for rel, expected in files.items():
            dst = ROOT / rel
            if dst.exists() and (not dst.is_file() or sha256(dst) != expected):
                raise RuntimeError(f"Refusing to overwrite modified artifact: {rel}")
        for rel in files:
            dst = ROOT / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp / rel, dst)
    verify_files()
    print("Frozen model and research files verified.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Path to contractlens_frozen_models.zip")
    args = parser.parse_args()
    if args.archive:
        restore(args.archive)
    else:
        verify_files()
        print("All frozen files verified.")
