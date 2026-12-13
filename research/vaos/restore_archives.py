"""Verify original VAOS ZIPs and restore them into a new, separate directory.

This does not run experiments or modify the repository checkout.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile
import shutil


def digest(data):
    return hashlib.sha256(data).hexdigest()


def restore(archives, target, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if target.exists():
        raise FileExistsError(f'target already exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.vaos-restore-', dir=target.parent))
    restored = 0
    try:
        for archive in manifest['archives']:
            src = archives / archive['archive']
            if src.stat().st_size != archive['bytes'] or digest(src.read_bytes()) != archive['sha256']:
                raise ValueError(f'archive hash or size mismatch: {src.name}')
            prefix = f"runs/{archive['id']}/"
            expected = {m['path']: m for m in manifest['members'] if m['path'].startswith(prefix)}
            seen = set()
            with zipfile.ZipFile(src) as z:
                for item in z.infolist():
                    if item.is_dir():
                        continue
                    parts = PurePosixPath(item.filename).parts
                    if len(parts) < 2 or '..' in parts or parts[0] in ('/', '.') or '\\' in item.filename:
                        raise ValueError(f'invalid archive member: {item.filename}')
                    rel = prefix + '/'.join(parts[1:])
                    if rel in seen or rel not in expected:
                        raise ValueError(f'unexpected or duplicate member: {rel}')
                    content = z.read(item)
                    meta = expected[rel]
                    if len(content) != meta['bytes'] or digest(content) != meta['sha256']:
                        raise ValueError(f'member hash or size mismatch: {rel}')
                    dst = staging / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with dst.open('xb') as out:
                        out.write(content)
                    seen.add(rel)
                    restored += 1
            if seen != set(expected):
                raise ValueError(f'missing members: {archive["id"]}')
        if restored != len(manifest['members']):
            raise ValueError('total member count mismatch')
        if target.exists():
            raise FileExistsError(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return restored


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', required=True, type=Path, help='directory containing all original ZIPs')
    p.add_argument('--target', required=True, type=Path, help='new local directory, not a Git checkout')
    p.add_argument('--manifest', type=Path, default=Path(__file__).with_name('archive_manifest.json'))
    a = p.parse_args()
    print(f'PASS: restored {restore(a.archives, a.target, a.manifest)} verified files')
