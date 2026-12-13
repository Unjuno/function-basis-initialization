"""Verify packaged bytes, without executing experiment code."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'manifest.json').read_text())
failures = []
for item in manifest['files']:
    path = root / item['path']
    if not path.is_file():
        failures.append({'path': item['path'], 'error': 'missing'})
        continue
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != item['bytes'] or digest != item['sha256']:
        failures.append({'path': item['path'], 'error': 'size or SHA256 differs'})
print(json.dumps({'files_checked': len(manifest['files']),
                  'status': 'FAIL' if failures else 'PASS', 'failures': failures}, indent=2))
raise SystemExit(1 if failures else 0)
