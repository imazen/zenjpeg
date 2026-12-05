#!/usr/bin/env python3
"""Check every retained hash-named JPEG with an explicitly supplied djpeg."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1])
decoder = sys.argv[2]
version = subprocess.run([decoder, "-version"], check=True, capture_output=True, text=True)
files = sorted((root / "artifacts").glob("*.jpg"))
if not files:
    raise SystemExit("no retained JPEG artifacts")
checked = []
for path in files:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != path.stem:
        raise SystemExit("artifact hash disagrees: " + str(path))
    result = subprocess.run([decoder, "-outfile", "/dev/null", str(path)], capture_output=True)
    if result.returncode or result.stderr:
        raise SystemExit(f"djpeg rejected {path}: {result.stderr.decode(errors='replace')}")
    checked.append(digest)
(root / "djpeg-validation.json").write_text(json.dumps({
    "decoder": decoder,
    "version": (version.stdout + version.stderr).strip(),
    "passed_unique_jpegs": len(checked),
    "checked_sha256": checked,
    "finished_utc": time.strftime("%FT%TZ", time.gmtime()),
}, indent=2) + "\n")
print(f"djpeg: {len(checked)}/{len(files)} retained unique JPEGs passed without warnings")
