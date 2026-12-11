"""Build a self-contained offline notebook and policy zip from measured code.

No network, Kaggle submission, account operations or dependency installation.
The exported TransferPolicy(metadata, action_spec) uses the same factory as local.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def build_bundle(out: Path, candidate: str) -> dict:
    from smart_buildings.baselines.solo_policy import BASELINE_SHA, CANDIDATES
    if candidate not in CANDIDATES:
        raise ValueError(candidate)
    out.mkdir(parents=True, exist_ok=False)
    sources = {str(p.relative_to(ROOT)).replace("\\", "/"): p.read_bytes()
               for p in sorted((ROOT / "smart_buildings").rglob("*.py"))
               if "__pycache__" not in p.parts and not p.name.endswith("_test.py")}
    # Use the canonical factory so local and offline flags/config cannot diverge.
    entry = (
        "from smart_buildings.baselines.solo_policy import make_policy\n"
        f"CANDIDATE = {candidate!r}\n"
        "def TransferPolicy(building_meta_data, action_spec):\n"
        "    return make_policy(building_meta_data, action_spec, CANDIDATE)\n"
    )
    sources["solo_submission.py"] = entry.encode()
    sources["LICENSE"] = (ROOT / "LICENSE").read_bytes()
    sources["NOTICE"] = (ROOT / "NOTICE").read_bytes()
    manifest = {"baseline_sha": BASELINE_SHA, "candidate": candidate,
                "entrypoint": "solo_submission.TransferPolicy",
                "files": {key: hashlib.sha256(value).hexdigest() for key, value in sources.items()}}
    sources["solo_manifest.json"] = json.dumps(manifest, indent=2).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for key, value in sources.items():
            archive.writestr(key, value)
    blob = buffer.getvalue()
    (out / "solo_policy.zip").write_bytes(blob)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    encoded = base64.b64encode(blob).decode()
    code = (
        "import base64, hashlib, io, json, pathlib, sys, zipfile\n"
        "if any(n == 'smart_buildings' or n.startswith('smart_buildings.') or n == 'solo_submission' for n in sys.modules):\n"
        "    raise RuntimeError('Restart the kernel and run this cell before importing smart_buildings; cached modules could select stale policy code.')\n"
        "target = pathlib.Path.cwd() / 'solo_policy_bundle'\n"
        "target.mkdir(exist_ok=True)\n"
        f"payload = base64.b64decode({encoded!r})\n"
        "with zipfile.ZipFile(io.BytesIO(payload)) as archive:\n"
        "    archive.extractall(target)\n"
        "manifest = json.loads((target / 'solo_manifest.json').read_text())\n"
        "for name, expected in manifest['files'].items():\n"
        "    assert hashlib.sha256((target / name).read_bytes()).hexdigest() == expected, name\n"
        "sys.path.insert(0, str(target))\n"
        "from solo_submission import TransferPolicy\n"
        "print('Offline entrypoint:', manifest['entrypoint'], 'candidate:', manifest['candidate'])\n"
    )
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": [
                    {"cell_type": "markdown", "id": "solo-info", "metadata": {}, "source": [
                        f"Personal v3.2 candidate {candidate.upper()}. Offline policy bundle; preserves Apache-2.0 LICENSE/NOTICE.\n",
                        "Exports TransferPolicy(metadata, action_spec), the repository policy interface.\n",
                        "Run the bootstrap first in a fresh kernel, then connect this entrypoint to the competition's supplied scoring notebook. No remote submission is performed.\n"]},
                    {"cell_type": "code", "id": "solo-bootstrap", "metadata": {},
                     "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)}]}
    (out / "solo_policy.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, choices=("s0", "a", "b", "h", "w"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = build_bundle(args.out, args.candidate)
    print(f"Packaged {info['candidate']} offline; {len(info['files'])} files -> {args.out}")
