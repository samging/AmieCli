"""Removes a repo from the Hugging Face cache, and every shared blob no remaining model links to."""
import os, shutil, sys
from pathlib import Path
hub = Path.home() / ".cache/huggingface/hub"
for repo in sys.argv[1:]:
    shutil.rmtree(hub / ("models--" + repo.replace("/", "--")), ignore_errors=True)
kept = set()
for m in hub.glob("models--*"):
    for p in m.rglob("*"):
        if p.is_symlink():
            kept.add(os.path.realpath(p))
shared = hub / "blobs"
if shared.is_dir():
    for f in shared.rglob("*"):
        if f.is_file() and not f.name.startswith(".") and os.path.realpath(f) not in kept:
            f.unlink()
