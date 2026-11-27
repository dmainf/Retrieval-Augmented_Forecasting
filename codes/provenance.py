"""What a result was made with, written next to it: the code version, the libraries, the model
revision and the data file, so that a saved result can be traced and reproduced."""
import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ("chronos-forecasting", "torch", "numpy", "pandas", "pyarrow", "einops", "transformers")


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_revision(name: str) -> str:
    """The commit of the model files in the local Hugging Face cache (the ones loaded)."""
    try:
        from huggingface_hub import snapshot_download
        return os.path.basename(snapshot_download(name, local_files_only=True))
    except Exception:
        return ""


def provenance(model: str, data_file: str, **extra) -> dict:
    """The code commit (and whether codes/ had uncommitted changes), the library versions, the model
    revision, the sha256 of the data file and the time, plus any extra settings."""
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return {"code_commit": _git("rev-parse", "HEAD"),
            "code_uncommitted_changes": bool(_git("status", "--porcelain", "--", "codes")),
            "python": sys.version.split()[0], "packages": versions,
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "model": model, "model_revision": model_revision(model),
            "data_file": os.path.relpath(data_file, REPO) if os.path.isabs(data_file) else data_file,
            "data_sha256": _sha256(data_file),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}
