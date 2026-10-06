"""Shared helpers for training/evaluation runs: seeding, per-run folders, provenance, safe JSON writes."""

import json
import math
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RUNS_DIR = os.path.join(REPO_ROOT, "outputs", "runs")
MODELS_DIR = os.path.join(REPO_ROOT, "saved_models")


def set_seed(seed):
    """Seeds Python, NumPy and PyTorch (CPU + all GPUs). Controls weight init of the new heads,
    shuffle order and augmentation draws -- never the data split (fixed separately at seed 42).
    cuDNN stays non-deterministic for speed, so runs are seeded, not bit-exact."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_dir(tag, *parts):
    path = os.path.join(RUNS_DIR, tag, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def checkpoint_dir(tag):
    path = os.path.join(MODELS_DIR, tag)
    os.makedirs(path, exist_ok=True)
    return path


def json_safe(obj):
    """Recursively converts numpy types and NaN/inf to JSON-valid Python values (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path, payload):
    """Writes JSON atomically (temp file + rename), so a crash or a parallel reader never sees a
    half-written file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)
    os.replace(tmp, path)
    return path


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _git(*args):
    try:
        return subprocess.run(["git", "-C", REPO_ROOT, *args], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance():
    """Everything needed to tell whether two runs are comparable."""
    from src.module1_preprocessing.preprocessing import (
        CACHE_META_PATH, MANIFEST_PATH, full_dataset, sha256_file, test_fingerprint)

    status = _git("status", "--porcelain", "--untracked-files=no")
    gpu = None
    if torch.cuda.is_available():
        gpu = {"name": torch.cuda.get_device_name(0), "count_visible": torch.cuda.device_count()}
        try:
            gpu["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    cache_sha = None
    if full_dataset.uses_cache:
        cache_sha = read_json(CACHE_META_PATH).get("cache_sha256")

    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "host": platform.node(),
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "image_source": "cache" if full_dataset.uses_cache else "original files",
        "cache_sha256": cache_sha,
        "test_fingerprint": test_fingerprint,
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def keep_awake():
    """Stops Windows from sleeping while this process runs (idle sleep only; the display may still
    turn off). Released automatically when the process exits. No-op on other platforms."""
    if platform.system() != "Windows":
        return
    import ctypes
    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def warn_if_dirty(prov):
    if prov.get("git_dirty"):
        print("WARNING: uncommitted changes to tracked files -- this run is recorded as dirty and "
              "must not be used for final results.")
