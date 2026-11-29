"""Seeding, run folders and run metadata (config, seed, commit, hardware, time)."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. `deterministic` trades speed for bitwise repeatability."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def git_commit(repo_root: str | Path | None = None) -> str:
    env_commit = os.environ.get("CANCERSPOT_COMMIT")
    if env_commit:
        return env_commit
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root or Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root or Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def hardware_info() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["cuda"] = torch.version.cuda
    try:
        import timm

        info["timm"] = timm.__version__
    except ImportError:
        pass
    return info


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg


def make_run_dir(results_root: str | Path, name: str, allow_existing: bool = False) -> Path:
    """New runs get new folders; an existing folder is never overwritten unless asked."""
    run_dir = Path(results_root) / name
    if run_dir.exists() and not allow_existing and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} exists; pick a new run name or pass allow_existing")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: str | Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_metadata(cfg: dict, seed: int) -> dict:
    return {
        "seed": seed,
        "config": cfg,
        "git_commit": git_commit(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware_info(),
    }
