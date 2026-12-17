"""Reproductibilité : seed, device, dossier de run."""

import os
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def git_revision() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}{'-dirty' if dirty else ''}"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def create_run_dir(output_dir: str | Path, name: str) -> Path:
    """runs/<nom_experience>/<horodatage>/ : un dossier par entraînement, jamais écrasé."""
    run_dir = Path(output_dir) / name / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    latest = run_dir.parent / "latest"  # runs/<nom>/latest -> dernier run
    try:
        latest.unlink(missing_ok=True)
        latest.symlink_to(run_dir.name, target_is_directory=True)
    except OSError:
        pass  # Windows sans droits de symlink : on s'en passe
    return run_dir
