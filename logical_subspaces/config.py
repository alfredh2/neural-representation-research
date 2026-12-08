"""Paths, YAML config, seeding, environment capture and run directories."""
from pathlib import Path
import yaml
import os
import json
import time
import hashlib
import platform
import random
import subprocess
import sys
import numpy as np
import torch


PKG = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RUNS_DIR", PKG.parent / "runs")).resolve() / PKG.name  # all outputs (results, cache)
CONFIG = PKG / "config.yaml"


def load_config(path: str | Path = CONFIG, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    return cfg


class RunDir:
    def __init__(self, results_root: str | Path, run_name: str, exist_ok: bool = False):
        self.path = Path(results_root) / run_name
        self.path.mkdir(parents=True, exist_ok=exist_ok)
        (self.path / "checkpoints").mkdir(exist_ok=True)

    def write_config(self, cfg: dict) -> None:
        (self.path / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def write_json(self, name: str, obj) -> None:
        (self.path / name).write_text(json.dumps(obj, indent=2, default=str))

    def jsonl(self, name: str, mode: str = "a") -> "JsonlWriter":
        return JsonlWriter(self.path / name, mode)


class JsonlWriter:
    def __init__(self, path: Path, mode: str = "a"):
        self.f = open(path, mode, buffering=1)
        self.t0 = time.time()

    def write(self, **row) -> None:
        row.setdefault("elapsed_s", round(time.time() - self.t0, 2))
        self.f.write(json.dumps(row, default=float) + "\n")

    def close(self) -> None:
        self.f.close()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stable_hash(obj) -> str:
    """sha256 of a JSON-serialisable object (sorted keys)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def environment_info(model_revision: str | None = None, extra: dict | None = None) -> dict:
    import transformers

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_sha": _git_sha(),
        "model_revision": model_revision,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    info.update(extra or {})
    return info
