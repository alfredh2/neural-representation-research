"""YAML config loading + reproducibility helpers."""
import os, random, pathlib
import numpy as np, yaml

PKG = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(os.environ.get("RUNS_DIR", PKG.parent / "runs")).resolve() / PKG.name  # all outputs (data, checkpoints, results)

def load_config(*names):
    """Merge configs/<name>.yaml (default: all three) into one dict."""
    names = names or ("fashion_mnist", "attack", "llm_experiment")
    cfg = {}
    for n in names:
        with open(PKG / "configs" / f"{n}.yaml") as f:
            cfg.update(yaml.safe_load(f))
    return cfg

def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
