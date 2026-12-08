"""Train baseline CNNs.  python -m weight_space_robustness.run.train_baseline --seeds 0 1 2"""
import argparse, json
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.train import train_model
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="*")
a = ap.parse_args()
cfg = load_config(); dev = device(); splits = load_splits(cfg, dev)
(ROOT / "checkpoints").mkdir(exist_ok=True)
for s in (a.seeds if a.seeds is not None else cfg["train"]["seeds"]):
    model, m = train_model(cfg, splits, s, dev)
    torch.save({"state_dict": model.state_dict(), "seed": s, "metrics": m, "cfg_model": cfg["model"]}, ROOT / f"checkpoints/baseline_seed{s}.pt")
    print(json.dumps({"seed": s, **m}))
