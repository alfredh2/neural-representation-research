"""Train an independent seed of the larger CNN (same recipe as train_large.py). Train split only; reports train/dev/val clean metrics (test never evaluated).
  python -m weight_space_robustness.run.train_large_seed --seed 1"""
import argparse, json
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import SmallCNN
from weight_space_robustness.reftrain import fit
from weight_space_robustness.config import seed_everything
from weight_space_robustness import cleanacc
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
cfg = load_config(); dev = device(); S = load_splits(cfg, dev)
seed_everything(a.seed); m = SmallCNN((64, 128, 128), 3).to(dev); fit(m, S.train, 40, 3e-3, 1e-2, a.seed, True, dev)
met = {sp: {k: v for k, v in cleanacc.clean_metrics(m, getattr(S, sp).x, getattr(S, sp).y).items() if k in ("acc", "ce")} for sp in ("train", "dev", "val")}
out = ROOT / f"checkpoints/large_cnn_seed{a.seed}.pt"; assert not out.exists(), "refusing to overwrite"
torch.save({"state_dict": m.state_dict(), "cfg_model": {"channels": [64, 128, 128], "pool_out": 3}, "seed": a.seed, "recipe": "AdamW lr3e-3 wd1e-2 40ep OneCycle flip+shift aug bs128 (as train_large.py)", "metrics": met}, out)
print(json.dumps(met, indent=1), sum(p.numel() for p in m.parameters()))
