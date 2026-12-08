"""Re-create and SAVE the larger reference CNN (233,610 params) from the clean-headroom recipe (it was not saved then). Fits on train; reports dev/val only (test never evaluated).
  python -m weight_space_robustness.run.train_large"""
import json
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import SmallCNN
from weight_space_robustness.reftrain import fit
from weight_space_robustness import cleanacc
cfg = load_config(); dev = device(); S = load_splits(cfg, dev)
m = SmallCNN((64, 128, 128), 3).to(dev); fit(m, S.train, 40, 3e-3, 1e-2, 0, True, dev)
met = {sp: {k: v for k, v in cleanacc.clean_metrics(m, getattr(S, sp).x, getattr(S, sp).y).items() if k in ("acc", "ce")} for sp in ("train", "dev", "val")}
out = ROOT / "checkpoints/large_cnn_seed0.pt"; assert not out.exists(), "refusing to overwrite"
torch.save({"state_dict": m.state_dict(), "cfg_model": {"channels": [64, 128, 128], "pool_out": 3}, "seed": 0, "recipe": "AdamW lr3e-3 wd1e-2 40ep OneCycle flip+shift aug bs128 (as clean_headroom.py)", "metrics": met}, out)
print(json.dumps(met, indent=1), sum(p.numel() for p in m.parameters()))
