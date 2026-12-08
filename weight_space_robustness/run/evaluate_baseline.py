"""Evaluate baseline checkpoint(s): clean, FGSM/PGD sweeps, strong tier, min-eps, masking checks -> results/baseline/."""
import argparse, json
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness.experiments import full_report

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="*", default=[0]); ap.add_argument("--aa", action="store_true")
a = ap.parse_args(); cfg = load_config(); dev = device(); sp = load_splits(cfg, dev)
out = ROOT / "results/baseline"; out.mkdir(parents=True, exist_ok=True)
for s in a.seeds:
    model, _ = load_checkpoint(ROOT / f"checkpoints/baseline_seed{s}.pt", cfg, dev)
    rep = full_report(model, sp, cfg, split="test", with_aa=a.aa)
    (out / f"baseline_seed{s}.json").write_text(json.dumps({"method": "original", "seed": s, "test": rep}))
    r = rep
    print(f"seed {s}: clean {r['clean']:.4f} | PGD-std {({k: round(v,3) for k,v in r['standard']['robust'].items()})} | "
          f"min-eps median {r['min_eps']['median']:.3f} | flags {r['masking']['flags']}")
