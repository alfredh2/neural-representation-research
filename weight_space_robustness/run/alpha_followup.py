"""Deterministic all-filter conv1 smoothing at the strengths implied by the tool-free in-context edits
(kernel_map blend 0.20 -> alpha 0.05 for real weights, 0.12 -> alpha 0.03 for shuffled weights). Validation split, strong PGD.
  python -m weight_space_robustness.run.alpha_followup  -> results/inweights/alpha_followup_val.json"""
import json
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint, build_model
from weight_space_robustness.mechanism import smooth
from weight_space_robustness.inweights_run import _acfg
from weight_space_robustness.evaluate import evaluate_suite, min_eps_summary

EPS = ("0.025", "0.05", "0.1")
cfg = load_config(); dev = device(); val = load_splits(cfg, dev).val; a = _acfg(cfg)
orig, _ = load_checkpoint(ROOT / "checkpoints/baseline_seed0.pt", cfg, dev)
sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
ref = json.loads((ROOT / "results/inweights/refs_val_seed0.json").read_text())["orig"]["eval"]
R = {}
for alpha, tag in ((0.03, "c_shuffled"), (0.05, "w1")):
    sd = smooth(sd0, "conv1", range(sd0["conv1.weight"].shape[0]), alpha)
    astra = torch.load(ROOT / f"checkpoints/edited/inweights/inweights_seed0_{tag}.pt", map_location=dev)["state_dict"]
    astra_eval = json.loads((ROOT / f"results/inweights/inweights_seed0_{tag}.json").read_text())["edited_eval"]["strong"]
    m = build_model(cfg).to(dev); m.load_state_dict(sd); m.eval()
    s = evaluate_suite(m, val.x, val.y, a, "strong", a["eps_sweep"]); s["robust"] = {str(float(k)): v for k, v in s["robust"].items()}
    me = min_eps_summary(m, val.x, val.y, a)
    R[str(alpha)] = {"max_abs_param_diff_vs_astra": max((sd[k] - astra[k]).abs().max().item() for k in sd),
                     "identical_eval_to_astra_run": s["robust"] == {str(float(k)): v for k, v in astra_eval["robust"].items()},
                     "d_clean_pp": 100 * (s["clean"] - ref["strong"]["clean"]),
                     "d_rob_pp": {e: round(100 * (s["robust"][e] - ref["strong"]["robust"][e]), 2) for e in EPS},
                     "rob_abs": {e: round(100 * s["robust"][e], 2) for e in EPS},
                     "clean_abs": 100 * s["clean"], "min_eps": me["median"] - ref["min_eps"]["median"]}
(ROOT / "results/inweights/alpha_followup_val.json").write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
