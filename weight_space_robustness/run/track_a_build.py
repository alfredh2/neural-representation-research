"""Track A local benchmark builder. EXPLORATORY set (design/inspection; scored on DEV) and FINAL set (scored on VAL; outcomes kept hidden from every prompt). Different generator seeds.
No test split, no API. Items files contain ONLY edits + metadata; the outcomes files are *_PRIVATE.json.
  python -m weight_space_robustness.run.track_a_build --stage explore|final [--per-family 14] [--seeds 0 1 2]"""
import argparse, copy, json, time
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness.patching import PatchLimits
from weight_space_robustness import interventions as I
ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["explore", "final"], required=True); ap.add_argument("--per-family", type=int, default=14); ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2]); a = ap.parse_args()
cfg = load_config(); dev = device(); S = load_splits(cfg, dev); split = S.dev if a.stage == "explore" else S.val        # S.test is never referenced
out = ROOT / "results/track_a"; (out / "hidden").mkdir(parents=True, exist_ok=True); limits = PatchLimits.from_cfg(cfg["patch_limits"]); base = 100 if a.stage == "explore" else 200
for cs in a.seeds:
    f_items = out / f"items_{a.stage}_ckpt{cs}.json"; f_out = out / "hidden" / f"outcomes_{a.stage}_ckpt{cs}_PRIVATE.json"
    if f_items.exists(): print("exists, skipping", f_items); continue
    m, _ = load_checkpoint(ROOT / f"checkpoints/baseline_seed{cs}.pt", cfg, dev); sd0 = {k: v.detach().clone() for k, v in m.state_dict().items()}; params = {n for n, _ in m.named_parameters()}
    delta = [I.fc_refit_delta(m, S.train, dev, epochs=ep, seed=cs * 10 + j) for j, ep in enumerate((15, 30, 30, 45))]        # 4 independent local fc refits (train split only)
    items = I.generate_valid(sd0, base + cs, limits, params, {f: a.per_family for f in I.FAMILIES}, delta); t0 = time.time()
    gt = I.ground_truth(items, sd0, copy.deepcopy(m), split, cfg, limits); I.attach_labels(gt["outcomes"])
    meta = {"stage": a.stage, "ckpt_seed": cs, "gen_seed": base + cs, "eval_split": "dev" if a.stage == "explore" else "val", "n": len(items), "tau_clean_pp": I.TAU_CLEAN, "tau_rob_pp": I.TAU_ROB, "eps": list(I.EPS), "attack_tier": "standard (20 steps x 2 restarts, CE)"}
    f_items.write_text(json.dumps({"meta": meta, "items": items})); f_out.write_text(json.dumps({"meta": meta, **gt}))
    print(f"{a.stage} ckpt{cs}: {len(items)} interventions, eval {time.time()-t0:.0f}s, orig clean {gt['orig']['clean']:.4f}", flush=True)
