"""Track B local preparation (NO API): verify the larger CNN checkpoint and compute reference numbers for the design review, on dev/val only (test never touched).
Baselines: generic smoothing, global scaling, matched random edits, a weight-statistic heuristic, and conventional gradient references (fc-only refit, short fine-tune).
  python -m weight_space_robustness.run.large_baseline"""
import json, copy, time
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness.evaluate import robust_correct
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness.mechanism import lap_planes
from weight_space_robustness import cleanacc
from weight_space_robustness.reftrain import fit
cfg = large_cfg(load_config()); dev = device(); S = load_splits(cfg, dev); a = cfg["attack"] if "attack" in cfg else cfg
m, ck = load_checkpoint(ROOT / "checkpoints/large_cnn_seed0.pt", cfg, dev); sd0 = {k: v.detach().clone() for k, v in m.state_dict().items()}
R = {"n_params": sum(p.numel() for p in m.parameters()), "arch": ck["cfg_model"], "recipe": ck["recipe"], "saved_metrics": ck["metrics"]}
assert R["n_params"] == 233610
def ev(model, split, tier="standard", eps=(0.025, 0.05, 0.10)):
    c = cleanacc.clean_metrics(model, split.x, split.y); r = {str(e): robust_correct(model, split.x, split.y, e, tier, a).float().mean().item() for e in eps}
    return {"clean": c["acc"], "ce": c["ce"], "robust": r, "m": c}
t0 = time.time(); R["orig_dev_standard"] = {k: v for k, v in ev(m, S.dev).items() if k != "m"}; o = ev(m, S.val); R["orig_val_standard"] = {k: v for k, v in o.items() if k != "m"}
R["orig_val_strong"] = {k: v for k, v in ev(m, S.val, "strong").items() if k != "m"}; print("orig", json.dumps({k: R[k] for k in ("orig_dev_standard", "orig_val_standard", "orig_val_strong")}), f"{time.time()-t0:.0f}s", flush=True)
assert abs(R["orig_val_standard"]["clean"] - ck["metrics"]["val"]["acc"]) < 1e-4, "checkpoint does not reproduce its recorded val accuracy"
def variant(f):
    new = {k: v.clone() for k, v in sd0.items()}; f(new); mm = copy.deepcopy(m); mm.load_state_dict(new); return mm.eval()
def smooth(layers, al): 
    def f(sd):
        for L in layers: sd[f"{L}.weight"] = sd[f"{L}.weight"] + al * lap_planes(sd[f"{L}.weight"])
    return f
def noise(layer, rel, seed):
    def f(sd):
        g = torch.Generator().manual_seed(seed); W = sd[f"{layer}.weight"]; z = torch.randn(W.shape, generator=g).to(W.device); sd[f"{layer}.weight"] = W + z / z.norm() * rel * W.norm()
    return f
def fcscale(c, f_):
    def f(sd): sd["fc.weight"][:, 9 * c:9 * c + 9] *= f_
    return f
cn = sd0["fc.weight"].reshape(10, 128, 9).transpose(0, 1).flatten(1).norm(dim=1); big, small = int(cn.argmax()), int(cn.argmin())
tests = {"smooth_conv1_a0.05": smooth(["conv1"], .05), "smooth_conv1_a0.1": smooth(["conv1"], .1), "smooth_conv1_a0.2": smooth(["conv1"], .2), "smooth_all_a0.05": smooth(["conv1", "conv2", "conv3"], .05),
         "heuristic_attenuate_largest_fc_channel_x0.8": fcscale(big, .8), "heuristic_attenuate_smallest_fc_channel_x0.8": fcscale(small, .8), "scale_conv3_x0.95": lambda sd: sd.__setitem__("conv3.weight", sd["conv3.weight"] * 0.95)}
d1 = (smooth(["conv1"], .1)); tmp = {k: v.clone() for k, v in sd0.items()}; d1(tmp); rel_conv1 = ((tmp["conv1.weight"] - sd0["conv1.weight"]).norm() / sd0["conv1.weight"].norm()).item()
for s_ in (0, 1, 2): tests[f"random_conv1_noise_matched_to_smooth0.1_seed{s_}"] = noise("conv1", rel_conv1, s_)
R["matched_random_rel_l2_conv1"] = rel_conv1; R["variants"] = {}
for k, f in tests.items():
    r = ev(variant(f), S.val); cm = cleanacc.compare(o["m"], r["m"], S.val.y)
    R["variants"][k] = {"d_clean_pp": (r["clean"] - o["clean"]) * 100, "d_ce": r["ce"] - o["ce"], "d_rob_pp": {e: (r["robust"][e] - o["robust"][e]) * 100 for e in r["robust"]}, "mcnemar_p": cm["mcnemar_p"]}
    print(f"{k:55s} dclean {R['variants'][k]['d_clean_pp']:+.2f} drob {({e: round(v,2) for e, v in R['variants'][k]['d_rob_pp'].items()})}", flush=True)
# conventional gradient references (train split only)
def ft(params_filter, epochs, lr, aug):
    mm = copy.deepcopy(m)
    for n_, p in mm.named_parameters(): p.requires_grad = params_filter(n_)
    return fit(mm, S.train, epochs, lr, 1e-4, 0, aug, dev, params=[p for p in mm.parameters() if p.requires_grad])
for nm, mm in (("gradient_fc_only_refit_20ep", ft(lambda n_: n_.startswith("fc."), 20, 1e-3, False)), ("gradient_finetune_all_5ep_lr2e-4", ft(lambda n_: True, 5, 2e-4, False))):
    r = ev(mm, S.val); c = cleanacc.compare(o["m"], r["m"], S.val.y)
    R["variants"][nm] = {"d_clean_pp": (r["clean"] - o["clean"]) * 100, "d_ce": r["ce"] - o["ce"], "d_rob_pp": {e: (r["robust"][e] - o["robust"][e]) * 100 for e in r["robust"]}, "mcnemar_p": c["mcnemar_p"], "ci95_pp": [x * 100 for x in c["d_acc_ci95"]]}
    print(f"{nm:55s} dclean {R['variants'][nm]['d_clean_pp']:+.2f} CI {R['variants'][nm]['ci95_pp']} drob {({e: round(v,2) for e, v in R['variants'][nm]['d_rob_pp'].items()})}", flush=True)
(ROOT / "results/track_b").mkdir(parents=True, exist_ok=True); (ROOT / "results/track_b/large_baseline.json").write_text(json.dumps(R, default=float)); print("wrote results/track_b/large_baseline.json")
