"""Local headroom study for the CLEAN-accuracy objective. Uses ONLY the train split for fitting and dev/val for reporting; the test split is never evaluated.
Nothing here is ever given to the LLM. Reference models are NOT the Astra target.
  python -m weight_space_robustness.run.clean_headroom"""
import json, time
import torch, torch.nn.functional as F
from weight_space_robustness.config import load_config, device, ROOT, seed_everything
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import SmallCNN, load_checkpoint
from weight_space_robustness import cleanacc

cfg = load_config(); dev = device(); S = load_splits(cfg, dev); tr, dv, va = S.train, S.dev, S.val        # S.test is deliberately never referenced
out = ROOT / "results/clean_headroom"; out.mkdir(parents=True, exist_ok=True)

def aug(x):
    flip = torch.rand(len(x), device=x.device) < 0.5; x = torch.where(flip[:, None, None, None], x.flip(3), x)
    p = F.pad(x, (2, 2, 2, 2)); dx, dy = torch.randint(0, 5, (2,)).tolist(); return p[:, :, dy:dy + 28, dx:dx + 28]

def fit(model, epochs, lr, wd, seed, augment, params=None, bs=128):
    seed_everything(seed); params = params if params is not None else model.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd); n = len(tr); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g).to(dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb = aug(tr.x[idx]) if augment else tr.x[idx]
            loss = F.cross_entropy(model(xb), tr.y[idx]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    return model.eval()

def rep(model):
    r = {}
    for nm, sp in (("train", tr), ("dev", dv), ("val", va)):
        m = cleanacc.clean_metrics(model, sp.x, sp.y); r[nm] = {"acc": m["acc"], "ce": m["ce"]}
    r["val_metrics"] = cleanacc.clean_metrics(model, va.x, va.y); r["n_params"] = sum(p.numel() for p in model.parameters()); return r

base, _ = load_checkpoint(ROOT / "checkpoints/baseline_seed0.pt", cfg, dev); R = {"baseline_seed0": rep(base)}
bm = R["baseline_seed0"]["val_metrics"]; print("baseline", {k: round(v["acc"], 4) for k, v in R["baseline_seed0"].items() if k in ("train", "dev", "val")}, "val CE %.4f" % bm["ce"], flush=True)

def add(name, model, t0):
    r = rep(model); r["compare_val_vs_baseline"] = {k: v for k, v in cleanacc.compare(bm, r["val_metrics"], va.y).items() if k not in ("d_confusion", "d_per_class_acc")}
    r["seconds"] = time.time() - t0; R[name] = r
    print(f"{name:34s} params {r['n_params']:>8,} train {r['train']['acc']:.4f} dev {r['dev']['acc']:.4f} val {r['val']['acc']:.4f} (d {r['compare_val_vs_baseline']['d_acc']*100:+.2f}pp) CE {r['val']['ce']:.4f}", flush=True)

def clone_base():
    m = SmallCNN(tuple(cfg["model"]["channels"]), cfg["model"]["pool_out"]).to(dev); m.load_state_dict(base.state_dict()); return m

# (1) what could ANY gradient method reach with the same 16,938-parameter architecture? (retrain from scratch, longer, augmented; 3 seeds)
for sd_ in (0, 1, 2):
    t0 = time.time(); m = SmallCNN(tuple(cfg["model"]["channels"]), cfg["model"]["pool_out"]).to(dev); add(f"same_arch_60ep_aug_seed{sd_}", fit(m, 60, 3e-3, 1e-2, sd_, True), t0)
# (2) the SAME checkpoint, continued training (is the checkpoint itself under-trained?)
t0 = time.time(); add("finetune_baseline_20ep_noaug", fit(clone_base(), 20, 5e-4, 1e-4, 0, False), t0)
t0 = time.time(); add("finetune_baseline_20ep_aug", fit(clone_base(), 20, 5e-4, 1e-4, 0, True), t0)
# (3) head-only refits on the frozen backbone = upper bound for edits confined to fc.weight / fc.bias
m = clone_base()
for n_, p in m.named_parameters(): p.requires_grad = n_.startswith("fc.")
t0 = time.time(); add("fc_only_refit_30ep", fit(m, 30, 2e-3, 1e-4, 0, False, params=[p for p in m.parameters() if p.requires_grad]), t0)
m = clone_base()
for n_, p in m.named_parameters(): p.requires_grad = n_ == "fc.bias"
t0 = time.time(); add("fc_bias_only_refit_10ep", fit(m, 10, 2e-2, 0.0, 0, False, params=[p for p in m.parameters() if p.requires_grad]), t0)
# (4) a clearly larger reference CNN (same recipe)
t0 = time.time(); m = SmallCNN((64, 128, 128), 3).to(dev); add("large_cnn_64-128-128_40ep_aug", fit(m, 40, 3e-3, 1e-2, 0, True), t0)
for v in R.values(): v.pop("val_metrics", None) if len(json.dumps(v.get("val_metrics", {}))) and False else None
R["note"] = "reference models only; fitted on the train split, reported on dev/val; the test split was never evaluated; none of this is shown to the LLM"
(out / "headroom.json").write_text(json.dumps(R, default=float)); print("wrote", out / "headroom.json")
