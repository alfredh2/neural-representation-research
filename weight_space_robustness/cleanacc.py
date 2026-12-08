"""Clean-accuracy objective: metrics, paired comparison and edit-size statistics. Evaluation-side only: nothing here is ever shown to the LLM."""
import math
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import binomtest
from .data import CLASSES

@torch.no_grad()
def predict(model, x, bs=4096):
    model.eval(); return torch.cat([model(x[i:i + bs]).float() for i in range(0, len(x), bs)])

def metrics_from_logits(logits, y):
    """accuracy, mean CE, per-class accuracy, confusion matrix (rows = true, cols = predicted)."""
    y = y.cpu(); lg = logits.cpu(); pred = lg.argmax(1); correct = pred == y
    conf = torch.zeros(10, 10, dtype=torch.long); conf.index_put_((y, pred), torch.ones_like(y), accumulate=True)
    pc = {CLASSES[c]: (correct[y == c].float().mean().item() if (y == c).any() else float("nan")) for c in range(10)}
    return {"n": len(y), "acc": correct.float().mean().item(), "ce": F.cross_entropy(lg, y).item(), "per_class_acc": pc, "confusion": conf.tolist(),
            "pred": pred.tolist()}

def clean_metrics(model, x, y): return metrics_from_logits(predict(model, x), y)

def compare(o, e, y, n_boot=2000, seed=0):
    """Paired comparison of an edited model against the original on the SAME labelled samples. Accuracy gains are reported separately from CE gains."""
    y = y.cpu().numpy(); po, pe = np.array(o["pred"]), np.array(e["pred"]); co, ce_ = po == y, pe == y
    fixed, broken = int((~co & ce_).sum()), int((co & ~ce_).sum())
    p = binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0          # exact McNemar on discordant pairs
    rng = np.random.RandomState(seed); d = ce_.astype(float) - co.astype(float)
    boots = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"d_acc": float(d.mean()), "d_acc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "mcnemar_p": float(p), "fixed": fixed, "broken": broken,
            "prediction_changes": int((po != pe).sum()), "d_ce": e["ce"] - o["ce"],
            "d_per_class_acc": {k: e["per_class_acc"][k] - o["per_class_acc"][k] for k in o["per_class_acc"]},
            "d_confusion": (np.array(e["confusion"]) - np.array(o["confusion"])).tolist(),
            "acc_up": bool(d.mean() > 0), "acc_up_significant_p05": bool(d.mean() > 0 and p < 0.05), "ce_down_without_acc_up": bool(e["ce"] < o["ce"] and not d.mean() > 0)}

def edit_stats(sd0, sd1):
    """Sparsity and magnitude of the realised parameter change (all learnable tensors)."""
    per, tot, ch, l2sq, l2o = {}, 0, 0, 0.0, 0.0; mx = 0.0; l1 = 0.0
    for k in sd0:
        if sd0[k].dtype not in (torch.float32, torch.float64) or k.startswith("norm_"): continue
        a, b = sd0[k].detach().cpu().double(), sd1[k].detach().cpu().double(); d = b - a; nz = int((d != 0).sum())
        per[k] = {"numel": a.numel(), "changed": nz, "rel_l2": (d.norm() / a.norm().clamp_min(1e-12)).item(), "max_abs": d.abs().max().item()}
        tot += a.numel(); ch += nz; l2sq += (d ** 2).sum().item(); l2o += (a ** 2).sum().item(); mx = max(mx, d.abs().max().item()); l1 += d.abs().sum().item()
    return {"total_params": tot, "changed": ch, "changed_fraction": ch / tot, "global_rel_l2": math.sqrt(l2sq / l2o), "max_abs": mx, "l1": l1, "per_tensor": per}
