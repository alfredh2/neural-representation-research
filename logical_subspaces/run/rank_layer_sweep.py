"""Rank x layer sweep for the logic task: short MVS fits (300 steps, seed 0) at several hooks and ranks, evaluated on validation contents.
  python -m logical_subspaces.run.rank_layer_sweep [--hooks 19 21 23 25] [--ranks 1 2 4]   -> results/phase7/stage1/sweep/L_h{hook}_r{rank}.json"""
import argparse
import itertools
import json
import random
import time

import numpy as np
import torch

from logical_subspaces.config import ROOT, load_config
from logical_subspaces.data import build_splits
from logical_subspaces.experiment import get_reference
from logical_subspaces.model import encode, format_prompt, last_logits, load_model, orthonormalize, residual_intervention
from logical_subspaces.mvs import init_V, kl_teacher_student, lr_at
from logical_subspaces.verdict import FORMATS, build_prompt


def logic_items(tok, seed=0, n_train=1200):
    """(prompt, candidate token ids [valid, invalid], gold class) for the num_orig format; train and validation contents."""
    sp = build_splits(seed, 256, 4, 8, False)
    f = FORMATS["num_orig"]
    cids = [tok.encode(f["valid"], add_special_tokens=False)[0], tok.encode(f["invalid"], add_special_tokens=False)[0]]
    mk = lambda e: (format_prompt(tok, build_prompt("num_orig", e.syllogism), False), cids, 0 if e.valid else 1)
    tr = sp["train"][:]
    random.Random(seed).shuffle(tr)
    return [mk(e) for e in tr[:n_train]], [mk(e) for e in sp["val"]]


@torch.no_grad()
def run_stats(model, items, tok, hook=None, mode="noop", U=None, mu=None, bs=32, with_kl=False):
    texts = [t for t, _, _ in items]
    cids = torch.tensor([c for _, c, _ in items])
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = dict(cand_logits=np.zeros((len(texts), 2), np.float32), greedy=np.zeros(len(texts), np.int64), kl=np.zeros(len(texts), np.float32))
    for s in range(0, len(texts), bs):
        ii = order[s:s + bs]
        ids, mask, pos = encode(tok, [texts[i] for i in ii], "cuda")
        clean = last_logits(model, ids, mask, pos) if (mode == "noop" or with_kl) else None
        if mode == "noop":
            lg = clean
        else:
            with residual_intervention(model, hook, mode, U, mu):
                lg = last_logits(model, ids, mask, pos)
        out["cand_logits"][ii] = lg.gather(1, cids[ii].to(lg.device)).cpu().numpy()
        out["greedy"][ii] = lg.argmax(-1).cpu().numpy()
        if with_kl:
            out["kl"][ii] = kl_teacher_student(torch.log_softmax(clean, -1), lg).cpu().numpy()
    return out


def metrics(model, tok, items, hook, U, mu, intact):
    gold = np.array([g for _, _, g in items])
    cids = np.array([c for _, c, _ in items])
    acc = lambda st: float((st["greedy"] == cids[np.arange(len(items)), gold]).mean())
    def gap(st):
        m = st["cand_logits"][:, 0] - st["cand_logits"][:, 1]
        return float(m[gold == 0].mean() - m[gold == 1].mean())
    ret = run_stats(model, items, tok, hook, "retain", U, mu, with_kl=True)
    abl = run_stats(model, items, tok, hook, "ablate", U, mu, with_kl=True)
    return dict(kl_retain=float(ret["kl"].mean()), kl_ablate=float(abl["kl"].mean()), acc_intact=acc(intact), acc_retain=acc(ret), acc_ablate=acc(abl),
                gap_intact=gap(intact), gap_retain=gap(ret), gap_ablate=gap(abl))


def fit_mvs(model, tok, items, mu, V0, hook, steps, batch=16, lr=0.01, seed=0):
    """Same recipe as train_mvs: Adam on V, U = QR(V), KL to the intact model at the final position, cosine lr to lr/20."""
    mu, texts = mu.to("cuda"), [t for t, _, _ in items]
    V = torch.nn.Parameter(V0.clone().to("cuda"))
    opt = torch.optim.Adam([V], lr=lr)
    teacher = torch.empty(len(texts), model.config.vocab_size)
    with torch.no_grad():
        for s in range(0, len(texts), 32):
            ids, mask, pos = encode(tok, texts[s:s + 32], "cuda")
            teacher[s:s + 32] = torch.log_softmax(last_logits(model, ids, mask, pos), -1).cpu()
    rng, kls = np.random.default_rng(seed), []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, 20.0)
        b = rng.choice(len(texts), batch, replace=False)
        opt.zero_grad(set_to_none=True)
        U = orthonormalize(V)
        Ud = U.detach().requires_grad_(True)
        ids, mask, pos = encode(tok, [texts[i] for i in b], "cuda")
        with residual_intervention(model, hook, "retain", Ud, mu):
            kl = kl_teacher_student(teacher[b].to("cuda"), last_logits(model, ids, mask, pos))
        (kl.sum() / batch).backward()
        U.backward(Ud.grad)
        opt.step()
        kls.append(kl.sum().item() / batch)
    return orthonormalize(V.detach()), dict(kl_last5_median=float(np.median(kls[-5:])))


ap = argparse.ArgumentParser()
ap.add_argument("--hooks", nargs="*", type=int, default=[19, 21, 23, 25])
ap.add_argument("--ranks", nargs="*", type=int, default=[1, 2, 4])
ap.add_argument("--steps", type=int, default=300)
a = ap.parse_args()
out = ROOT / "results/phase7/stage1/sweep"
out.mkdir(parents=True, exist_ok=True)
cfg = load_config()
model, tok, rev = load_model(cfg["model"], "cuda")
train, val = logic_items(tok)
intact = run_stats(model, val, tok)
for h, r in itertools.product(a.hooks, a.ranks):
    f = out / f"L_h{h}_r{r}.json"
    if f.exists():
        continue
    cfg["mvs"]["residual_index"] = h
    ref = get_reference(model, tok, cfg, rev, "cuda")
    torch.manual_seed(0)
    t0 = time.time()
    U, summ = fit_mvs(model, tok, train, ref["mu"], init_V(ref["Qm"], r, 0, "onmanifold"), h, a.steps)
    m = metrics(model, tok, val, h, U, ref["mu"].cuda(), intact)
    json.dump(dict(task="L", fmt="num_orig", hook=h, rank=r, train=dict(summ, seconds=time.time() - t0), val=m), open(f, "w"), indent=1)
    print(h, r, "kl %.4f  acc I/R/A %.3f/%.3f/%.3f" % (m["kl_retain"], m["acc_intact"], m["acc_retain"], m["acc_ablate"]), flush=True)
