"""Pilot sample construction + blind/private separation for the weight-reading experiments.

The LLM harness may only ever see `Blind` (opaque uid, z, induced-behaviour table). Everything that
names the function (task, family, params, split, decoder text) lives in `Private` and is used only by
scoring and baselines. Behaviour tables are computed once with the real frozen model, so a "forward
pass" tool in the harness is a budgeted lookup that is exactly equal to running the model.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from soft_prompt_verbalization.synthetic.tasks import build_task_suite

BINARY_FAMILIES = ("gt", "lt", "range")  # views bank: piecewise is excluded (A/B/C alphabet would leak family)
DOMAIN = list(range(-30, 31))  # numeric domain shared by every pilot family


@dataclass
class Blind:
    uid: str
    z: np.ndarray                 # [16, 1536] float32
    induced: dict[int, str]       # x -> label the frozen model actually emits with this z


@dataclass
class Private:
    uid: str
    kind: str                     # real | dimshuf | noise
    stratum: str                  # heldout_param | heldout_seed | unseen_family | control
    task: str | None              # intended function name (None for noise controls)
    family: str | None
    params: dict | None
    seed_idx: int | None
    bank: str
    eval_acc: float | None
    source_uid: str | None = None  # for controls: the real item they were derived from
    decoder_text: str | None = None
    extra: dict = field(default_factory=dict)


def specs_by_name() -> dict:
    return {s.name: s for group in build_task_suite().values() for s in group}


def uid_for(salt: str, *parts) -> str:
    return hashlib.sha1((salt + "|" + "|".join(map(str, parts))).encode()).hexdigest()[:8]


def table_of(spec) -> dict[int, str]:
    return {x: spec.compute(x) for x in DOMAIN}


def dimension_shuffle(z: torch.Tensor, seed: int) -> torch.Tensor:
    """One column permutation shared by all 16 positions: keeps per-position norms, the Gram matrix
    between positions and the singular values, but destroys alignment with the embedding basis."""
    g = torch.Generator().manual_seed(seed)
    return z[:, torch.randperm(z.shape[1], generator=g)].clone()


def norm_matched_noise(z: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(z.shape, generator=g)
    return n / n.norm(dim=-1, keepdim=True) * z.norm(dim=-1, keepdim=True)


def _decoder_rows(path: str | None) -> dict[tuple[str, int], str]:
    if not path or not Path(path).exists():
        return {}
    rows = json.load(open(path))["rows"]
    return {(r["task"], r["seed_idx"]): r["decoded"] for split in rows.values() for r in split}


def _pick(cands, per_family, per_task, rng, decoder_keys):
    """Greedy: prefer z's the old decoder was evaluated on, <= per_task seeds per task."""
    rng.shuffle(cands)
    cands.sort(key=lambda r: (r["task"], r["seed_idx"]) not in decoder_keys)
    out, n_task, n_fam = [], {}, {}
    for r in cands:
        if n_fam.get(r["family"], 0) >= per_family or n_task.get(r["task"], 0) >= per_task:
            continue
        out.append(r)
        n_task[r["task"]] = n_task.get(r["task"], 0) + 1
        n_fam[r["family"]] = n_fam.get(r["family"], 0) + 1
    return out


def build_sample(views_bank: str, free_bank: str, decoder_eval: str | None, seed: int = 0,
                 min_fid: float = 0.9, n_param=(3, 2), n_seed=3, n_unseen=6, n_control=4):
    """Returns (list[(Private, z)]). Strata:
    heldout_param : views bank, params the decoder/NN bank never saw (n_param = (tasks per family, seeds per task))
    heldout_seed  : views bank train tasks, seeds 6,7 (the decoder's best case; n_seed per family)
    unseen_family : free bank, absgt (held-out family) and gt_and_mod (held-out composition); n_unseen each
    controls      : dimshuf + noise derived from real items
    """
    rng = random.Random(seed)
    salt = hashlib.sha1(f"wsp-{seed}-{rng.random()}".encode()).hexdigest()[:12]
    dec = _decoder_rows(decoder_eval)
    dec_keys = set(dec)
    vb = torch.load(views_bank, map_location="cpu", weights_only=False)
    fb = torch.load(free_bank, map_location="cpu", weights_only=False)
    ok = lambda r: r["eval_acc"] >= min_fid  # noqa: E731

    sel: list[tuple[str, dict, str]] = []
    cands = [r for r in vb if r["split"] == "heldout_param" and r["family"] in BINARY_FAMILIES and ok(r)]
    sel += [("heldout_param", r, "views") for r in _pick(cands, n_param[0] * n_param[1], n_param[1], rng, dec_keys)]
    cands = [r for r in vb if r["split"] == "train" and r["seed_idx"] in (6, 7)
             and r["family"] in BINARY_FAMILIES and ok(r)]
    sel += [("heldout_seed", r, "views") for r in _pick(cands, n_seed, 1, rng, dec_keys)]
    for fam in ("absgt", "gt_and_mod"):
        cands = [r for r in fb if r["family"] == fam and ok(r)]
        sel += [("unseen_family", r, "free") for r in _pick(cands, n_unseen, 2, rng, dec_keys)]

    items: list[tuple[Private, torch.Tensor]] = []
    for stratum, r, bank in sel:
        uid = uid_for(salt, "real", r["task"], r["seed_idx"], bank)
        items.append((Private(uid, "real", stratum, r["task"], r["family"], r["params"], r["seed_idx"],
                              bank, r["eval_acc"], decoder_text=dec.get((r["task"], r["seed_idx"]))), r["z"].float()))
    by_stratum: dict[str, list] = {}
    for p, z in items:
        by_stratum.setdefault(p.stratum, []).append((p, z))
    for stratum, group in by_stratum.items():
        for p, z in rng.sample(group, min(n_control, len(group))):
            uid = uid_for(salt, "dimshuf", p.uid)
            items.append((Private(uid, "dimshuf", "control", p.task, p.family, p.params, p.seed_idx, p.bank,
                                  None, source_uid=p.uid, extra={"source_stratum": stratum}),
                          dimension_shuffle(z, rng.randrange(2**31))))
    for p, z in rng.sample([x for x in items if x[0].kind == "real"], 6):
        uid = uid_for(salt, "noise", p.uid)
        items.append((Private(uid, "noise", "control", None, None, None, None, p.bank, None, source_uid=p.uid),
                      norm_matched_noise(z, rng.randrange(2**31))))
    rng.shuffle(items)  # presentation order is random, independent of stratum
    return items, salt


def save_sample(items, out_dir: str | Path, salt: str):
    out = Path(out_dir)
    (out / "z").mkdir(parents=True, exist_ok=True)
    for p, z in items:
        np.save(out / "z" / f"{p.uid}.npy", z.numpy().astype(np.float32))
    json.dump({"salt": salt, "items": [asdict(p) for p, _ in items]}, open(out / "private.json", "w"), indent=1)


def load_private(out_dir: str | Path) -> dict[str, Private]:
    d = json.load(open(Path(out_dir) / "private.json"))
    return {i["uid"]: Private(**i) for i in d["items"]}


def load_blind(out_dir: str | Path, uid: str) -> Blind:
    out = Path(out_dir)
    z = np.load(out / "z" / f"{uid}.npy")
    beh = json.load(open(out / "behavior" / f"{uid}.json"))
    return Blind(uid, z, {int(k): v for k, v in beh["induced"].items()})
