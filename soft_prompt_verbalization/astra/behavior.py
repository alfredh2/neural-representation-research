"""Induced behaviour of every pilot z under the real frozen Qwen (the only GPU step).

Reuses SoftPromptLM exactly as `evaluate.accuracy` does: same ChatML scaffold, teacher-forced candidate
log-probs, argmax over {"0","1"}, float32. Output per z: label for each x in -30..30 plus logprobs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data import DOMAIN, specs_by_name

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def induced_table(model, z: torch.Tensor, spec, batch_size: int = 64):
    cands = ["0", "1"]
    cand_ids = model.candidate_token_ids(cands)
    z = z.to(model.device).float()
    labels, lps = {}, []
    with torch.no_grad():
        for s in range(0, len(DOMAIN), batch_size):
            xs = DOMAIN[s:s + batch_size]
            pre = [model.build_prefix_embeds("soft", spec.format_input(x), z=z) for x in xs]
            lp = model.candidate_logprobs(pre, cand_ids).float().cpu()
            for x, row in zip(xs, lp):
                labels[x] = cands[int(row.argmax())]
                lps.append(row.tolist())
    return labels, lps


def build_behavior(out_dir: str | Path, model_name: str = MODEL):
    from soft_prompt_verbalization.synthetic.model import SoftPromptLM

    out = Path(out_dir)
    (out / "behavior").mkdir(exist_ok=True)
    private = json.load(open(out / "private.json"))["items"]
    spec = specs_by_name()["gt_0"]  # only used for the prompt format ("x = n"); the label comes from the model
    model = SoftPromptLM(model_name, n_soft_tokens=16)
    for it in private:
        path = out / "behavior" / f"{it['uid']}.json"
        if path.exists():
            continue
        z = torch.from_numpy(np.load(out / "z" / f"{it['uid']}.npy"))
        labels, lps = induced_table(model, z, spec)
        json.dump({"induced": labels, "logprobs": lps}, open(path, "w"))
    return len(private)
