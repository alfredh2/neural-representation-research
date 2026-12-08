"""Non-LLM predictors scored by the exact same scorer as the LLM, on the exact same z's.

prior_default     : the constant guess "x > 0" (what an uninformed reader most plausibly writes)
nn_retrieval      : copy the intended function of the nearest z (cosine, flattened) in a reference bank.
                    `exclude_same_function=True` removes every bank z of the item's own task => forces generalization.
decoder_G         : the existing learned decoder's text for this exact (task, seed), parsed with the project's own
                    parse_description and rendered to a truth table. Only exists for z's G was evaluated on.
"""

from __future__ import annotations

import numpy as np
import torch

from soft_prompt_verbalization.synthetic.tasks import _build, parse_description

from .data import DOMAIN, Private, specs_by_name, table_of


def prior_default() -> dict[int, str]:
    return {x: ("1" if x > 0 else "0") for x in DOMAIN}


def _unit(z) -> np.ndarray:
    v = np.asarray(z, dtype=np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


class NNBank:
    def __init__(self, bank_path: str, splits=("train",), seeds_exclude=(6, 7), families=None):
        recs = torch.load(bank_path, map_location="cpu", weights_only=False)
        recs = [r for r in recs if r["split"] in splits and r["seed_idx"] not in seeds_exclude
                and (families is None or r["family"] in families) and r["eval_acc"] >= 0.9]
        self.tasks = [r["task"] for r in recs]
        self.M = np.stack([_unit(r["z"]) for r in recs])
        self.specs = specs_by_name()

    def predict(self, z, exclude_task: str | None = None, exclude_same_function=False):
        sims = self.M @ _unit(z)
        if exclude_same_function and exclude_task:
            sims = np.where(np.array([t == exclude_task for t in self.tasks]), -2.0, sims)
        j = int(np.argmax(sims))
        return table_of(self.specs[self.tasks[j]]), self.tasks[j], float(sims[j])


def decoder_table(p: Private) -> dict[int, str] | None:
    if not p.decoder_text:
        return None
    parsed = parse_description(p.decoder_text)
    if parsed is None:
        return None
    try:
        spec = _build(parsed["family"], parsed["params"])
    except Exception:  # noqa: BLE001
        return None
    if not (spec.domain and isinstance(spec.domain[0][0], int)):
        return None
    t = table_of(spec)
    return t if set(t.values()) <= {"0", "1"} else None  # piecewise (A/B/C) cannot be compared on a binary task
