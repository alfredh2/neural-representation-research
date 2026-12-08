"""Select the evaluation subset of the FINAL pool: stratified by the measured robust@0.025 label (up / same / down), equal n per label (n = min(20, smallest label count)), uniform random within label, fixed seed.
Selection uses MEASURED outcomes (to balance the label mixture) and never any model's predictions. Writes results/track_a/eval_set_ckpt{S}.json (items only, no outcomes).
  python -m weight_space_robustness.run.track_a_select"""
import json, random, collections
from weight_space_robustness.config import ROOT
d = ROOT / "results/track_a"
for cs in (0, 1, 2):
    its = json.loads((d / f"items_final_ckpt{cs}.json").read_text()); o = json.loads((d / "hidden" / f"outcomes_final_ckpt{cs}_PRIVATE.json").read_text())["outcomes"]
    byl = collections.defaultdict(list)
    for i, r in zip(its["items"], o):
        assert i["id"] == r["id"]
        if not r.get("rejected"): byl[r["l_rob025"]].append(i)
    n = min(20, *(len(byl[l]) for l in ("up", "same", "down"))); rng = random.Random(7 + cs); sel = []
    for l in ("up", "same", "down"): sel += rng.sample(byl[l], n)
    rng.shuffle(sel); (d / f"eval_set_ckpt{cs}.json").write_text(json.dumps({"meta": {**its["meta"], "selection": f"stratified by measured robust@0.025 label, n={n} per label, seed {7+cs}", "n": len(sel), "pool": len(its["items"])}, "items": sel}))
    print(f"ckpt{cs}: pool {len(its['items'])}, label counts {({l: len(v) for l, v in byl.items()})}, selected {len(sel)} ({n} per label); families {dict(collections.Counter(i['family'] for i in sel))}")
