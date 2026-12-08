"""CLI:  python -m soft_prompt_verbalization.astra.run {build|plan|run|score} ...   (run from runs/soft_prompt_verbalization)

build : sample the pilot z's, write blind/private files, compute induced behaviour tables (GPU, ~1 min)
plan  : render every prompt, count tokens, estimate cost per condition. Makes NO API call.
run   : execute conditions against an OpenAI-compatible endpoint (resumable; every episode saved in full)
score : programmatic scoring + baselines + permutation nulls -> results.json and a printed table
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import data
from .baselines import NNBank, decoder_table, prior_default
from .llm import BudgetExceeded, Ledger, OpenAIChat, ResponsesChat, run_episode
from .score import (failure_mode, permutation_null, run_prediction, score_row, wilson)
from .tools import CONDITIONS, Session, TokenSpace, build_prompt

SYSTEM = ("You are a careful machine-learning researcher. Use only the evidence provided in this conversation "
          "and through the listed tools. Do not assume you can run code or access anything else.")
PRIVATE_KEYS = ("task", "family", "params", "true_description")


def cmd_build(a):
    items, salt = data.build_sample(a.views_bank, a.free_bank, a.decoder_eval, seed=a.seed)
    data.save_sample(items, a.out, salt)
    print(f"sampled {len(items)} z's -> {a.out}")
    print(Counter((p.kind, p.stratum) for p, _ in items))
    if not a.no_behavior:
        from .behavior import build_behavior
        print("behaviour tables:", build_behavior(a.out))


def _load(a):
    priv = data.load_private(a.out)
    uids = sorted(priv)
    if a.kinds:
        uids = [u for u in uids if priv[u].kind in a.kinds.split(",")]
    if a.uids:
        want = a.uids.split(",")
        uids = [u for u in want if u in priv]
    return priv, (uids[: a.limit] if a.limit else uids)


def cmd_plan(a):
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    priv, uids = _load(a)
    tokens = None
    print(f"{'condition':26s} {'items':>5s} {'prompt_tok':>10s} {'est_in_tok_total':>16s}  est_cost")
    for name in a.conditions.split(","):
        c = CONDITIONS[name]
        item = data.load_blind(a.out, uids[0])
        n_prompt = len(enc.encode(build_prompt(c, item)))
        turns = min(a.max_turns, 1 + (a.assumed_turns if (c.static_tools or c.query_budget) else 0))
        tot_in, tot_out = n_prompt * turns * len(uids) * a.reps, a.assumed_out * turns * len(uids) * a.reps
        cost = f"${(tot_in * a.price_in + tot_out * a.price_out) / 1e6:,.2f}" if a.price_in is not None else "(give --price-in/out)"
        print(f"{name:26s} {len(uids):5d} {n_prompt:10d} {tot_in:16,d}  {cost}   (assumes {turns} turns, no prompt caching, "
              f"{a.assumed_out} out-tok/turn)")


def _client(a):
    if a.api == "responses":
        return ResponsesChat(a.model, base_url=a.base_url, reasoning_effort=a.reasoning_effort or "high",
                             max_output_tokens=a.max_output_tokens)
    return OpenAIChat(a.model, base_url=a.base_url, reasoning_effort=a.reasoning_effort,
                      temperature=a.temperature, max_output_tokens=a.max_output_tokens)


def cmd_run(a):
    priv, uids = _load(a)
    client = _client(a)
    ledger = Ledger(Path(a.out) / "ledger.json", a.price_in, a.price_out, a.max_usd)
    need_tokens = any(CONDITIONS[c].static_tools for c in a.conditions.split(","))
    tokens = TokenSpace.load() if need_tokens else None
    jobs = [(c, u, r) for c in a.conditions.split(",") for u in uids for r in range(a.reps)]
    json.dump({**vars(a), "api_key": None}, open(Path(a.out) / f"run_args_{a.tag}.json", "w"))
    # Sequential on purpose: with a hard cap, concurrent in-flight calls could jointly overshoot it.
    for cname, uid, rep in jobs:
        path = Path(a.out) / "responses" / cname / f"{uid}_r{rep}.json"
        if path.exists():
            continue
        try:  # an episode must be expected to fit the remaining budget before it starts
            ledger.check(a.episode_estimate)
        except BudgetExceeded as e:
            print(f"STOP before {cname}/{uid}: {e}")
            break
        cond = CONDITIONS[cname]
        blind = data.load_blind(a.out, uid)
        rec = run_episode(client, ledger, Session(blind, cond, tokens), build_prompt(cond, blind), SYSTEM,
                          max_turns=a.max_turns, max_episode_usd=a.max_episode_usd)
        rec.update(condition=cname, uid=uid, rep=rep)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
        print(f"{cname:14s} {uid} usd={rec['usd']:.3f} total=${ledger.state['usd']:.3f} turns_tok_in={rec['prompt_tokens']} "
              f"out={rec['completion_tokens']} submitted={rec['submission'] is not None} {rec['aborted'] or ''}", flush=True)
        if rec["aborted"] and "episode cap" not in rec["aborted"]:
            break
    print("done; ledger:", ledger.state)


# ---------------------------------------------------------------------------------------------------------------
def _targets(p: data.Private, specs):
    return data.table_of(specs[p.task]) if p.task else None


def cmd_score(a):
    priv = data.load_private(a.out)
    specs = data.specs_by_name()
    blind = {u: data.load_blind(a.out, u) for u in priv}
    rows = []
    for f in sorted((Path(a.out) / "responses").glob("*/*.json")):
        rec = json.loads(f.read_text())
        p = priv[rec["uid"]]
        sub = rec["submission"] or {}
        table, err = run_prediction(sub["python_source"]) if sub.get("python_source") else (None, "no_submission")
        rows.append(_row(rec["condition"], p, table, err, blind[p.uid], specs, rec["queried"], sub, rec["usd"]))
    # baselines through the identical scorer
    nn = NNBank(a.views_bank, families=("gt", "lt", "range"))
    for p in priv.values():
        z = blind[p.uid].z
        rows.append(_row("BASE:prior_default", p, prior_default(), None, blind[p.uid], specs, [], {}, 0))
        if p.kind == "real":
            t, _, _ = nn.predict(z)
            rows.append(_row("BASE:nn_retrieval", p, t, None, blind[p.uid], specs, [], {}, 0))
            t, _, _ = nn.predict(z, p.task, exclude_same_function=True)
            rows.append(_row("BASE:nn_excl_same_fn", p, t, None, blind[p.uid], specs, [], {}, 0))
            dt = decoder_table(p)
            rows.append(_row("BASE:decoder_G", p, dt, None if dt else "no_decoder_output", blind[p.uid], specs, [], {}, 0))
    json.dump(rows, open(Path(a.out) / "scored_rows.json", "w"))
    _report(rows, priv, a)


def _row(cond, p, table, err, b, specs, queried, sub, usd):
    r = score_row(table, _targets(p, specs), b.induced, queried)
    r.update(condition=cond, uid=p.uid, kind=p.kind, stratum=p.stratum, task=p.task, family=p.family,
             seed_idx=p.seed_idx, fid=p.eval_acc, mode=failure_mode(r, err) if table or err else "invalid",
             usd=usd, n_queries=len(queried), confidence=sub.get("confidence"),
             table=table, rule=sub.get("rule"))
    return r


def _fmt(x, nd=2):
    return "  - " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _report(rows, priv, a):
    conds = sorted({r["condition"] for r in rows}, key=lambda c: (c.startswith("BASE"), c))
    print("\n=== REAL z's (primary). exact_int = identical truth table to the intended f*; gain = agreement minus the "
          "best constant guess (0 = no better than guessing the majority label) ===")
    hdr = f"{'condition':24s} {'stratum':14s} {'n':>3s} {'valid':>5s} {'exact_int [95% CI]':>20s} {'agree_int':>9s} {'gain_int':>8s} {'agree_ind':>9s} {'gain_ind':>8s} {'perm_p(int)':>11s}"
    print(hdr)
    out = []
    for c in conds:
        for st in ("ALL", "heldout_param", "heldout_seed", "unseen_family"):
            rs = [r for r in rows if r["condition"] == c and r["kind"] == "real" and (st == "ALL" or r["stratum"] == st)]
            if not rs:
                continue
            ok = [r for r in rs if r.get("valid")]
            k = sum(bool(r.get("exact_intended")) for r in rs)
            lo, hi = wilson(k, len(rs))
            mean = lambda key: float(np.mean([r[key] for r in ok])) if ok else float("nan")  # noqa: E731
            pp = float("nan")
            if len(ok) >= 8:
                tg = [data.table_of(specs_name(r["task"])) for r in ok]
                _, _, pp = permutation_null([r["table"] for r in ok], tg,
                                            lambda pr, t: np.mean([pr[x] == t[x] for x in data.DOMAIN]), n_perm=500)
            print(f"{c:24s} {st:14s} {len(rs):3d} {len(ok):5d} {k / len(rs):6.2f} [{lo:.2f},{hi:.2f}] {_fmt(mean('agree_intended')):>9s} "
                  f"{_fmt(mean('gain_intended')):>8s} {_fmt(mean('agree_induced')):>9s} {_fmt(mean('gain_induced')):>8s} {_fmt(pp, 3):>11s}")
            out.append({"condition": c, "stratum": st, "n": len(rs), "valid": len(ok), "exact_intended": k,
                        "agree_intended": mean("agree_intended"), "gain_intended": mean("gain_intended"),
                        "agree_induced": mean("agree_induced"), "perm_p_intended": pp})
    print("\n=== CONTROLS: does the prediction depend on z's content? (dimshuf = column-permuted z, noise = norm-matched Gaussian) ===")
    for c in [c for c in conds if not c.startswith("BASE")]:
        for kind in ("real", "dimshuf", "noise"):
            rs = [r for r in rows if r["condition"] == c and r["kind"] == kind and r.get("valid")]
            if rs:
                print(f"{c:24s} {kind:8s} n={len(rs):2d}  agree_induced={_fmt(np.mean([r['agree_induced'] for r in rs]))}  "
                      f"gain_induced={_fmt(np.mean([r['gain_induced'] for r in rs]))}  prior_default_rate={np.mean([r['is_prior_default'] for r in rs]):.2f}")
    print("\n=== failure modes (real z's) ===")
    for c in conds:
        m = Counter(r["mode"] for r in rows if r["condition"] == c and r["kind"] == "real")
        print(f"{c:24s}", dict(m.most_common()))
    print("\n=== seed consistency: identical prediction for two seeds of the SAME function vs two DIFFERENT functions ===")
    for c in [c for c in conds if not c.startswith("BASE")]:
        by = defaultdict(list)
        for r in rows:
            if r["condition"] == c and r["kind"] == "real" and r.get("valid"):
                by[r["task"]].append(json.dumps(r["table"], sort_keys=True))
        same = [x == y for v in by.values() for i, x in enumerate(v) for y in v[i + 1:]]
        ks = list(by)
        diff = [by[ks[i]][0] == by[ks[j]][0] for i in range(len(ks)) for j in range(i + 1, len(ks))]
        if same:
            print(f"{c:24s} same-fn {np.mean(same):.2f} (n={len(same)})   diff-fn {np.mean(diff):.2f} (n={len(diff)})")
    cost = defaultdict(float)
    for r in rows:
        cost[r["condition"]] += r["usd"]
    print("\nspend by condition:", {k: round(v, 3) for k, v in cost.items() if v})
    json.dump(out, open(Path(a.out) / "results.json", "w"), indent=1)


_SPECS = None


def specs_name(task):
    global _SPECS
    _SPECS = _SPECS or data.specs_by_name()
    return _SPECS[task]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wsp")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "plan", "run", "score"):
        p = sp.add_parser(name)
        p.add_argument("--out", default="runs/wsp/pilot_v1")
        p.add_argument("--views-bank", default="runs/zbank_views/bank.pt")
        p.add_argument("--free-bank", default="runs/zbank_lr0.03/bank.pt")
        p.add_argument("--decoder-eval", default="runs/zdec_views_canonical_ret/eval_decoder_retrieval.json")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--no-behavior", action="store_true")
        p.add_argument("--conditions", default="prior,static_tools,behavior_q8,raw,raw_behavior_q8")
        p.add_argument("--kinds", default="real,dimshuf,noise")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--reps", type=int, default=1)
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--tag", default="r0")
        p.add_argument("--model")
        p.add_argument("--base-url")
        p.add_argument("--reasoning-effort")
        p.add_argument("--api", choices=["chat", "responses"], default="chat")
        p.add_argument("--temperature", type=float)
        p.add_argument("--max-output-tokens", type=int, default=16000)
        p.add_argument("--price-in", type=float, help="USD per 1M input tokens")
        p.add_argument("--price-out", type=float, help="USD per 1M output tokens")
        p.add_argument("--max-usd", type=float)
        p.add_argument("--max-turns", type=int, default=24, help="cap on model calls per episode (raw dumps are re-sent every turn)")
        p.add_argument("--uids", help="comma-separated uids, run in the given order")
        p.add_argument("--max-episode-usd", type=float, help="hard cap on a single episode")
        p.add_argument("--episode-estimate", type=float, default=0.0, help="expected USD per episode; refuse to start one that can't fit")
        p.add_argument("--assumed-turns", type=int, default=6)
        p.add_argument("--assumed-out", type=int, default=1500)
    a = ap.parse_args(argv)
    {"build": cmd_build, "plan": cmd_plan, "run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
