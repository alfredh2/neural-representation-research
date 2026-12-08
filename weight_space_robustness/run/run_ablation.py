"""Weight-access ablation runner. Default backend is MOCK (no network, no cost). A real run needs --backend openai --allow-real-api and a typed confirmation.
  python -m weight_space_robustness.run.run_ablation --condition A --edit symbolic --backend mock --out results/ablation_mock
  python -m weight_space_robustness.run.run_ablation --condition C --edit symbolic --backend openai --allow-real-api --tag p1 --max-session-usd 1.5
  python -m weight_space_robustness.run.run_ablation --heuristic --seed 0                      # deterministic diagnostics-only baseline (no API)"""
import argparse, json, sys
from weight_space_robustness.config import load_config, device
from weight_space_robustness.data import load_splits
from weight_space_robustness import ablation

ap = argparse.ArgumentParser()
ap.add_argument("--condition", choices=["A", "B", "C"]); ap.add_argument("--heuristic", action="store_true")
ap.add_argument("--edit", choices=["symbolic", "numeric"], default="symbolic"); ap.add_argument("--protocol", choices=["feedback", "oneshot"], default="feedback")
ap.add_argument("--backend", choices=["mock", "openai"], default="mock"); ap.add_argument("--mock-policy", choices=["adaptive", "prober"], default="adaptive")
ap.add_argument("--allow-real-api", action="store_true"); ap.add_argument("--yes", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default=None); ap.add_argument("--out", default=ablation.ABL_OUT)
ap.add_argument("--report", choices=["val", "test"], default="val", help="split for the final matched report; default val (test is NOT touched)")
ap.add_argument("--max-session-usd", type=float); ap.add_argument("--effort"); ap.add_argument("--model"); ap.add_argument("--force", action="store_true")
a = ap.parse_args(); cfg = load_config()
if a.model: cfg["llm"]["model"] = a.model
if a.effort: cfg["llm"]["reasoning_effort"] = a.effort
if a.max_session_usd is not None: cfg["budget"]["max_session_usd"] = a.max_session_usd
if not a.heuristic and not a.condition: sys.exit("need --condition A|B|C or --heuristic")
tag = a.tag or ("h0" if a.heuristic else "r0")
if a.backend == "openai" and not a.heuristic:
    if not a.allow_real_api: sys.exit("REFUSING: real API needs --allow-real-api")
    b = cfg["budget"]
    print(f"REAL API RUN: model={cfg['llm']['model']} effort={cfg['llm']['reasoning_effort']} condition={a.condition} edit={a.edit} protocol={a.protocol} "
          f"session cap ${b['max_session_usd']} (global ${b['global_cap_usd']}), max_turns={cfg['llm']['max_turns']}")
    if not a.yes and input("Type 'spend' to proceed: ").strip() != "spend": sys.exit("aborted")
dev = device(); splits = load_splits(cfg, dev)
try:
    res = (ablation.run_symbolic_heuristic(a.seed, cfg, splits, dev, a.out, tag, a.force, report=a.report) if a.heuristic else
           ablation.run_ablation_session(a.condition, a.edit, a.protocol, a.backend, a.seed, cfg, splits, dev, a.out, tag, a.allow_real_api, mock_policy=a.mock_policy, force=a.force, report=a.report))
except FileExistsError as e: sys.exit(str(e))
ac = res.get("access", {})
brief = {"method": res["method"], "selected": res["selected"], "terminated": res.get("terminated"), "calls": res["n_llm_calls"], "usd": res["usage"].get("cost_usd"), "dev_evals": res["evals_used"],
         "delta_clean": round(res["delta"]["clean"], 4), "delta_robust_strong": {str(k): round(v, 4) for k, v in res["delta"]["robust_strong"].items()},
         "n_changed": res["edit"]["n_changed"] if res["edit"] else 0, "weight_floats": ac.get("weight_floats_retrieved"), "shifts_received": ac.get("activation_shift_received"), "violations": ac.get("violations")}
print(json.dumps(brief, indent=1, default=float))
