"""LLM weight-editing runs. Default backend is MOCK (no network, no cost). A real run needs --backend openai --allow-real-api and a typed confirmation.
  python -m weight_space_robustness.run.run_llm_editing --mode oneshot --backend mock --seed 0
  python -m weight_space_robustness.run.run_llm_editing --mode feedback --backend openai --allow-real-api --seed 0 --tag pilot"""
import argparse, json, sys
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.experiments import run_llm_session

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["oneshot", "feedback", "interpret"], required=True)
ap.add_argument("--backend", choices=["mock", "openai"], default="mock")
ap.add_argument("--allow-real-api", action="store_true"); ap.add_argument("--yes", action="store_true", help="skip typed confirmation")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="r0"); ap.add_argument("--out", default="results/llm")
ap.add_argument("--model"); ap.add_argument("--effort"); ap.add_argument("--max-session-usd", type=float); ap.add_argument("--max-evals", type=int)
ap.add_argument("--force", action="store_true", help="rerun even if a result for this seed/tag exists (default: resume = skip)")
a = ap.parse_args(); cfg = load_config()
if a.model: cfg["llm"]["model"] = a.model
if a.effort: cfg["llm"]["reasoning_effort"] = a.effort
if a.max_session_usd is not None: cfg["budget"]["max_session_usd"] = a.max_session_usd
if a.max_evals is not None: cfg["budget"]["max_evals"] = a.max_evals
dest = ROOT / a.out / f"llm_{a.mode}_seed{a.seed}_{a.tag}.json"
if dest.exists() and not a.force: print(f"exists, skipping (resume): {dest}"); sys.exit(0)
if a.backend == "openai":
    if not a.allow_real_api: sys.exit("REFUSING: real API needs --allow-real-api")
    b = cfg["budget"]
    print(f"REAL API RUN: model={cfg['llm']['model']} effort={cfg['llm']['reasoning_effort']} session cap ${b['max_session_usd']} (global cap ${b['global_cap_usd']}), "
          f"max_turns={cfg['llm']['max_turns']}, max_output_tokens/call={cfg['llm']['max_output_tokens']}")
    if not a.yes and input("Type 'spend' to proceed: ").strip() != "spend": sys.exit("aborted")
dev = device(); splits = load_splits(cfg, dev)
res = run_llm_session(a.mode, a.backend, a.seed, cfg, splits, dev, ROOT / a.out, a.tag, allow_real_api=a.allow_real_api)
brief = {k: res.get(k) for k in ("method", "backend", "selected", "terminated", "n_llm_calls", "usage", "status", "constraint_clean_drop_ok")}
if "delta" in res: brief["delta_clean"] = round(res["delta"]["clean"], 4); brief["delta_robust_standard"] = {k: round(v, 4) for k, v in res["delta"]["robust_standard"].items()}; brief["n_changed"] = res["edit"]["n_changed"] if res["edit"] else 0
print(json.dumps(brief, indent=1, default=float))
