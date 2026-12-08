"""Track A pilot runner: Astra predicts edit effects for ONE checkpoint's evaluation set under conditions real / shuffled / noweights, one call each (no tools, no retry, no feedback).
Reads ONLY results/track_a/eval_set_ckpt{S}.json (items: id + edit list) and the checkpoint. It never opens the hidden outcome files.
  python -m weight_space_robustness.run.track_a_run --dry-run                                  # prompts + token/worst-case estimates, no call
  python -m weight_space_robustness.run.track_a_run --backend mock                             # plumbing check with zero predictions
  python -m weight_space_robustness.run.track_a_run --backend openai --allow-real-api --tag p1 # REAL: 3 calls, combined cap, typed confirmation"""
import argparse, json, sys
from weight_space_robustness.config import load_config, ROOT
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness.inweights import shuffle_state
from weight_space_robustness import predict as P
from weight_space_robustness.inweights_run import count_tokens, worst_case
from weight_space_robustness.llm_client import Budget, Ledger, BudgetExceeded, BackendError

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["mock", "openai"], default="mock"); ap.add_argument("--allow-real-api", action="store_true"); ap.add_argument("--yes", action="store_true"); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--ckpt", type=int, default=0); ap.add_argument("--tag", default="p1"); ap.add_argument("--out", default="results/track_a/runs")
ap.add_argument("--conditions", default="real,shuffled,noweights"); ap.add_argument("--combined-cap-usd", type=float, default=4.0); ap.add_argument("--max-output-tokens", type=int, default=12000)
ap.add_argument("--batch-size", type=int, default=27); ap.add_argument("--shuffle-seed", type=int, default=12345); ap.add_argument("--force", action="store_true")
a = ap.parse_args(); cfg = load_config(); cfg["llm"]["max_output_tokens"] = a.max_output_tokens; cfg["budget"]["max_session_usd"] = a.combined_cap_usd
assert cfg["llm"]["model"] == "gpt-6-astra" and cfg["llm"]["reasoning_effort"] == "medium" and cfg["llm"]["base_url"] == "https://api.openai.com/v1"
items = json.loads((ROOT / f"results/track_a/eval_set_ckpt{a.ckpt}.json").read_text())["items"]
m, _ = load_checkpoint(ROOT / f"checkpoints/baseline_seed{a.ckpt}.pt", cfg, "cpu"); sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
views = {"real": sd, "shuffled": shuffle_state(sd, a.shuffle_seed), "noweights": sd}; conds = a.conditions.split(",")
batches = [items[i:i + a.batch_size] for i in range(0, len(items), a.batch_size)]; assert len(batches) == 1, "pilot = ONE call per condition (27 items)"
est = {}
for v in conds:
    s, u, _ = P.build_predict_prompt(views[v], items, v); t, how = count_tokens(s + "\n" + u); est[v] = (t, worst_case(cfg, t))
tot = sum(w for _, w in est.values())
print(f"checkpoint {a.ckpt}: {len(items)} interventions, 1 call per condition, {conds}; model {cfg['llm']['model']} effort {cfg['llm']['reasoning_effort']} max_output_tokens {a.max_output_tokens}")
for v, (t, w) in est.items(): print(f"  {v:10s} ~{t:,} input tokens ({how}); worst case ${w:.3f}")
print(f"  sum of worst cases ${tot:.3f} vs combined cap ${a.combined_cap_usd} (global cap ${cfg['budget']['global_cap_usd']})")
if tot > a.combined_cap_usd: sys.exit(f"STOP: sum of worst-case costs ${tot:.2f} exceeds the combined cap ${a.combined_cap_usd}; no calls made")
if a.dry_run: sys.exit(0)
real = a.backend == "openai"
if real:
    if not a.allow_real_api: sys.exit("REFUSING: real API needs --allow-real-api")
    print(f"REAL API RUN: {len(conds)} calls, no tools, no retry, base_url {cfg['llm']['base_url']}")
    if not a.yes and input("Type 'spend' to proceed: ").strip() != "spend": sys.exit("aborted")
shared = Budget(cfg, Ledger(ROOT / "results/api_ledger.json", cfg["budget"]["global_cap_usd"]) if real else None)
zero = lambda v, b: "```json\n" + json.dumps({"predictions": [{"id": i["id"], "clean_delta_pp": 0, "robust025_delta_pp": 0, "robust05_delta_pp": 0, "confidence_clean": .5, "confidence_robust": .5, "evidence": []} for i in b]}) + "\n```"
for v in conds:
    try: r = P.run_predictions(items, views[v], v, cfg, a.backend, None if real else zero, a.batch_size, a.out, a.tag, a.allow_real_api, force=a.force, budget=shared, combined_cap_usd=a.combined_cap_usd)
    except (BudgetExceeded, BackendError, FileExistsError) as e: print(f"{v}: NOT RUN / FAILED: {e}"); continue
    b = r["batches"][0]; print(f"{v}: {b['status']} ({b.get('response_status')}), parsed {len(r['preds'])}/{len(items)}, issues {len(r['issues'])}, usage {b.get('usage')}, cost ${r['total_cost_usd']}")
print("shared budget:", shared.summary(), "| ledger:", shared.ledger.state if shared.ledger else None)
