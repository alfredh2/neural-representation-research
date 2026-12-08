"""Tool-free single-prompt in-context experiment. Default backend is MOCK (no network, no cost).
  python -m weight_space_robustness.run.run_inweights --dry-run                                   # write prompt + token/cost estimate, no call
  python -m weight_space_robustness.run.run_inweights --backend mock --mock-response-file R.txt   # full pipeline on a canned reply
  python -m weight_space_robustness.run.run_inweights --backend openai --allow-real-api --tag w1  # REAL: one call, typed confirmation"""
import argparse, json, sys
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness import inweights_run as R

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["mock", "openai"], default="mock"); ap.add_argument("--allow-real-api", action="store_true"); ap.add_argument("--yes", action="store_true")
ap.add_argument("--mock-response-file"); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="w1"); ap.add_argument("--out", default=R.OUT)
ap.add_argument("--max-session-usd", type=float, default=2.0); ap.add_argument("--max-output-tokens", type=int, default=24000); ap.add_argument("--effort"); ap.add_argument("--model")
ap.add_argument("--force", action="store_true"); ap.add_argument("--variant", choices=["real", "noweights", "shuffled"], default="real"); ap.add_argument("--shuffle-seed", type=int, default=12345); ap.add_argument("--objective", choices=["robust", "clean", "clean_forced"], default="robust")
a = ap.parse_args(); cfg = load_config()
cfg["budget"]["max_session_usd"] = a.max_session_usd; cfg["llm"]["max_output_tokens"] = a.max_output_tokens
if a.model: cfg["llm"]["model"] = a.model
if a.effort: cfg["llm"]["reasoning_effort"] = a.effort
if a.dry_run:
    from weight_space_robustness.models import load_checkpoint; from weight_space_robustness.patching import PatchLimits; from weight_space_robustness.inweights import build_prompt
    m, _ = load_checkpoint(ROOT / f"checkpoints/baseline_seed{a.seed}.pt", cfg, "cpu"); sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    from weight_space_robustness.inweights import shuffle_state; sd = shuffle_state(sd, a.shuffle_seed) if a.variant == "shuffled" else sd
    s, u, n = build_prompt(sd, PatchLimits.from_cfg(cfg["patch_limits"]), variant=a.variant, objective=a.objective); t, how = R.count_tokens(s + "\n" + u)
    print(f"prompt: {len(s)+len(u):,} chars, {n:,} parameters, ~{t:,} input tokens ({how}); worst case ${R.worst_case(cfg, t):.2f} vs session cap ${a.max_session_usd}"); sys.exit(0)
if a.backend == "openai":
    if not a.allow_real_api: sys.exit("REFUSING: real API needs --allow-real-api")
    print(f"REAL API RUN (ONE call, no tools, no retry): model={cfg['llm']['model']} effort={cfg['llm']['reasoning_effort']} base_url={cfg['llm']['base_url']} "
          f"session cap ${a.max_session_usd} (global ${cfg['budget']['global_cap_usd']}), max_output_tokens={a.max_output_tokens}")
    if not a.yes and input("Type 'spend' to proceed: ").strip() != "spend": sys.exit("aborted")
mock_text = open(a.mock_response_file).read() if a.mock_response_file else ""
splits = load_splits(cfg, device())
try: res = R.run_inweights(a.seed, cfg, splits, device(), a.backend, mock_text, a.out, a.tag, a.allow_real_api, force=a.force, variant=a.variant, shuffle_seed=a.shuffle_seed, objective=a.objective)
except (FileExistsError, ValueError, R.BudgetExceeded) as e: sys.exit(str(e))
keys = ("status", "failure", "backend", "model", "n_llm_calls", "est_input_tokens", "actual_input_tokens", "actual_output_tokens", "actual_reasoning_tokens", "cost_usd", "constraint_clean_drop_ok")
print(json.dumps({k: res.get(k) for k in keys}, indent=1, default=float))
if "clean_compare" in res:
    c = res["clean_compare"]; print("val clean %+.2f pp (95%% CI %+.2f..%+.2f, McNemar p=%.3f; fixed %d / broken %d) | CE %+.4f | strong robust %s" % (c["d_acc"]*100, c["d_acc_ci95"][0]*100, c["d_acc_ci95"][1]*100, c["mcnemar_p"], c["fixed"], c["broken"], c["d_ce"], {str(k): round(v*100, 2) for k, v in res["robust_delta"]["robust_strong"].items() if 0 < k <= 0.1}))
elif "delta" in res:
    d = res["delta"]; print("val delta clean %.2f pp | strong robust %s | min-eps median %+.4f" % (d["clean"]*100, {str(k): round(v*100, 2) for k, v in d["robust_strong"].items() if 0 < k <= 0.1}, d["min_eps_median"]))
