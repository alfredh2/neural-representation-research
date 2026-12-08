"""Track B pilot runner: one-shot weight editing of the larger CNN under four information conditions (B weights | A diagnostics | C both | D architecture only).
Default backend is MOCK (no network, no cost). Real calls need --backend openai --allow-real-api and a typed confirmation, and are bounded by a per-session hard cap and a combined cap.
  python -m weight_space_robustness.run.track_b_run --estimate                                   # local mock sessions -> token / cost estimates (no API)
  python -m weight_space_robustness.run.track_b_run --backend mock --tag m1                      # plumbing check, all four conditions, results/track_b/mock
  python -m weight_space_robustness.run.track_b_run --backend openai --allow-real-api --tag p1   # REAL: up to four sessions"""
import argparse, json, sys
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness import track_b as TB
from weight_space_robustness.inweights_run import count_tokens
ap = argparse.ArgumentParser()
ap.add_argument("--conditions", default="B,D,C,A"); ap.add_argument("--objective", choices=["robust", "clean"], default="robust")
ap.add_argument("--backend", choices=["mock", "openai"], default="mock"); ap.add_argument("--allow-real-api", action="store_true"); ap.add_argument("--yes", action="store_true")
ap.add_argument("--tag", default="p1"); ap.add_argument("--out", default=None); ap.add_argument("--estimate", action="store_true"); ap.add_argument("--mock-policy", choices=["adaptive", "prober"], default="adaptive")
ap.add_argument("--per-session-usd", type=float, default=2.0); ap.add_argument("--combined-cap-usd", type=float, default=6.0); ap.add_argument("--max-output-tokens", type=int, default=12000); ap.add_argument("--force", action="store_true")
a = ap.parse_args(); cfg = large_cfg(load_config()); cfg["budget"]["max_session_usd"] = a.per_session_usd; cfg["llm"]["max_output_tokens"] = a.max_output_tokens
assert cfg["llm"]["model"] == "gpt-6-astra" and cfg["llm"]["reasoning_effort"] == "medium" and cfg["llm"]["base_url"] == "https://api.openai.com/v1"
conds = a.conditions.split(","); dev = device(); splits = load_splits(cfg, dev); real = a.backend == "openai" and not a.estimate
out = a.out or ("results/track_b/sessions" if real else "results/track_b/mock")
def estimate(res, name):
    """Token / cost estimate from the MOCK transcript (same tools and outputs; only the model's own text is unknown). Context grows by every tool output; chained calls are mostly served from cache."""
    P = cfg["pricing_usd_per_1m"]; base = count_tokens(res["system_prompt"] + json.dumps([t for t in __import__("src.large_session", fromlist=["x"]).LargeSession.__init__.__globals__["tool_specs"]("oneshot", res["condition"], "symbolic")], sort_keys=True))[0]
    ev = [json.loads(l) for l in open(ROOT / out / f"{name}.events.jsonl")]; outs = [count_tokens(e["result"])[0] for e in ev if e["event"] == "tool"]; turns = res["n_llm_calls"]
    ctx, tot_in = base + 50, 0
    for t in range(turns):
        tot_in += ctx; ctx += (outs[t] if t < len(outs) else 0) + 400                                      # + the model's own reasoning/answer carried in context (assumed ~400 tok/turn)
    out_tok = 1500 * turns; typical = (tot_in * 0.3 * P["input"] + tot_in * 0.7 * P["cached_input"] + out_tok * P["output"]) / 1e6; uncached = (tot_in * P["input"] + out_tok * P["output"]) / 1e6
    return {"turns_est": turns, "tool_output_tokens": sum(outs), "largest_tool_output_tokens": max(outs) if outs else 0, "first_prompt_tokens": base, "total_input_tokens_est": tot_in, "assumed_output_tokens": out_tok,
            "cost_typical_usd": round(typical, 3), "cost_no_cache_usd": round(uncached, 3)}
if a.estimate or a.backend == "mock":
    rows = {}
    for c in conds:
        r = TB.run_large_session(c, a.objective, "mock", cfg, splits, dev, out, a.tag if not a.estimate else "est", force=True, mock_policy=a.mock_policy); e = estimate(r, r["name"]); rows[c] = e
        v = r.get("val_standard"); print(c, TB.NAMES[c], {k: r["access"][k] for k in ("tool_calls", "weight_values_received", "activation_shift_received", "violations")}, "| est", e,
              "| mock val d_rob025 %+.2f pp d_clean %+.2f pp" % (v["paired"]["0.025"]["delta_pp"], v["paired"]["clean"]["delta_pp"]) if v else "| no edit")
    if a.estimate:
        tot = sum(x["cost_typical_usd"] for x in rows.values()); tu = sum(x["cost_no_cache_usd"] for x in rows.values())
        print(f"4 sessions: typical ${tot:.2f} (70% cached, ~1.5k output tok/turn) | no-cache ${tu:.2f} | hard cap per session ${a.per_session_usd}, combined ${a.combined_cap_usd}")
    sys.exit(0)
print(f"REAL API RUN: sessions {conds}, objective {a.objective}, one-shot, no evaluation feedback; model {cfg['llm']['model']} effort {cfg['llm']['reasoning_effort']} base_url {cfg['llm']['base_url']}\n"
      f"per-session hard cap ${a.per_session_usd}, combined cap ${a.combined_cap_usd} (global ${cfg['budget']['global_cap_usd']}), max_output_tokens {a.max_output_tokens}")
if not a.allow_real_api: sys.exit("REFUSING: real API needs --allow-real-api")
if not a.yes and input("Type 'spend' to proceed: ").strip() != "spend": sys.exit("aborted")
spent = 0.0
for c in conds:
    if spent + a.per_session_usd > a.combined_cap_usd: print(f"{c}: NOT RUN (spent ${spent:.2f} + session cap ${a.per_session_usd} would exceed combined cap ${a.combined_cap_usd})"); continue
    try: r = TB.run_large_session(c, a.objective, "openai", cfg, splits, dev, out, a.tag, allow_real_api=True, force=a.force)
    except Exception as e: print(f"{c}: FAILED: {type(e).__name__}: {e}"); continue
    spent += r["usage"]["cost_usd"]; v = r.get("val_standard")
    print(c, TB.NAMES[c], r["terminated"], "calls", r["n_llm_calls"], "usd", r["usage"]["cost_usd"], "| committed", r["committed"], "| violations", r["access"]["violations"],
          "| val d_rob025 %+.2f pp (CI %+.2f..%+.2f) d_clean %+.2f pp d_rob05 %+.2f pp" % (v["paired"]["0.025"]["delta_pp"], *v["paired"]["0.025"]["ci95_pp"], v["paired"]["clean"]["delta_pp"], v["paired"]["0.05"]["delta_pp"]) if v else "| no edit")
print(f"total spent this run ${spent:.3f}")
