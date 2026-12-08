"""Re-run the experiments behind the report, then rebuild results/*.json and figures/.

  python scripts/reproduce_results.py --summarize-only          # rebuild results/ and figures/ from existing runs/
  python scripts/reproduce_results.py --study logical_subspaces # run one study (GPU), then summarize
  python scripts/reproduce_results.py --dry-run                 # print every command
  python scripts/reproduce_results.py --paid                    # also run the steps that call the OpenAI API

Every command runs from runs/<study>/ (override the parent with RUNS_DIR), so all relative paths below resolve there.
Steps that call a paid API are skipped unless --paid is given; they need OPENAI_API_KEY and have hard spending caps.
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("RUNS_DIR", REPO / "runs")).resolve()
PAID = "paid"

# ------------------------------------------------------------------ Study I: soft-prompt verbalization
VIEW_TASKS = ("gt_-20,gt_-16,gt_-13,gt_-9,gt_-5,gt_-1,gt_1,gt_5,gt_9,gt_13,gt_16,gt_20,lt_-20,lt_-16,lt_-13,lt_-9,lt_-5,lt_-1,lt_1,lt_5,lt_9,"
              "lt_13,lt_16,lt_20,range_-24_-20,range_-24_-4,range_-20_0,range_-16_0,range_-12_8,range_-8_8,range_-4_12,range_0_12,range_4_16,"
              "range_8_16,range_12_24,range_16_28,piecewise_-20_-16,piecewise_-20_4,piecewise_-16_-12,piecewise_-16_12,piecewise_-12_0,"
              "piecewise_-12_20,piecewise_-8_8,piecewise_-4_4,piecewise_-4_24,piecewise_4_8,piecewise_8_12,piecewise_12_20,gt_-18,gt_-6,gt_6,"
              "gt_18,lt_-18,lt_-6,lt_6,lt_18,range_-24_-12,range_-12_4,range_0_20,range_16_24,piecewise_-20_-8,piecewise_-12_-4,piecewise_-4_16,"
              "piecewise_12_24")
ASTRA_UIDS = "10b995e6,b0359b02,7fd49d00,59c19ff4,9d7043a3,b3943b8a,e11c6b0e,6efb9a4c,b8aac982,14a12c29,a630f4cd,5b1fb085,26321fbb,0c6253bc,67014314,b1329ca2".split(",")
ASTRA = "--model gpt-6-astra --api responses --reasoning-effort high --max-output-tokens 12000 --price-in 10 --price-out 50 --max-usd 20"
COMP = "--dataset data/compositional/compositional_functions.jsonl.gz --n 100000 --support teaching --identifiable-only --sizes 8,12,16,32 --records 40"
LARGE, VOCAB, LIB = "data/behaviors/large_qwen35_9b.json", "data/behaviors/vocab_qwen35_9b.json", "data/behaviors/library_qwen35_9b.json"
SP = "soft_prompt_verbalization"
SOFT_PROMPT = [
    # synthetic numeric functions: per-task z banks, z -> text decoders, executor ceiling (Qwen2.5-1.5B carrier)
    f"{SP}.synthetic.build_zbank --out runs/zbank_lr0.03 --seeds-train 3 --seeds-heldout 2 --steps 500 --lr 0.03",
    f"{SP}.synthetic.build_zbank --out runs/zbank_views --seeds-train 8 --seeds-heldout 8 --steps 500 --lr 0.03 --tasks {VIEW_TASKS}",
    f"{SP}.synthetic.train_zdecoder --bank runs/zbank_lr0.03/bank.pt --run-name zdec_step1 --steps 3000 --n-val-tasks 15 --eval-every 250",
    f"{SP}.synthetic.train_zdecoder --bank runs/zbank_views/bank.pt --run-name zdec_views_canonical_ret --mode canonical --steps 2000 "
    "--heldout-seeds 6,7 --n-val-tasks 8 --eval-every 100 --eval-checkpoint decoder_retrieval.pt",
    f"{SP}.synthetic.oracle_check --models Qwen/Qwen2.5-1.5B-Instruct --protocols direct",
    f"{SP}.synthetic.oracle_check --models Qwen/Qwen3.5-4B,Qwen/Qwen3.5-9B --protocols cot --dtype bfloat16 --batch-size 64 --gen-batch-size 8 "
    "--n-tasks 66 --task-sample spread --include-heldout --max-new-tokens 640 --tag tight_fixed",
    # natural-language behaviours: targets from Qwen3.5-9B, soft prompts on a Qwen3-4B carrier (800 steps), descriptions by an API proposer
    f"{SP}.run.collect_behaviors --model Qwen/Qwen3.5-9B --test-n 128 --out {LARGE}",
    f"{SP}.run.audit_vocab --out data/behaviors/vocab_drop.json",
    f"{SP}.run.collect_behaviors --model Qwen/Qwen3.5-9B --vocab-drop data/behaviors/vocab_drop.json --out {VOCAB}",
    f"{SP}.run.collect_behaviors --model Qwen/Qwen3.5-9B --library --out {LIB}",
    f"{SP}.run.behavior_soft_prompt --data {LARGE} --steps 800 --out results/behaviors/large_soft_prompt.json",
    *[f"{SP}.run.behavior_soft_prompt --data {LARGE} --steps 800 --sizes 1024 --seed-offset {o} --out results/behaviors/large_soft_prompt_{t}.json"
      for t, o in (("seedA", 1), ("seedB", 2), ("s41", 41), ("s53", 53))],
    f"{SP}.run.behavior_soft_prompt --data {VOCAB} --steps 800 --sizes 256,1024 --out results/behaviors/vocab_soft_prompt.json",
    f"{SP}.run.behavior_soft_prompt --data {VOCAB} --steps 800 --sizes 1024 --seed-offset 1 --save-z results/behaviors/vocab_z_seedA.pt "
    "--out results/behaviors/vocab_soft_prompt_seedA.json",
    *[f"{SP}.run.behavior_soft_prompt --data {VOCAB} --steps 800 --sizes 1024 --seed-offset {o} --out results/behaviors/vocab_soft_prompt_{t}.json"
      for t, o in (("seedB", 2), ("s41", 41), ("s53", 53), ("s67", 67), ("s79", 79), ("s97", 97))],
    (PAID, f"{SP}.run.eval_behaviors --data {LARGE} --descriptions results/behaviors/large_descriptions.json --scores results/behaviors/large_scores.json"),
    (PAID, f"{SP}.run.eval_behaviors --data {LARGE} --sizes 256,512,1024 --samples 4 --descriptions results/behaviors/large_descriptions_rep.json "
           "--scores results/behaviors/large_scores_rep.json"),
    (PAID, f"{SP}.run.eval_behaviors --data {VOCAB} --sizes 1024 --samples 2 --shift-notice --descriptions results/behaviors/vocab_descriptions.json "
           "--scores results/behaviors/vocab_scores.json"),
    (PAID, f"{SP}.run.program_readout --data {VOCAB} --sources raw --sizes 256,1024 --shift-notice --out results/behaviors/vocab_program_readout.json"),
    (PAID, f"{SP}.run.program_readout --data {VOCAB} --sources raw --sizes 256,1024 --out results/behaviors/vocab_program_readout_naive.json"),
    (PAID, f"{SP}.run.program_readout --data {VOCAB} --z results/behaviors/vocab_z_seedA.pt --sources z1024 --sizes 1024 --shift-notice "
           "--out results/behaviors/vocab_zreadout_programs.json"),
    # shared encoder: free per-behaviour z views, contrastive encoders, canonicalization and refinement
    f"{SP}.run.free_z_views --data {LIB} --out results/encoder/free_z.pt",
    *[f"{SP}.run.train_shared_encoder --data {LIB} {flags} --out results/encoder/{name}" for name, flags in (
        ("lam1_s0", "--lam 1"), ("lam0_s0", "--lam 0"), ("lam1_s1", "--lam 1 --seed 1"), ("shuf_s0", "--lam 1 --shuffle-ids"),
        ("attrs_s0", "--lam 1 --features attrs"), ("big_lam1_s0", "--lam 1 --steps 6000 --d 768 --layers 3"))],
    f"{SP}.run.eval_canonicalization --encoders lam1_s0,lam0_s0,lam1_s1,shuf_s0,attrs_s0",
    *[f"{SP}.run.refine_sweep --encoder {e} --lr {lr}" for e in ("lam1_s0", "lam0_s0", "lam1_s1") for lr in ("0.003", "0.01")],
    f"{SP}.run.refine_sweep --encoder big_lam1_s0 --lr 0.003",
    # compositional tier: soft-prompt gate vs local code-writing baselines (Qwen3-4B)
    f"{SP}.run.generate_compositional --out data/compositional/compositional_functions.jsonl.gz",
    f"{SP}.run.zbank_gate {COMP} --seeds 2 --repeat-sizes 12,16 --lr-decay cosine --out results/zbank_gate/comp_teaching_q3_4b",
    f"{SP}.run.learning_curve {COMP} --model Qwen/Qwen3-4B --order sorted --out results/learning_curve/comp_teaching_sorted_qwen3_4b",
    f"{SP}.run.learning_curve {COMP} --model Qwen/Qwen3-4B --order sorted --grammar --out results/learning_curve/comp_teaching_grammar_qwen3_4b",
    f"{SP}.run.learning_curve {COMP} --model Qwen/Qwen3-4B --order sorted --grammar --think-tokens 2048 "
    "--out results/learning_curve/comp_teaching_think_grammar_qwen3_4b",
    # Astra pilot: an LLM inspects soft prompts directly (uses runs/zbank_views, runs/zbank_lr0.03, runs/zdec_views_canonical_ret)
    f"{SP}.astra.run build",
    (PAID, f"{SP}.astra.run run --conditions static_tools --tag p1 --uids {','.join(ASTRA_UIDS)} --max-turns 14 --max-episode-usd 1.5 --episode-estimate 0.6 {ASTRA}"),
    (PAID, f"{SP}.astra.run run --conditions prior,behavior_q8 --tag p2 --uids {','.join(ASTRA_UIDS[::2])} --max-turns 14 --max-episode-usd 1.5 "
           f"--episode-estimate 0.6 {ASTRA}"),
    (PAID, f"{SP}.astra.run run --conditions raw --tag p3 --uids {','.join(ASTRA_UIDS[i] for i in (0, 1, 8, 9))} --max-turns 3 --max-episode-usd 1.8 "
           f"--episode-estimate 1.3 {ASTRA}"),
    f"{SP}.astra.run score",
]

# ------------------------------------------------------------------ Study II: logical subspaces (Qwen3-8B)
LS = "logical_subspaces"
LOGICAL = [
    *[c for s in range(3) for c in (f"{LS}.run.train_mvs --run-name mvs_rank2_seed{s} --set seed={s}", f"{LS}.run.evaluate_mvs --run-name mvs_rank2_seed{s}")],
    *[f"{LS}.run.train_mvs --run-name sweep_idx{i}_300steps --set mvs.residual_index={i} train.steps=300 train.eval_every=100 train.ckpt_every=100"
      for i in (21, 22, 23, 24)],
    f"{LS}.run.answer_formats",
    f"{LS}.run.transplant",
    f"{LS}.run.neuron_decompose",
    f"{LS}.run.neuron_concentration",
    f"{LS}.run.neuron_ablation",
    f"{LS}.run.generic_floor",
    f"{LS}.run.rank_layer_sweep",
]

# ------------------------------------------------------------------ Study III: weight-space robustness (Fashion-MNIST CNNs)
WR = "weight_space_robustness.run"
REAL = "--backend openai --allow-real-api"
INW = f"{REAL} --max-session-usd 2 --max-output-tokens 24000"
ROBUSTNESS = [
    f"{WR}.train_baseline --seeds 0 1 2",
    f"{WR}.evaluate_baseline --seeds 0 1 2",
    f"{WR}.train_large",
    f"{WR}.train_large_seed --seed 1",
    f"{WR}.large_baseline",
    (PAID, f"{WR}.run_llm_editing --mode oneshot {REAL} --seed 0 --tag pilot"),
    (PAID, f"{WR}.run_llm_editing --mode feedback {REAL} --seed 0 --tag pilot --max-session-usd 4"),
    f"{WR}.run_controls --seed 0 --match results/llm/llm_feedback_seed0_pilot.json --n-random 10 --bb-seeds 5 --out results/controls_feedback",
    f"{WR}.run_controls --seed 0 --match results/llm/llm_feedback_seed0_pilot.json --only blackbox --bb-seeds 3 --bb-evals 20 --out results/controls_feedback_bb20",
    f"{WR}.run_controls --seed 0 --only adv_ft",
    f"{WR}.mechanism_study --exp e0 e1 e3 e4 e5 e7 e2 e6 e8",
    f"{WR}.clean_headroom",
    f"{WR}.run_ablation --heuristic --seed 0 --out results/ablation_stage1 --tag s1h",
    *[(PAID, f"{WR}.run_ablation --condition {c} --edit symbolic {REAL} --out results/ablation_stage1 --tag s1 --max-session-usd 1.5") for c in "ABC"],
    f"{WR}.compare_conditions results/ablation_stage1 --out results/ablation_stage1/report",
    (PAID, f"{WR}.run_inweights {INW} --tag w1"),
    *[(PAID, f"{WR}.run_inweights --objective clean --variant {v} {INW} --tag c_{v}") for v in ("shuffled", "noweights")],
    (PAID, f"{WR}.run_inweights --objective clean --variant real {INW} --tag c_real --out results/inweights_clean"),
    (PAID, f"{WR}.run_inweights --objective clean_forced --variant real {INW} --tag c_real_forced --out results/inweights_clean"),
    f"{WR}.compare_inweights",
    f"{WR}.alpha_followup",
    f"{WR}.track_a_build --stage explore",
    f"{WR}.track_a_build --stage final --per-family 30",
    f"{WR}.track_a_select",
    (PAID, f"{WR}.track_a_run {REAL} --tag p1"),
    (PAID, f"{WR}.track_a_run {REAL} --conditions real,noweights --combined-cap-usd 2.0 --max-output-tokens 9000 --tag p2"),
    f"{WR}.track_a_analyze --tag p1",
    f"{WR}.track_a_replicate",
    (PAID, f"{WR}.track_b_run {REAL} --tag p1 --conditions B,D,C,A --per-session-usd 2.0 --combined-cap-usd 6.0 --max-output-tokens 12000"),
    f"{WR}.track_b_references --n-random 20",
    f"{WR}.track_b_analyze --dir results/track_b/sessions --tag p1 --n-random 20",
    f"{WR}.track_b_decompose --tag p1",
    f"{WR}.track_b_followup --seeds 5 --n-random 100",
    f"{WR}.track_b_replication --ckpt checkpoints/large_cnn_seed1.pt --tag seed1",
    f"{WR}.planting_feasibility --stage all",
    f"{WR}.planting_round3",
]

STUDIES = {"soft_prompt_verbalization": SOFT_PROMPT, "logical_subspaces": LOGICAL, "weight_space_robustness": ROBUSTNESS}


def run(cmd, cwd, dry):
    print(f"[{cwd.name}] python -m {cmd}", flush=True)
    if not dry:
        cwd.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")])}
        subprocess.run([sys.executable, "-m", *shlex.split(cmd)], cwd=cwd, env=env, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", nargs="+", choices=list(STUDIES), default=list(STUDIES))
    ap.add_argument("--summarize-only", action="store_true", help="skip experiments; rebuild results/ and figures/ from runs/")
    ap.add_argument("--paid", action="store_true", help="also run steps that call the OpenAI API")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args()
    for study in a.study:
        cwd = RUNS / study
        if not a.summarize_only:
            for step in STUDIES[study]:
                paid, cmd = step if isinstance(step, tuple) else (None, step)
                if paid and not a.paid:
                    print(f"[{study}] skipped (paid API): python -m {cmd}")
                    continue
                run(cmd, cwd, a.dry_run)
        run(f"{study}.summarize", cwd, a.dry_run)
    run_figs = [sys.executable, str(REPO / "scripts" / "generate_figures.py")]
    print("python scripts/generate_figures.py")
    if not a.dry_run:
        subprocess.run(run_figs, check=True)


if __name__ == "__main__":
    main()
