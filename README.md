# Neural Representation Research

Code, results and figures for three empirical studies of whether the knowledge inside a neural network can be read out, localized, or used:

1. **Soft-prompt verbalization:** can a continuous soft prompt fitted to a target behaviour be turned back into an English description of that behaviour?
2. **Logical subspaces:** do low-dimensional residual-stream subspaces that carry logical-validity judgments in Qwen3-8B line up with individual MLP neurons?
3. **Weight-space robustness:** can an external LLM read raw CNN weights and propose edits that improve adversarial robustness, and does reading the weights actually help?

**This is a condensed repository. The three studies were developed in three separate research repositories.** This repo collects only the code, configurations, results and figures behind the final report, so all three studies have a single, consistent layout. Exploratory branches, debugging scripts and intermediate artifacts from the original repositories are not included.

## Key findings

**Study I: soft-prompt verbalization**
- Soft prompts reproduce target behaviour more faithfully than written descriptions. On 13 learned sentiment deviations, five prompt fits average 96.1% agreement with the target at N = 1024; descriptions average 88–89%. The single-fit advantage is +8.1 pp (95% CI 3.0 to 14.2).
- The prompts cannot be read back into accurate descriptions.
  - The best decoder recovers the exact rule for 29/30 training prompts, 4/30 new optimization seeds and 0/30 held-out parameters.
  - Prompts that implement the same function lie about as far apart as prompts that implement different functions.
- A shared encoder makes prompts for the same function cluster together, but it lowers fidelity. Refining its prompts to recover the lost fidelity breaks the clustering.

**Study II: logical subspaces (Qwen3-8B)**
- **The subspace is sufficient for the verdict.** Keeping only a rank-2 subspace at layer 22 preserves syllogism accuracy (94–95% on all three seeds).
- **Necessity is not reproducible.** Removing the subspace sends accuracy to chance for two seeds, but not for the third (85%).
- **It carries the verdict, not the reasoning.**
  - After ablation, the answer-margin AUC stays at 0.95.
  - The subspace stops working when the answer labels are remapped.
  - It also affects unrelated binary tasks.
- **The neuron ranking has some causal effect.**
  - Ablating the top 64 of 49,152 MLP units removes 0.375 of the subspace's causal effect; random unit sets remove −0.005.
  - Concentration of the effect in a few units is partly generic: shuffled-label and random-direction controls also concentrate.

**Study III: weight-space robustness (Fashion-MNIST CNNs)**
- **The LLM's edits help modestly.** Its proposed edits raise robust accuracy by about +2.7 pp on the small CNN.
- **Access controls show no unique benefit from reading weights.**
  - Diagnostics alone, a heuristic with no LLM, and deterministic smoothing at a matched strength do as well.
  - The tool-free edits are reproduced to within 6e-8 per weight.
- **Selective smoothing replicated prospectively.** Smoothing the first-layer filters with the most high-frequency energy met all pre-set criteria on a second, independently trained checkpoint (+0.75 pp at ε = 0.05).

## Repository layout

```
soft_prompt_verbalization/   Study I. Library modules at top level; run/ holds experiment entry points;
                             synthetic/ holds the numeric-function z bank and decoders; astra/ holds the LLM-reads-z pilot
logical_subspaces/           Study II. config.yaml, library modules, run/ entry points
weight_space_robustness/     Study III. configs/, library modules, run/ entry points
results/                     one JSON per study: every number in the report, with the source file of each
figures/                     the six report figures (PDF + PNG)
scripts/
  reproduce_results.py       runs the experiments, the summarizers and the figure script
  generate_figures.py        draws figures/ from results/ only
```

Each study has a `summarize.py` that rebuilds its `results/<study>.json` from the raw outputs. Experiments write to `runs/<study>/`, which is git-ignored. Set `RUNS_DIR` to put runs elsewhere.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # tested with Python 3.11
pip install -r requirements.txt
export OPENAI_API_KEY=...                           # only for the steps marked paid
```

All models (Qwen2.5-1.5B-Instruct, Qwen3-4B, Qwen3-8B, Qwen3.5-4B/9B) are downloaded from the Hugging Face Hub, and so are WikiText-2, Fashion-MNIST and MMLU. The original runs used a single 32 GB GPU (RTX 5090); Study III needs far less.

## Reproduction

```bash
python scripts/generate_figures.py                       # figures/ from results/ (seconds, CPU)
python scripts/reproduce_results.py --dry-run            # list every experiment command
python scripts/reproduce_results.py --study logical_subspaces            # run one study, then summarize
python scripts/reproduce_results.py --summarize-only     # rebuild results/ and figures/ from runs/
python scripts/reproduce_results.py --paid               # also run the steps that call the OpenAI API
```

Each command runs as `python -m <module>` from `runs/<study>/`, so it can also be run on its own. Steps that call the OpenAI API (description proposers, the Astra sessions and the weight-editing sessions) are skipped unless you pass `--paid`. Each has a hard spending cap. LLM outputs are not deterministic, so re-running a paid step gives a new sample, not the original numbers.

Notes on fidelity:
- For Studies II and III, and for the synthetic part of Study I, the commands match the arguments recorded with the original outputs.
- For the Study I behaviour benchmark, three settings were not recorded and are reconstructed:
  - the arguments to `collect_behaviors` and `eval_behaviors`;
  - the seed offsets of the `seedA` and `seedB` prompt fits;
  - the thinking budget of the compositional thinking baseline.
- `weight_space_robustness/run/alpha_followup.py` regenerates `results/inweights/alpha_followup_val.json`, which originally had no script. It has not been re-run.
