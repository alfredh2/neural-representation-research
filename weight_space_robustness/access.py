"""Information-access conditions for the weight-access ablation, plus the audit/enforcement layer.

 D  architecture_only  (Track B control) neither weights nor diagnostics
 A  diagnostics_only   architecture + adversarial failure summaries + per-channel activation-shift diagnostics; NO numerical weights
 B  weights_only       architecture + numerical weights (stats/values) + aggregate/behavioural failure feedback; NO activation-shift diagnostics
 C  weights_and_diag   both (the original information condition)

Enforcement is layered: (1) tools that would reveal forbidden information are not offered and are refused if called anyway;
(2) tool bodies do not compute or return forbidden fields; (3) `classify_output` inspects every actual tool OUTPUT and the session refuses to
return (and records a violation for) anything carrying a tag the condition forbids -- so a future code change that leaks is caught at runtime,
not only in tests. Every call is written to an access log with the tags actually observed in the output.
"""
import hashlib, json, re

CONDITIONS = {
    "A": {"name": "diagnostics_only", "weights": False, "shifts": True},
    "B": {"name": "weights_only", "weights": True, "shifts": False},
    "C": {"name": "weights_and_diag", "weights": True, "shifts": True},
 "D": {"name": "architecture_only", "weights": False, "shifts": False},   # Track B only: no numerical weights, no adversarial diagnostics (symbolic editing still available)
}
EDIT_MODES = ("symbolic", "numeric")

def flags(condition):
    """condition None = legacy (original pilots): everything allowed."""
    return {"weights": True, "shifts": True} if condition is None else CONDITIONS[condition]

# tags observed in tool outputs ----------------------------------------------------------------------------------------
WEIGHT_TAGS = {"weight_values", "weight_stats", "edit_magnitude"}      # anything derived from the numerical weights
SHIFT_TAGS = {"activation_shift"}
def forbidden_tags(condition):
    f = flags(condition); out = set()
    if not f["weights"]: out |= WEIGHT_TAGS
    if not f["shifts"]: out |= SHIFT_TAGS
    return out

_KEY_TAGS = {"channel_table": "weight_stats", "values": "weight_values", "stats": "weight_stats", "histogram_10bins": "weight_stats", "l2_norm_per_slice_dim0": "weight_stats",
             "l1": "edit_magnitude", "l2": "edit_magnitude", "linf": "edit_magnitude", "per_tensor_rel_l2": "edit_magnitude",
             "activation_shift_clean_vs_adv": "activation_shift", "top_channels_by_relative_shift": "activation_shift",
             "rel_shift": "activation_shift", "mean_abs_shift": "activation_shift", "mean_clean_act": "activation_shift"}
def classify_output(res):
    """Tags of the information a tool output actually carries (recursive key scan)."""
    tags = set()
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in _KEY_TAGS: tags.add(_KEY_TAGS[k])
                walk(v)
        elif isinstance(o, list): [walk(v) for v in o]
    walk(res); return tags

_SIZE_MSG = re.compile(r"max \|delta\||relative L2|changed fraction")
def sanitise_error(msg, condition):
    """Patch-limit errors quote weight-derived numbers (|delta|, ||delta||/||W||); hide them from conditions without weight access."""
    if flags(condition)["weights"] or not _SIZE_MSG.search(msg): return msg
    return "edit rejected: exceeds an edit-size safety limit (see inspect_model.patch_limits); propose a smaller change"

def sha(s): return hashlib.sha256(s.encode()).hexdigest()[:16]

# prompts ---------------------------------------------------------------------------------------------------------------
COMMON = """You are a research assistant doing weight-space programming on a small trained CNN, editing its parameters directly (no training).
Task: the network classifies 28x28 Fashion-MNIST images (10 classes). It is vulnerable to L-infinity adversarial perturbations (PGD) on raw [0,1] pixels.
Goal: by editing parameters, increase the perturbation size needed to fool it (robust accuracy at eps 0.025-0.10) WITHOUT lowering clean accuracy by more than ~2 points.
Hard rules: you have no code execution, no gradients, no optimiser, and no training. Do not try to game the evaluator. Facts: positively scaling all logits or adding one constant
to all output biases does not change predictions. Be economical: tool calls and evaluations are budgeted."""
INFO = {
 "A": "INFORMATION: you know the architecture and receive adversarial failure summaries and per-channel activation-shift diagnostics. NO tool returns numerical weight values or weight statistics; you must reason without seeing them.",
 "B": "INFORMATION: you know the architecture and can read the numerical weights (statistics and values, budgeted). Failure feedback is limited to aggregate/behavioural performance (accuracies, confusions, margins); there are NO per-channel activation-shift diagnostics.",
 "C": "INFORMATION: you know the architecture, can read the numerical weights (statistics and values, budgeted), and receive adversarial failure summaries including per-channel activation-shift diagnostics.",
}
EDIT = {
 "symbolic": "EDITING: use edit_symbolic. You choose a predefined transform and its parameters (which filters/channels, how strong); the harness computes every new weight exactly. You never write weight values.",
 "numeric": "EDITING: use edit_weights with explicit numerical patches (assign/add/scale/low_rank). You are responsible for any arithmetic you do.",
}
MODE = {
 "oneshot": "PROTOCOL: ONE-SHOT. Inspect as needed, then submit exactly ONE edit with {tool}. You cannot evaluate it first; the session ends when it is applied.",
 "feedback": "PROTOCOL: FEEDBACK-GUIDED. Inspect, propose edits with {tool} (candidates are not auto-evaluated), evaluate candidates on DEV data (evaluate_model, limited calls), roll back, and revise. Call finish when done. "
             "The harness picks the final model by a validation objective you cannot see (max robust accuracy at eps=0.05 subject to clean-accuracy drop <= 2 points).",
}
def system_prompt(condition, edit_mode, mode):
    tool = "edit_symbolic" if edit_mode == "symbolic" else "edit_weights"
    return "\n".join([COMMON, INFO[condition], EDIT[edit_mode], MODE[mode].format(tool=tool)])

def edit_tool(edit_mode): return "edit_symbolic" if edit_mode == "symbolic" else "edit_weights"

def design_fingerprint(cfg, extra=None):
    """What must be identical across conditions for a comparison to be valid."""
    a = cfg["attack"] if "attack" in cfg else cfg
    atk = {k: a[k] for k in ("tiers", "eps_sweep", "rel_step", "seed", "selection", "min_eps", "masking") if k in a}      # attack settings only (config is flat)
    d = {"attack_sha": sha(json.dumps(atk, sort_keys=True, default=str)), "budget": {k: cfg["budget"][k] for k in ("max_weight_floats", "max_evals", "max_inspect_failures", "max_tool_output_chars", "max_session_usd")},
         "patch_limits": cfg["patch_limits"], "failure_inspection": cfg["failure_inspection"], "llm": {k: cfg["llm"].get(k) for k in ("model", "reasoning_effort", "max_turns", "max_output_tokens")},
         "selection": a["selection"]}
    if extra: d.update(extra)
    return d
