"""Model loading, chat formatting, retain/ablate projections and residual-stream hooks."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from contextlib import contextmanager


DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_model(cfg: dict, device: str = "cuda"):
    """Returns (model, tokenizer, revision). Parameters frozen, eval mode, no copies made."""
    m = cfg["model"] if "model" in cfg else cfg
    tok = AutoTokenizer.from_pretrained(m["name"], revision=m.get("revision"), padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        m["name"], revision=m.get("revision"), dtype=DTYPES[m.get("dtype", "bfloat16")]
    ).to(device)
    model.eval().requires_grad_(False)
    if m.get("gradient_checkpointing"):
        # Weights are frozen, so the input to the checkpointed blocks must require grad for backprop to
        # reach the (hook-injected) trainable subspace; use_reentrant=False handles this.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    revision = m.get("revision")
    if revision is None:  # resolve the exact snapshot hash actually loaded, for logging
        from huggingface_hub import snapshot_download
        try:
            revision = snapshot_download(m["name"], local_files_only=True).rstrip("/").split("/")[-1]
        except Exception:
            revision = getattr(model.config, "_commit_hash", None)
    return model, tok, revision


def format_prompt(tok, user_text: str, enable_thinking: bool = False) -> str:
    """Chat template, non-thinking: the Qwen3 template then appends an empty <think></think> block.
    (The paper only says 'non-thinking mode'; system prompt / template details are not stated.)"""
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
    )


def encode(tok, prompts: list[str], device: str):
    """Left-padded batch with explicit position_ids so padding does not shift RoPE positions."""
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
    return enc.input_ids, enc.attention_mask, pos


def last_logits(model, input_ids, attention_mask, position_ids) -> torch.Tensor:
    """Next-token logits at the final prompt position (fp32), shape (B, V). Only the last position is
    projected through lm_head (saves memory); gradients still flow through the whole stack."""
    out = model.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    return model.lm_head(out.last_hidden_state[:, -1]).float()


def orthonormalize(V: torch.Tensor) -> torch.Tensor:
    """U = Q of the reduced QR of V, recomputed (and differentiated through) at every step.

    The paper (Sec. 4) says U is obtained from V "at every step of the optimization by taking a QR
    decomposition". Whether gradients flow through QR is NOT stated; we differentiate through it
    (torch.linalg.qr supports backward for reduced mode). Sign convention is fixed so that
    diag(R) >= 0, which makes U a continuous function of V.
    """
    Q, R = torch.linalg.qr(V.float(), mode="reduced")
    sign = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return Q * sign.unsqueeze(-2)


def _component(h: torch.Tensor, U: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """U U^T (h - mu) in fp32, shape of h."""
    c = h.float() - mu.float()
    return (c @ U.float()) @ U.float().transpose(-1, -2)


def retain(h: torch.Tensor, U: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return (mu.float() + _component(h, U, mu)).to(h.dtype)


def ablate(h: torch.Tensor, U: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return (h.float() - _component(h, U, mu)).to(h.dtype)


def apply_mode(h: torch.Tensor, mode: str, U: torch.Tensor | None, mu: torch.Tensor | None) -> torch.Tensor:
    if mode == "noop":
        return h
    if mode == "retain":
        return retain(h, U, mu)
    if mode == "ablate":
        return ablate(h, U, mu)
    raise ValueError(f"unknown mode {mode!r}")


def orthonormality_error(U: torch.Tensor) -> float:
    k = U.shape[-1]
    return (U.float().T @ U.float() - torch.eye(k, device=U.device)).abs().max().item()


def _target_module(model, residual_index: int):
    n = model.config.num_hidden_layers  # not len(layers): reference computation temporarily truncates the list
    if not 0 <= residual_index < n:
        raise ValueError(f"residual_index must be in [0, {n - 1}], got {residual_index}")
    return model.model.embed_tokens if residual_index == 0 else model.model.layers[residual_index - 1]


@contextmanager
def residual_intervention(model, residual_index: int, mode: str, U=None, mu=None):
    """Within the context, the residual stream at `residual_index` is replaced (all token positions,
    out of place) by retain/ablate/noop of the MVS. The hook is always removed on exit."""
    if mode != "noop" and (U is None or mu is None):
        raise ValueError("U and mu are required unless mode == 'noop'")
    module = _target_module(model, residual_index)

    def hook(_mod, _inp, out):
        if mode == "noop":
            return out
        if isinstance(out, tuple):
            return (apply_mode(out[0], mode, U, mu),) + tuple(out[1:])
        return apply_mode(out, mode, U, mu)

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def capture_residual(model, residual_index: int, sink: list):
    """Append the residual stream at `residual_index` (detached) to `sink` on each forward call."""
    module = _target_module(model, residual_index)

    def hook(_mod, _inp, out):
        sink.append((out[0] if isinstance(out, tuple) else out).detach())

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def residual_patch(model, residual_index: int, U: torch.Tensor, source_h: torch.Tensor, position: str = "all",
                   complement: bool = False):
    """Activation patching restricted to span(U).

    Target residual h, cached source residual s (same layer, same batch order):
        patch (default):  h' = h + U U^T (s - h)      -> coordinates in the MVS come from the source,
                                                         the orthogonal complement stays the target's
        complement=True:  h' = h + (I - U U^T)(s - h) -> everything EXCEPT the MVS comes from the source
    The mean mu cancels, so it is not needed. `position`: "all" (needs source_h of shape (B,T,d), same T as the
    target) or "last" (only the final token position; source_h may be (B,d) or (B,T,d)). Out of place, fp32 math.
    """
    if position not in ("all", "last"):
        raise ValueError(position)
    module = _target_module(model, residual_index)
    Uf = U.float()

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        if position == "last":
            s = source_h if source_h.dim() == 2 else source_h[:, -1]
            diff = s.float().to(hf.device) - hf[:, -1]
            comp = (diff @ Uf) @ Uf.T
            delta = diff - comp if complement else comp
            new = hf.clone()
            new[:, -1] = hf[:, -1] + delta
        else:
            if source_h.shape != h.shape:
                raise ValueError(f"source {tuple(source_h.shape)} and target {tuple(h.shape)} residuals must have equal shape")
            diff = source_h.float().to(hf.device) - hf
            comp = (diff @ Uf) @ Uf.T
            new = hf + (diff - comp if complement else comp)
        new = new.to(h.dtype)
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
