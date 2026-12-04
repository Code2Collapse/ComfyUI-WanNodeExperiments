"""Normalized Attention Guidance (NAG) for ComfyUI's NATIVE Wan model.

Paper: arXiv:2505.21179 (Chen et al., 2025, "Normalized Attention Guidance: Universal Negative Guidance for
Diffusion Models"). NAG is defined on the CROSS-attention (text) of every block. From the SAME query:

    Z+ = Attn(Q, K+, V+)          positive prompt tokens
    Z- = Attn(Q, K-, V-)          negative prompt tokens
    Z~ = s * Z+ - (s - 1) * Z-    extrapolate away from the negative
    if ||Z~||_1 / ||Z+||_1 > tau: Z~ *= tau * ||Z+||_1 / ||Z~||_1      (per token, L1 over channels)
    Z  = a * Z~ + (1 - a) * Z+    blend back toward the positive

It runs inside the single conditional forward, so it works at cfg = 1 (distilled / lightning models) where the
sampler never evaluates the negative prompt. Neutral settings: s = 1 or a = 0 return Z+ bit for bit.

How it is installed (verified against core 0.39 comfy/ldm/wan/model.py, comfy/model_patcher.py,
comfy/patcher_extension.py):

* core's ``WanT2VCrossAttention.forward`` / ``WanI2VCrossAttention.forward`` expose no patch point and core's
  ``attn1_output_patch`` is never called by Wan, so each block's ``cross_attn.forward`` is replaced with
  ``ModelPatcher.add_object_patch("diffusion_model.blocks.<i>.cross_attn.forward", ...)`` (restored by core on
  unpatch). The replacement calls the LIVE module's q / k / v / o / norm_q / norm_k, so LoRA weight patches apply.
* the negative prompt is projected with the live ``diffusion_model.text_embedding`` once per model call by a
  ``WrappersMP.DIFFUSION_MODEL`` wrapper, which hands it to the blocks through a COPY of that call's
  ``transformer_options``. Nothing is cached between calls or runs.
* only rows whose ``cond_or_uncond`` entry is 0 (the positive prompt) are guided; an uncond row (cfg > 1) is
  computed exactly as core does.
* I2V: the CLIP-image branch (``k_img`` / ``v_img``) is computed once, exactly as core, and added AFTER NAG.

The previous version of this file installed a ``(q, k, v, extra_options)`` function as ``attn1_patch``; core Wan
calls attn1 patches with ONE dict argument, so the first step raised TypeError (L7.14 bug B1, reproduced on a tiny
core Wan model on CPU, 2026-12-04). It also hooked self-attention and needed an uncond pass.

Licence: the NAG maths below (``apply_nag_to_attn_output``) is ported from Kijai's ComfyUI-WanVideoWrapper
(Apache-2.0); see the PORTED FROM header. No code from KJNodes (GPL-3.0) or ComfyUI core (GPL-3.0) is copied.
"""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("MEC.WanDirector.NAG")

OPTION_KEY = "wne_nag"           # transformer_options key the wrapper sets for one model call
WRAPPER_KEY = "wne_nag"          # key of our DIFFUSION_MODEL wrapper on the ModelPatcher


# ── Pure tensor op ─────────────────────────────────────────────────────

# PORTED FROM: third_party/ComfyUI-WanVideoWrapper/wanvideo/modules/model.py
#   WanSelfAttention.normalized_attention_guidance (Apache-2.0, Kijai, commit a7439db3, 2026-11-13);
#   maths per arXiv:2505.21179 / official MIT repo ChenDarYen/Normalized-Attention-Guidance.
#   Out-of-place rewrite; the blend is written as pos + a * (guided - pos) so a = 0 or s = 1 is bit-exact.
def apply_nag_to_attn_output(
    attn_pos: torch.Tensor,
    attn_neg: torch.Tensor,
    *,
    scale: float = 11.0,
    tau:   float = 2.5,
    alpha: float = 0.25,
) -> torch.Tensor:
    """NAG on a pair of cross-attention outputs of shape (..., D) (paper eq. per token)."""
    if attn_pos.shape != attn_neg.shape:
        raise ValueError(f"NAG: attn_pos {tuple(attn_pos.shape)} != attn_neg {tuple(attn_neg.shape)}")
    guided = attn_pos * scale - attn_neg * (scale - 1.0)
    norm_pos = torch.norm(attn_pos, p=1, dim=-1, keepdim=True)
    norm_guided = torch.norm(guided, p=1, dim=-1, keepdim=True)
    ratio = torch.nan_to_num(norm_guided / norm_pos, nan=10.0)
    adjust = (norm_pos * tau) / (norm_guided + 1e-7)
    guided = guided * torch.where(ratio > tau, adjust, torch.ones_like(adjust))
    return attn_pos + alpha * (guided - attn_pos)


# ── Native Wan installation ────────────────────────────────────────────

def _attention_api():
    """(optimized_attention, AttentionTensorContainer or None) as core's Wan module sees them.

    Read from comfy.ldm.wan.model at call time so WNE's attention interceptor (nodes/compat.py rebinds that
    module's symbol) still sees these calls, exactly like core's own cross-attention calls."""
    import comfy.ldm.wan.model as wan_mod  # type: ignore
    return wan_mod.optimized_attention, getattr(wan_mod, "AttentionTensorContainer", None)


def _attend(module, q, k, v, transformer_options, **extra):
    attn, Container = _attention_api()
    if Container is not None:
        q, k, v = Container(q), Container(k), Container(v)
    kw = dict(heads=module.num_heads, transformer_options=transformer_options, **extra)
    pref = getattr(module, "comfy_attention", None)
    if pref is not None:
        kw["preferred_attention"] = pref
    return attn(q, k, v, **kw)


def _guided_rows(n_rows: int, cond_or_uncond) -> list[int]:
    """Batch rows that belong to the positive prompt (cond_or_uncond == 0)."""
    if not cond_or_uncond:
        return list(range(n_rows))
    chunks = len(cond_or_uncond)
    if n_rows % chunks:
        return list(range(n_rows))
    per = n_rows // chunks
    return [c * per + j for c, cu in enumerate(cond_or_uncond) if cu == 0 for j in range(per)]


def make_cross_attn_forward(module, stats: dict):
    """Replacement for ``module.forward`` (a core Wan T2V / I2V cross-attention module)."""
    original = type(module).forward
    is_i2v = hasattr(module, "k_img")

    def forward(x, context, context_img_len=None, transformer_options={}, **kwargs):  # noqa: B006 (core signature)
        nag = transformer_options.get(OPTION_KEY) if isinstance(transformer_options, dict) else None
        rows = _guided_rows(x.shape[0], transformer_options.get("cond_or_uncond")) if nag is not None else []
        if nag is None or not rows:
            if is_i2v:
                return original(module, x, context, context_img_len, transformer_options=transformer_options)
            return original(module, x, context, transformer_options=transformer_options, **kwargs)

        img_x = None
        if is_i2v:
            context_img = context[:, :context_img_len]
            context = context[:, context_img_len:]
        q = module.norm_q(module.q(x))
        if is_i2v:
            # identical to core: the image branch is computed once and added after the text attention
            img_x = _attend(module, q, module.norm_k_img(module.k_img(context_img)), module.v_img(context_img),
                            transformer_options, low_precision_attention=False)
        out = _attend(module, q, module.norm_k(module.k(context)), module.v(context), transformer_options)

        neg = nag["context"]
        idx = torch.tensor(rows, device=x.device)
        q_c = q.index_select(0, idx)
        neg = neg[:1].to(device=q_c.device, dtype=context.dtype).expand(q_c.shape[0], -1, -1)
        out_neg = _attend(module, q_c, module.norm_k(module.k(neg)), module.v(neg), transformer_options)
        guided = apply_nag_to_attn_output(out.index_select(0, idx), out_neg,
                                          scale=nag["scale"], tau=nag["tau"], alpha=nag["alpha"])
        out = out.index_copy(0, idx, guided.to(out.dtype))
        stats["calls"] = stats.get("calls", 0) + 1

        if img_x is not None:
            out = out + img_x
        return module.o(out)

    forward.__wne_nag__ = True
    return forward


def _cond_tensor(negative):
    """The negative prompt tensor from a CONDITIONING list (first entry) or a bare tensor."""
    if torch.is_tensor(negative):
        return negative
    if isinstance(negative, (list, tuple)) and negative:
        first = negative[0]
        if isinstance(first, (list, tuple)) and first and torch.is_tensor(first[0]):
            return first[0]
    raise ValueError("NAG needs a negative CONDITIONING (none was given)")


def apply_nag_native(model, negative, *, scale: float = 11.0, tau: float = 2.5, alpha: float = 0.25):
    """Clone ``model`` (a core ModelPatcher around a native Wan) and install NAG on every block's cross-attention.

    Returns ``(patched_model, report)``; ``report`` = {"blocks": n, "stats": {"calls": int}} - ``stats`` is
    incremented every time a guided cross-attention runs (used by tests and for honest status).
    Raises ValueError / TypeError when the model is not a native Wan (the caller reports "not applied").
    """
    import comfy.patcher_extension as pe  # type: ignore

    neg_raw = _cond_tensor(negative).detach()
    if not hasattr(model, "add_object_patch") or not hasattr(model, "add_wrapper_with_key"):
        raise TypeError("NAG: model is not a ComfyUI ModelPatcher (Kijai WANVIDEOMODEL: use Kijai's WanVideoApplyNAG)")
    dm = model.get_model_object("diffusion_model")
    blocks = getattr(dm, "blocks", None)
    text_embedding = getattr(dm, "text_embedding", None)
    if blocks is None or text_embedding is None:
        raise TypeError(f"NAG: {type(dm).__name__} is not a core Wan model (no blocks / text_embedding)")
    in_features = getattr(text_embedding[0], "in_features", None)
    if in_features is not None and neg_raw.shape[-1] != in_features:
        raise ValueError(f"NAG: negative conditioning width {neg_raw.shape[-1]} != model text_dim {in_features}")

    m = model.clone()
    stats = {"calls": 0, "model_calls": 0}
    n = 0
    for i, blk in enumerate(blocks):
        ca = getattr(blk, "cross_attn", None)
        if ca is None or not all(hasattr(ca, a) for a in ("q", "k", "v", "o", "norm_q", "norm_k")):
            continue
        m.add_object_patch(f"diffusion_model.blocks.{i}.cross_attn.forward", make_cross_attn_forward(ca, stats))
        n += 1
    if n == 0:
        raise TypeError("NAG: no Wan cross-attention blocks found")

    params = {"scale": float(scale), "tau": float(tau), "alpha": float(alpha)}

    def wrapper(executor, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={},  # noqa: B006
                **kwargs):
        te = executor.class_obj.text_embedding
        neg_ctx = te(neg_raw.to(device=context.device, dtype=context.dtype))
        to = dict(transformer_options)          # per-call copy: nothing outlives this model call
        to[OPTION_KEY] = dict(params, context=neg_ctx)
        stats["model_calls"] += 1
        return executor(x, timestep, context, clip_fea, time_dim_concat, to, **kwargs)

    m.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, wrapper)
    return m, {"blocks": n, "stats": stats, **params}
