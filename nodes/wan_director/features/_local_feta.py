"""FETA = Enhance-A-Video for ComfyUI's NATIVE Wan model (L7.133).

Paper: arXiv:2502.07508 (Luo et al., 2025, "Enhance-A-Video: Better Generated Video for Free"); official code
NUS-HPC-AI-Lab/Enhance-A-Video (Apache-2.0, "Copyright VideoSys"). "FETA" is the name the WanVideoWrapper /
director use for it (the old docstring's "Frequency-Enhanced Temporal Attention" and arXiv:2507.04984 were wrong);
it adds NO bias to attention logits. Per self-attention:

    A      = softmax(Q_t K_t^T / sqrt(d))          temporal attention: for every spatial position and head,
                                                    the (T x T) attention between the T latent frames
    mean   = mean of the off-diagonal entries of A (cross-frame attention), averaged over positions and heads
    score  = clamp(mean * (T + weight), min=1)     weight = the director's feta_scale
    out    = self_attn(x) * score                   after the output projection (official wan.py processor)

How it is installed (verified against core 0.39 e8665ca8 comfy/ldm/wan/model.py, comfy/model_patcher.py,
comfy/samplers.py):

* each block's ``self_attn.forward`` is replaced with ``ModelPatcher.add_object_patch(
  "diffusion_model.blocks.<i>.self_attn.forward", ...)`` (restored by core on unpatch). The replacement runs core's
  own ``WanSelfAttention.forward`` (so LoRA patches, RoPE, the attention backend and WNE's attention interceptor
  all apply) with a per-call COPY of ``transformer_options`` that carries one extra ``attn1_patch``. Core Wan
  calls attn1 patches with ``{"x", "q", "k", "transformer_options"}`` where q / k are the post-RoPE
  (B, L, heads, head_dim) tensors; our patch only READS q / k to compute the score and returns x unchanged.
  The wrapper then multiplies the projected output by the score.
* frames T come from ``transformer_options["grid_sizes"]`` (core sets it to the patchified (T, H, W)); tokens are
  T-major, so the layout is ``B (T S) N C`` exactly as in the official code. When the sequence is not exactly
  T*H*W tokens (reference latents appended by some Wan variants) or T < 2, the call is left untouched and counted
  in ``stats["skipped"]``.
* start / end window: core puts the current sigma in ``transformer_options["sigmas"]`` (comfy/samplers.py); the
  window is converted with core's ``model_sampling.percent_to_sigma`` (there is no ``percent_through_sigma``).

Deviation from the official code (documented, deliberate): the official score is one scalar over the whole batch;
ComfyUI may batch cond + uncond together or not depending on free memory, so here the score is computed PER BATCH
ROW (one scalar per sample) and is therefore independent of how the sampler batches.

The previous version of this file registered an ``attn1_output_patch`` (core Wan never calls it: 0 calls, output
bit-identical, reproduced 2026-12-04 on a tiny core Wan model) that would have called the non-existent
``model_sampling.percent_through_sigma``, and its maths (an FFT bias on attention logits) was not FETA.

Licence: ``enhance_scores`` below is PORTED FROM the official Apache-2.0 code (maths only, rewritten); see NOTICE.
No code from ComfyUI core (GPL-3.0) or KJNodes (GPL-3.0) is copied.
"""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("MEC.WanDirector.FETA")


# ── Pure tensor op ─────────────────────────────────────────────────────

# PORTED FROM: https://github.com/NUS-HPC-AI-Lab/Enhance-A-Video enhance_a_video/enhance.py enhance_score +
#   enhance_a_video/models/wan.py _get_enhance_scores (Apache-2.0, Copyright VideoSys); arXiv:2502.07508.
#   Rewritten: per-batch-row score, (B, L, N, C) input instead of (B, N, L, C).
@torch.no_grad()
def enhance_scores(q: torch.Tensor, k: torch.Tensor, num_frames: int, weight: float) -> torch.Tensor:
    """Enhance-A-Video score per batch row.

    Args:
        q, k: (B, T*S, N, C) post-RoPE query / key of a self-attention, tokens T-major (frame outermost).
        num_frames: T (latent frames).
        weight: enhance weight (``feta_scale``).
    Returns:
        (B,) float32 tensor, every entry >= 1.
    """
    B, L, N, C = q.shape
    T = int(num_frames)
    if T < 2 or L % T:
        raise ValueError(f"FETA: {L} tokens do not split into {T} frames")
    S = L // T
    # B (T S) N C -> (B S) N T C
    qt = q.reshape(B, T, S, N, C).permute(0, 2, 3, 1, 4).reshape(B * S, N, T, C)
    kt = k.reshape(B, T, S, N, C).permute(0, 2, 3, 1, 4).reshape(B * S, N, T, C)
    attn = (qt * C ** -0.5) @ kt.transpose(-2, -1)
    attn = attn.to(torch.float32).softmax(dim=-1)                       # (B S, N, T, T)
    off = attn.masked_fill(torch.eye(T, dtype=torch.bool, device=attn.device), 0.0)
    mean = off.sum(dim=(-2, -1)) / float(T * T - T)                     # (B S, N)
    per_row = mean.reshape(B, S * N).mean(dim=1)                        # (B,)
    return (per_row * (T + float(weight))).clamp(min=1.0)


# ── Native Wan install ─────────────────────────────────────────────────

def _sigma_window(model, start_percent: float, end_percent: float):
    """(sigma_start, sigma_end) or None (= whole schedule). Same rule as nodes.guidance._sigma_window."""
    start, end = float(start_percent), float(end_percent)
    if start <= 0.0 and end >= 1.0:
        return None
    ms = model.get_model_object("model_sampling")
    return float(ms.percent_to_sigma(start)), float(ms.percent_to_sigma(end))


def _in_window(window, transformer_options) -> bool:
    if window is None:
        return True
    sig = transformer_options.get("sigmas") if isinstance(transformer_options, dict) else None
    if sig is None:
        return True
    s = float(sig.flatten()[0]) if torch.is_tensor(sig) else float(sig)
    return window[1] <= s <= window[0]


def make_self_attn_forward(module, weight: float, window, stats: dict):
    """Replacement for one block's ``self_attn.forward``: core's forward x the Enhance-A-Video score."""
    core_forward = type(module).forward

    def forward(x, freqs, transformer_options={}, **kwargs):  # noqa: B006 (core signature)
        to_in = transformer_options if isinstance(transformer_options, dict) else {}
        grid = to_in.get("grid_sizes")
        if not _in_window(window, to_in) or grid is None or len(grid) < 1 or int(grid[0]) < 2:
            stats["skipped"] = stats.get("skipped", 0) + 1
            return core_forward(module, x, freqs, transformer_options=transformer_options, **kwargs)
        T = int(grid[0])
        n_tok = 1
        for g in grid:
            n_tok *= int(g)
        box = {}

        def capture(args):
            q, k = args.get("q"), args.get("k")
            if torch.is_tensor(q) and torch.is_tensor(k) and q.dim() == 4 and q.shape[1] == n_tok:
                box["score"] = enhance_scores(q, k, T, weight)
            return args["x"]

        to = dict(to_in)                                     # per-call copy: nothing outlives this call
        patches = dict(to.get("patches") or {})
        patches["attn1_patch"] = list(patches.get("attn1_patch") or []) + [capture]
        to["patches"] = patches
        out = core_forward(module, x, freqs, transformer_options=to, **kwargs)
        score = box.get("score")
        if score is None:
            stats["skipped"] = stats.get("skipped", 0) + 1
            return out
        stats["calls"] = stats.get("calls", 0) + 1
        stats["last_score"] = float(score.max())
        return out * score.to(device=out.device, dtype=out.dtype).view(-1, *([1] * (out.dim() - 1)))

    return forward


def apply_feta_native(model, feta_scale: float = 0.5, start_percent: float = 0.0, end_percent: float = 1.0):
    """Clone ``model`` (a core ModelPatcher around a native Wan) and install Enhance-A-Video on every block's
    self-attention. Returns ``(patched_model, report)``; ``report["stats"]`` counts enhanced self-attention calls
    ("calls") and untouched ones ("skipped": outside the window / single frame / unexpected token count).
    Raises TypeError when the model is not a native Wan (the caller reports "NOT applied")."""
    if not hasattr(model, "add_object_patch") or not hasattr(model, "get_model_object"):
        raise TypeError("FETA: model is not a ComfyUI ModelPatcher (Kijai WANVIDEOMODEL: use Kijai's "
                        "WanVideoEnhanceAVideo)")
    dm = model.get_model_object("diffusion_model")
    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        raise TypeError(f"FETA: {type(dm).__name__} is not a core Wan model (no blocks)")
    window = _sigma_window(model, start_percent, end_percent)
    m = model.clone()
    stats = {"calls": 0, "skipped": 0}
    n = 0
    for i, blk in enumerate(blocks):
        sa = getattr(blk, "self_attn", None)
        if sa is None or not all(hasattr(sa, a) for a in ("q", "k", "v", "o", "num_heads")):
            continue
        m.add_object_patch(f"diffusion_model.blocks.{i}.self_attn.forward",
                           make_self_attn_forward(sa, float(feta_scale), window, stats))
        n += 1
    if n == 0:
        raise TypeError("FETA: no Wan self-attention blocks found")
    return m, {"blocks": n, "weight": float(feta_scale), "start_percent": float(start_percent),
               "end_percent": float(end_percent), "stats": stats}


def apply_feta(model, feta_scale: float = 0.5, freq_center: float = 0.20, freq_bandwidth: float = 0.15,
               start_percent: float = 0.0, end_percent: float = 1.0):
    """Back-compatible entry (old signature): returns only the patched model; ``model`` unchanged at scale 0.
    ``freq_center`` / ``freq_bandwidth`` are ignored (the old FFT bias was not part of Enhance-A-Video)."""
    if feta_scale == 0.0:
        return model
    m, _ = apply_feta_native(model, feta_scale, start_percent, end_percent)
    return m


# ── Legacy pure op (kept for _kijai_adapter.apply_feta importers; NOT used by the director) ─────────────

def _temporal_freq_mask(T: int, *, center: float, bandwidth: float, device, dtype) -> torch.Tensor:
    f = torch.fft.fftshift(torch.fft.fftfreq(T, device=device, dtype=dtype))
    dist = (f.abs() - center).abs().clamp_max(bandwidth)
    return 0.5 * (1.0 + torch.cos(torch.pi * dist / max(bandwidth, 1e-6)))


def feta_attention_bias(attn_logits: torch.Tensor, *, feta_scale: float = 0.5, freq_center: float = 0.20,
                        freq_bandwidth: float = 0.15) -> torch.Tensor:
    """LEGACY (pre-L7.133) FFT re-weighting of a (..., T, T) tensor. Not Enhance-A-Video and not used by the
    director any more; kept unchanged so external importers do not break."""
    if feta_scale == 0.0:
        return attn_logits
    if attn_logits.dim() < 2:
        raise ValueError("feta_attention_bias: need (..., T, T)")
    T = attn_logits.shape[-1]
    if attn_logits.shape[-2] != T:
        raise ValueError(f"feta_attention_bias: last 2 dims must be (T, T) — got {tuple(attn_logits.shape[-2:])}")
    mask = _temporal_freq_mask(T, center=freq_center, bandwidth=freq_bandwidth,
                               device=attn_logits.device, dtype=attn_logits.dtype)
    spec = torch.fft.fftshift(torch.fft.fft(attn_logits, dim=-1), dim=-1)
    spec = spec * (1.0 + feta_scale * mask)
    boosted = torch.fft.ifft(torch.fft.ifftshift(spec, dim=-1), dim=-1).real
    return boosted.to(dtype=attn_logits.dtype)
