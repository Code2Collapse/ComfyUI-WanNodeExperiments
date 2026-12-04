"""Perturbed Attention Guidance (PAG) for the WanDirector, on native Wan.

Paper: arXiv:2403.17377 (Ahn et al., 2024). The perturbed ("weak") prediction replaces the SELF-attention map
of chosen layers with the identity matrix, so each token's attention output is its own value vector:
Attn(Q, K, V) -> V. Guidance: out + s * (out - weak). Cond-only, so it also works at cfg = 1 (+1 model pass
per guided step).

That weak pass is exactly what WNE_STGGuidance's attention skip computes (nodes/compat.py returns ``v`` for the
skipped block's self-attention), so the director routes PAG through the SAME installer
(``nodes.guidance.install_stg``) instead of keeping a second implementation (L7.14 B2).

The previous version installed ``_identity_attention(q, k, v, extra_options)`` as ``attn1_patch``; core Wan calls
attn1 patches with ONE dict argument -> TypeError at the first step (reproduced on a tiny core Wan, CPU,
2026-12-04). Its "middle_block" layer name is a UNet concept and its CFG function was not PAG.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

log = logging.getLogger("MEC.PAG")


def default_pag_layers(model) -> list[int]:
    """The middle transformer block (PAG's UNet recipe perturbs the middle block; the DiT analogue)."""
    try:
        n = len(model.get_model_object("diffusion_model").blocks)
    except Exception:  # noqa: BLE001
        return []
    return [n // 2] if n else []


def apply_pag_native(model, pag_scale: float, layers: Optional[Sequence[int]] = None,
                     start_percent: float = 0.0, end_percent: float = 1.0):
    """Clone + install PAG. Returns (model, report); report["stats"]["calls"] counts guided evaluations.
    Raises when it cannot be installed (the director then reports 'not applied')."""
    from ...guidance import install_stg

    layers = list(layers) if layers else default_pag_layers(model)
    if not layers:
        raise TypeError("PAG: could not find the Wan transformer blocks of this model")
    m = model.clone()
    stats = {"calls": 0}
    if not install_stg(m, set(int(i) for i in layers), float(pag_scale), start_percent, end_percent, stats=stats):
        raise TypeError("PAG: native unet wrapper unavailable (Kijai WANVIDEOMODEL is not supported here)")
    return m, {"layers": sorted(set(int(i) for i in layers)), "stats": stats}


def apply_pag_to_model(model, pag_scale: float = 0.0, layer_names: Optional[list] = None,
                       start_percent: float = 0.0, end_percent: float = 1.0):
    """Back-compatible entry: returns only the patched model (unchanged model when pag_scale <= 0).
    ``layer_names`` may hold block indices (ints or digit strings); anything else means the default."""
    if pag_scale <= 0.0:
        return model
    layers = [int(x) for x in (layer_names or []) if str(x).lstrip("-").isdigit()]
    m, _ = apply_pag_native(model, pag_scale, layers or None, start_percent, end_percent)
    return m
