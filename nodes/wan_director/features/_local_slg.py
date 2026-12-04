"""Local re-implementation of SLG (Skip Layer Guidance).

Sources: SLG is Stability's SD3.5 practice (no paper); the closest paper is
arXiv:2411.18664 (Hyung et al., 2024, "Spatiotemporal Skip Guidance", STG),
whose self-attention skip is what the native path implements.

Idea: at sampler time, run TWO forward passes:
    eps_pos    = unet(x, t, cond_pos)         # full pass
    eps_skip   = unet(x, t, cond_pos, skip_layers=[...])  # some layers dropped
Then guide:
    eps_final = eps_pos + slg_scale * (eps_pos - eps_skip)

The "skip" pass is run with a subset of transformer blocks bypassed
(residual returned unchanged). The signal `(eps_pos - eps_skip)` is
what those blocks contributed; amplifying it strengthens the conditional
direction.

This module provides:
    1. SLGConfig: which layer indices to skip, the guidance scale,
       and an optional step window [start, end] when SLG is active.
    2. should_apply_slg(step, n_steps, cfg) → bool: gate by step window.
    3. make_layer_skip_predicate(cfg) → fn(layer_idx) → bool: used
       inside the transformer to decide whether to bypass a block.
    4. combine_slg(eps_pos, eps_skip, scale) → eps_final.

Pure-tensor; integration into the sampler is the Director's job.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch


@dataclass
class SLGConfig:
    """Skip-Layer Guidance configuration.

    Args:
        skip_layers: indices of transformer blocks to bypass in the
            "skip" branch (0-based). Empty = SLG disabled.
        slg_scale:   guidance multiplier applied to (eps_pos - eps_skip).
        start_pct:   step-window start as fraction in [0, 1].
        end_pct:     step-window end   as fraction in [0, 1] (exclusive).
    """
    skip_layers: Sequence[int] = field(default_factory=tuple)
    slg_scale:   float = 0.7
    start_pct:   float = 0.0
    end_pct:     float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.start_pct <= 1.0 and 0.0 <= self.end_pct <= 1.0):
            raise ValueError("SLG start_pct/end_pct must lie in [0, 1]")
        if self.end_pct < self.start_pct:
            raise ValueError("SLG end_pct must be >= start_pct")
        # Deduplicate + freeze.
        self.skip_layers = tuple(sorted(set(int(i) for i in self.skip_layers)))


def should_apply_slg(step: int, n_steps: int, cfg: SLGConfig) -> bool:
    """Return True iff SLG should be active on this step."""
    if not cfg.skip_layers or n_steps <= 0:
        return False
    pct = step / max(1, n_steps - 1) if n_steps > 1 else 0.0
    return cfg.start_pct <= pct < cfg.end_pct


def make_layer_skip_predicate(cfg: SLGConfig) -> Callable[[int], bool]:
    """Return a fast ``fn(layer_idx) -> bool`` for the "skip" branch."""
    skip_set = frozenset(cfg.skip_layers)
    return lambda layer_idx: layer_idx in skip_set


def combine_slg(eps_pos: torch.Tensor,
                eps_skip: torch.Tensor,
                slg_scale: float) -> torch.Tensor:
    """Combine full + skip predictions to produce the SLG-guided output.

    Args:
        eps_pos:   prediction from the full conditional pass.
        eps_skip:  prediction from the layer-skipped pass.
        slg_scale: SLG guidance strength.

    Returns:
        ``eps_pos + slg_scale * (eps_pos - eps_skip)``, same shape as inputs.
    """
    if eps_pos.shape != eps_skip.shape:
        raise ValueError(
            f"combine_slg: shape mismatch {tuple(eps_pos.shape)} vs "
            f"{tuple(eps_skip.shape)}"
        )
    return eps_pos + slg_scale * (eps_pos - eps_skip)


DEFAULT_LAYERS = (9, 10)   # used when the director's slg_layers is empty (dossier D3 A/B row B)


def apply_slg_native(model, layers: Sequence[int], scale: float = 0.7,
                     start_percent: float = 0.0, end_percent: float = 1.0):
    """Clone + install skip-layer guidance through WNE_STGGuidance's installer (``nodes.guidance.install_stg``).

    Weak pass = the same forward with the self-attention of ``layers`` skipped; out + scale * (out - weak),
    gated to the [start_percent, end_percent] window via core ``model_sampling.percent_to_sigma``. Works at
    cfg = 1 (+1 model pass per guided step). Returns (model, report); report["stats"]["calls"] counts guided
    evaluations. Raises when it cannot be installed.

    L7.14 B3: the previous version used ``set_model_attn1_output_patch`` (core Wan never calls
    ``attn1_output_patch`` - a silent no-op, reproduced: 0 calls, output identical) and
    ``model_sampling.percent_through_sigma`` (does not exist in core 0.39).
    """
    from ...guidance import install_stg

    cfg = SLGConfig(skip_layers=layers, slg_scale=scale, start_pct=start_percent, end_pct=end_percent)
    if not cfg.skip_layers:
        raise ValueError("SLG: no layers to skip")
    m = model.clone()
    stats = {"calls": 0}
    if not install_stg(m, set(cfg.skip_layers), float(cfg.slg_scale), cfg.start_pct, cfg.end_pct, stats=stats):
        raise TypeError("SLG: native unet wrapper unavailable (Kijai WANVIDEOMODEL is not supported here)")
    return m, {"layers": list(cfg.skip_layers), "stats": stats}


def apply_slg(model, layers: Sequence[int], scale: float = 0.7,
              start_percent: float = 0.0, end_percent: float = 1.0):
    """Back-compatible entry: returns only the patched model (unchanged model when ``layers`` is empty)."""
    if not SLGConfig(skip_layers=layers).skip_layers:
        return model
    m, _ = apply_slg_native(model, layers, scale, start_percent, end_percent)
    return m
