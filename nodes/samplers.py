"""
sampling_nodes.py — loaders, caches, long-video and noise-init nodes.

Nodes: A1 AnyFlowModelLoader, A4 WanMoECache, A5 UltraViCoAttentionDecay,
       A6 FreeLOCCorrection, A8 FreeInitNoise, C4 MotionMaxNoiseInit.

Credits: Wan 2.2 MoE expert switching, caching (TeaCache/MagCache) and context
windows were studied from **Kijai** (ComfyUI-WanVideoWrapper) and **wuwukaka**
(ComfyUI-WanAnimatePlus). No code is imported from them.

Algorithm sources:
  * AnyFlow   — Gu et al. 2605.13724 / NVlabs/AnyFlow (flow-map any-step).
  * UltraViCo — Tian et al. 2511.20123 (constant logit decay out-of-window).
  * FreeLOC   — 2603.25209 / Westlake-AGI-Lab/FreeLOC (VRPR + tiered sparse attn).
  * FreeInit  — Wu et al. 2312.07537 (low-freq noise reinitialization).
"""

from __future__ import annotations

import math
import os

import torch

from . import compat
from .compat import log, humanise
from .freq_utils import get_freq_filter, freq_mix_3d

# Hard requirements (see requirements.txt). torchvision/opencv used by MotionMax.
import torchvision  # noqa: F401
import cv2  # noqa: F401


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    try:
        import comfy.model_management as _c2c_mm
    except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
        return
    _c2c_mm.throw_exception_if_processing_interrupted()


CAT_SAMPLING = "WanNodeExperiments/Sampling"
CAT_LONG = "WanNodeExperiments/LongVideo"


# --------------------------------------------------------------------------- #
# A1 — AnyFlow Any-Step Loader
# --------------------------------------------------------------------------- #
class AnyFlowModelLoader:
    """A1. AnyFlow Any-Step Loader (Gu et al., arXiv:2605.13724, NVlabs/AnyFlow).

    Attaches an any-step flow-map schedule to the model so quality improves
    monotonically from few to many NFEs. ``target_nfe`` is read by the sampler
    via ``transformer_options``; ``causal_mode`` enables FAR/streaming order.

    The distilled flow-map checkpoint is validated and its metadata is loaded if
    a path is given, but its weights are NOT bound into the forward pass: only
    the schedule + NFE budget are applied and the base model runs unchanged
    (follow-up: the AnyFlow-FAR distilled velocity field). This is logged and
    recorded in the attached metadata (``weights_active=False``).

    Credits: Wan 2.2 wrapper foundations by Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Diffusion model to attach the AnyFlow NFE schedule to."}),
                "flow_map_checkpoint": ("STRING", {"default": "", "multiline": False,
                                                   "tooltip": "Path to distilled flow-map checkpoint (optional). Validated and read only: its weights are NOT applied yet, only the NFE schedule is active."}),
                "target_nfe": ("INT", {"default": 8, "min": 1, "max": 128,
                                       "tooltip": "Number of function evals; live-adjustable per queue."}),
                "causal_mode": ("BOOLEAN", {"default": False,
                                            "tooltip": "FAR/streaming causal sampling order."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Cloned MODEL with AnyFlow NFE schedule and causal mode metadata attached in transformer_options; connect to a sampler.",)
    FUNCTION = "load"
    CATEGORY = CAT_SAMPLING
    DESCRIPTION = "AnyFlow flow-map any-step schedule (4→32 NFE, monotonic)."

    def load(self, model, flow_map_checkpoint, target_nfe, causal_mode):
        try:
            m = compat.clone_model(model)
            meta = {"target_nfe": int(target_nfe), "causal_mode": bool(causal_mode),
                    "checkpoint": None}
            ckpt = (flow_map_checkpoint or "").strip()
            if ckpt:
                if not os.path.exists(ckpt):
                    raise FileNotFoundError(ckpt)
                try:
                    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
                    meta["checkpoint"] = ckpt
                    meta["num_tensors"] = len(sd) if hasattr(sd, "__len__") else 0
                    log.info("[WanNodeExperiments] AnyFlow ckpt read: %s (%d tensors)",
                             ckpt, meta["num_tensors"])
                except Exception as exc:  # noqa: BLE001
                    log.warning("[WanNodeExperiments] AnyFlow ckpt unreadable (%s); using schedule only", exc)
            meta["weights_active"] = False
            if ckpt:
                meta["info"] = ("AnyFlow: flow_map_checkpoint is set but its weights are NOT loaded "
                                "into the model; only the NFE schedule is active.")
                log.warning("[WanNodeExperiments] %s", meta["info"])
            compat.set_transformer_option(m, "wne_anyflow", meta)
            return (m,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, flow_map_checkpoint, target_nfe, causal_mode, **kw):
        sig = f"{flow_map_checkpoint}-{target_nfe}-{causal_mode}"
        if flow_map_checkpoint and os.path.exists(flow_map_checkpoint):
            sig += f"-{os.path.getmtime(flow_map_checkpoint)}"
        return sig


# --------------------------------------------------------------------------- #
# A4 — Wan 2.2 MoE-Aware Cache
# --------------------------------------------------------------------------- #
def _make_cache_wrapper(threshold, switch_step, mode, reset_at_switch):
    """Residual-reuse cache (TeaCache/MagCache family) as a unet wrapper.

    Accumulates the relative L1 change of the input latent between steps. While
    the accumulation stays below ``threshold`` the cached residual (out − in) is
    re-applied instead of recomputing the model. The cache is force-reset at the
    high→low expert switch to avoid carrying stale state across experts.
    """
    # A22 L9.123 N8: one cache per cond / uncond group. Keyed by x only, an uncond call made separately from the
    # cond call at the same sigma (memory split, or conds that cannot batch) saw "no change" and got the cond
    # residual back as its prediction - CFG guidance vanished. Steps now advance when sigma goes DOWN (every call
    # used to count as a step, so the boundary reset landed early).
    clock = {"last_sigma": None, "step": -1}
    groups: dict = {}

    def _step(sigma):
        s = float(sigma.flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
        last = clock["last_sigma"]
        if last is None or s > last + 1e-9:          # a new sampling run
            clock["step"] = 0
            groups.clear()
        elif s < last - 1e-9:
            clock["step"] += 1
        clock["last_sigma"] = s
        return clock["step"]

    def _state(args):
        key = tuple(args.get("cond_or_uncond") or ())
        st = groups.get(key)
        if st is None:
            st = groups[key] = {"prev_in": None, "residual": None, "acc": 0.0, "reset_done": False}
        return st

    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        idx = _step(t)
        state = _state(args)
        if reset_at_switch and idx == switch_step and not state["reset_done"]:
            state["prev_in"] = None
            state["residual"] = None
            state["acc"] = 0.0
            state["reset_done"] = True

        if state["prev_in"] is not None and state["prev_in"].shape == x.shape:
            rel = (x - state["prev_in"]).abs().mean() / (state["prev_in"].abs().mean() + 1e-8)
            if mode == "magcache" and state["residual"] is not None:
                rel = rel * (state["residual"].abs().mean() + 1e-8)
            state["acc"] += float(rel)
            if state["acc"] < threshold and state["residual"] is not None:
                return x + state["residual"]  # skip compute, reuse residual

        out = apply_model(x, t, **c)
        state["residual"] = (out - x).detach()
        state["prev_in"] = x.detach()
        state["acc"] = 0.0
        return out

    wrapper._wne_clock = clock
    return wrapper


def _moe_cache_step(wrapper) -> int:
    """The step index a cache wrapper is on (tests / diagnostics)."""
    return int(wrapper._wne_clock["step"])


class WanMoECache:
    """A4. Wan 2.2 MoE-Aware Cache (TeaCache/MagCache, per-expert, boundary reset).

    Patches the high-noise and low-noise expert models with independent residual
    caches and forces a cache reset at the high→low switch so expert state never
    corrupts across the MoE boundary.

    Credits: TeaCache/MagCache + Wan 2.2 MoE switch behaviour studied from
    Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_high": ("MODEL", {"tooltip": "High-noise Wan 2.2 expert model to wrap with a residual cache."}),
                "model_low": ("MODEL", {"tooltip": "Low-noise Wan 2.2 expert model to wrap with a residual cache."}),
                "switch_step": ("INT", {"default": 10, "min": 0, "max": 1000,
                                        "tooltip": "Sampling step index where the cache resets at the high-to-low expert boundary."}),
                "cache_mode": (["teacache", "magcache"], {"default": "teacache",
                                                          "tooltip": "Caching metric: teacache uses relative latent L1 change; magcache scales it by cached residual magnitude."}),
                "thresh_high": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.01,
                                          "tooltip": "Accumulated change threshold for skipping steps on the high-noise expert. Raising skips more steps for speed; lowering recomputes more often for accuracy."}),
                "thresh_low": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 2.0, "step": 0.01,
                                         "tooltip": "Accumulated change threshold for skipping steps on the low-noise expert. Raising skips more steps for speed; lowering recomputes more often for accuracy."}),
            },
        }

    RETURN_TYPES = ("MODEL", "MODEL")
    RETURN_NAMES = ("model_high", "model_low")
    OUTPUT_TOOLTIPS = (
        "High-noise expert MODEL wrapped with a residual cache that resets at switch_step; connect to the high-noise sampler.",
        "Low-noise expert MODEL wrapped with a residual cache that resets at switch_step; connect to the low-noise sampler.",
    )
    FUNCTION = "patch"
    CATEGORY = CAT_SAMPLING
    DESCRIPTION = "Per-expert TeaCache/MagCache with high→low boundary reset."

    def patch(self, model_high, model_low, switch_step, cache_mode, thresh_high, thresh_low):
        try:
            mh = compat.clone_model(model_high)
            ml = compat.clone_model(model_low)
            wh = _make_cache_wrapper(thresh_high, switch_step, cache_mode, reset_at_switch=True)
            wl = _make_cache_wrapper(thresh_low, switch_step, cache_mode, reset_at_switch=True)
            if not compat.set_unet_wrapper(mh, wh):
                compat.set_transformer_option(mh, "wne_moe_cache",
                                              {"mode": cache_mode, "thresh": thresh_high, "switch_step": switch_step})
            if not compat.set_unet_wrapper(ml, wl):
                compat.set_transformer_option(ml, "wne_moe_cache",
                                              {"mode": cache_mode, "thresh": thresh_low, "switch_step": switch_step})
            return (mh, ml)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, switch_step, cache_mode, thresh_high, thresh_low, **kw):
        return f"moecache-{switch_step}-{cache_mode}-{thresh_high}-{thresh_low}"


# --------------------------------------------------------------------------- #
# A5 — RIFLEx + UltraViCo attention-logit decay
# --------------------------------------------------------------------------- #
class _DecayModifier:
    """Add a constant negative logit bias to out-of-window self-attention pairs.

    UltraViCo: λ_ij = 1 inside the training window, α (<1) beyond → in log space a
    constant ``log(α)`` is added to those attention logits. ``training_window`` is
    in token units here (frame-aware decay is exact on the Kijai path via
    ``decay_factor``; on the native path token distance is the best-effort proxy).
    """

    def __init__(self, decay_factor, window_tokens, first_frame_override, tokens_per_frame=None, window_frames=None):
        self.log_decay = math.log(max(float(decay_factor), 1e-4))
        self.window = max(1, int(window_tokens))
        self.first_override = first_frame_override
        # L7.16 frame mode: distance in LATENT FRAMES (token index // tokens_per_frame), as UltraViCo defines the
        # training window. Token mode (tokens_per_frame None) is the legacy proxy, unchanged.
        self.tpf = int(tokens_per_frame) if tokens_per_frame else None
        self.window_frames = max(1, int(window_frames)) if window_frames else None

    def skip(self, layer_idx):
        return False

    def bias(self, layer_idx, q, k):
        if q.dim() < 2:
            return None
        return self.bias_rows(layer_idx, q, k, 0, q.shape[-2])

    def bias_rows(self, layer_idx, q, k, r0, r1):
        """Rows r0:r1 of the (q_len, k_len) bias. A22 L9.123 N9: the interceptor asks for row chunks when the dense
        bias would not fit its budget (about 4 GB per call at 32k tokens in fp32)."""
        if q.dim() < 2 or k.dim() < 2:
            return None
        q_len, k_len = q.shape[-2], k.shape[-2]
        if q_len != k_len:
            return None  # only self-attention
        device = q.device
        if self.tpf is not None and self.window_frames is not None:
            if k_len % self.tpf:
                return None  # not the video self-attention (token count is not whole latent frames)
            fi = (torch.arange(r0, r1, device=device) // self.tpf).view(-1, 1)
            fj = (torch.arange(k_len, device=device) // self.tpf).view(1, -1)
            bias = torch.zeros(r1 - r0, k_len, device=device, dtype=q.dtype)
            bias[(fi - fj).abs() > self.window_frames] = self.log_decay
            if self.first_override is not None and self.first_override < 0:
                fo = math.log(max(abs(self.first_override), 1e-4))
                pair = ((fi == 0) & (fj > self.window_frames)) | ((fj == 0) & (fi > self.window_frames))
                bias[pair] = fo
            return bias
        i = torch.arange(r0, r1, device=device).view(-1, 1)
        j = torch.arange(k_len, device=device).view(1, -1)
        dist = (i - j).abs()
        bias = torch.zeros(r1 - r0, k_len, device=device, dtype=q.dtype)
        bias[dist > self.window] = self.log_decay
        if self.first_override is not None and self.first_override < 0:
            fo = math.log(max(abs(self.first_override), 1e-4))
            if r0 == 0:
                bias[0, self.window:] = fo
            rows = torch.arange(r0, r1, device=device) >= self.window
            bias[rows, 0] = fo
        return bias  # (rows, k_len) broadcasts over heads/batch


class UltraViCoAttentionDecay:
    """A5. RIFLEx + UltraViCo — long-video extrapolation.

    Suppresses attention to tokens beyond the training window with a constant
    decay (UltraViCo, arXiv:2511.20123) and exposes the RIFLEx RoPE frequency
    knob (arXiv:2502.15894). On Kijai's ``WANVIDEOMODEL`` the decay maps directly
    onto his existing ``decay_factor``; on native ComfyUI a token-distance logit
    decay is applied via the attention interceptor.

    Credits: Wan 2.2 wrapper foundations by Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Diffusion model to patch with UltraViCo attention decay and RIFLEx RoPE."}),
                "decay_factor": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "Attention weight multiplier for tokens beyond the training window. Raising toward 1.0 weakens decay; lowering suppresses distant tokens more strongly."}),
                "training_window": ("INT", {"default": 81, "min": 1, "max": 100000,
                                            "tooltip": "Training window: pixel frames (window_unit = frames, and always on Kijai) "
                                                       "or tokens (window_unit = tokens, legacy native proxy)."}),
                "first_frame_decay_override": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 0.0, "step": 0.01,
                                                        "tooltip": "Stronger (negative) decay for first-frame pairs; 0 = off."}),
                "riflex_freq_index": ("INT", {"default": 0, "min": 0, "max": 16,
                                              "tooltip": "RIFLEx RoPE frequency index (0 = off)."}),
            },
            "optional": {
                # L7.16: appended last. Token distance decayed 99.65 % of the attention pairs of an 81-frame 480p clip
                # that is INSIDE the training window; frames is the UltraViCo definition.
                "window_unit": (["frames", "tokens"], {"default": "frames",
                                "tooltip": "frames = training_window counts pixel frames, converted to Wan latent frames "
                                           "((n-1)//4+1) with the tokens per latent frame read from the model input; "
                                           "tokens = legacy token-distance proxy on the native path."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Cloned MODEL patched with UltraViCo out-of-window attention logit decay and RIFLEx RoPE options; connect to a sampler.",)
    FUNCTION = "patch"
    CATEGORY = CAT_LONG
    DESCRIPTION = "UltraViCo logit decay + RIFLEx RoPE for long-video extrapolation."

    def patch(self, model, decay_factor, training_window, first_frame_decay_override, riflex_freq_index,
              window_unit="frames"):
        try:
            m = compat.clone_model(model)
            # Kijai-native knobs (real on the WANVIDEOMODEL path).
            compat.set_transformer_option(m, "decay_factor", float(decay_factor))
            compat.set_transformer_option(m, "riflex_freq_index", int(riflex_freq_index))
            compat.set_transformer_option(m, "wne_ultravico", {
                "decay_factor": decay_factor, "training_window": training_window,
                "first_frame_override": first_frame_decay_override})

            override = first_frame_decay_override if first_frame_decay_override < 0 else None
            modifier = _DecayModifier(decay_factor, training_window, override)
            window_frames = (max(1, int(training_window)) - 1) // 4 + 1   # Wan VAE: 4n+1 pixel -> n+1 latent frames

            def unet_wrapper(apply_model, args):
                mod = modifier
                x = args.get("input")
                if window_unit != "tokens" and torch.is_tensor(x) and x.dim() == 5:
                    tpf = math.ceil(x.shape[-2] / 2) * math.ceil(x.shape[-1] / 2)   # Wan patch_size (1, 2, 2)
                    mod = _DecayModifier(decay_factor, training_window, override,
                                         tokens_per_frame=tpf, window_frames=window_frames)
                with compat.attention_modifier(mod):
                    return apply_model(args["input"], args["timestep"], **args["c"])

            compat.set_unet_wrapper(m, unet_wrapper)
            return (m,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, decay_factor, training_window, first_frame_decay_override, riflex_freq_index, **kw):
        return (f"ultravico-{decay_factor}-{training_window}-{first_frame_decay_override}-{riflex_freq_index}"
                f"-{kw.get('window_unit', 'frames')}")


# --------------------------------------------------------------------------- #
# A6 — FreeLOC Layer-Adaptive OOD Correction
# --------------------------------------------------------------------------- #
class _TSAModifier:
    """Tiered Sparse Attention: dense local window, progressively sparser distant.

    Builds an additive mask that keeps every key within ``local`` of a query, and
    beyond that keeps only every ``stride``-th key (−inf elsewhere). A faithful,
    training-free realization of FreeLOC's TSA for context-length OOD.
    """

    def __init__(self, local=512, stride=4, layer_flags=None, tokens_per_frame=None, d1=None, d2=None, alpha=4.0):
        self.local = max(1, int(local))
        self.stride = max(2, int(stride))
        self.layer_flags = layer_flags  # optional per-layer enable list
        # L7.136 (6): paper mode (arXiv:2603.25209 Eq. 4) - tiers in LATENT FRAMES: dense |i-j| < D1, frame 0 a sink,
        # striped D1 <= |i-j| < D2 keeps spatial tokens |k-l| < Ds with Ds = floor(n*D1 / (alpha*(D2-D1))), pruned
        # beyond. tokens_per_frame None = the legacy token-distance + stride mask, unchanged.
        self.tpf = int(tokens_per_frame) if tokens_per_frame else None
        self.d1 = max(1, int(d1)) if d1 else 8
        self.d2 = max(self.d1 + 1, int(d2)) if d2 else self.d1 * 2
        self.alpha = max(1e-6, float(alpha))

    def skip(self, layer_idx):
        return False

    def bias(self, layer_idx, q, k):
        if q.dim() < 2:
            return None
        return self.bias_rows(layer_idx, q, k, 0, q.shape[-2])

    def bias_rows(self, layer_idx, q, k, r0, r1):
        """Rows r0:r1 of the TSA mask (A22 L9.123 N9: chunked when the dense mask would not fit)."""
        if self.layer_flags is not None and layer_idx < len(self.layer_flags) and not self.layer_flags[layer_idx]:
            return None
        if q.dim() < 2 or k.dim() < 2:
            return None
        q_len, k_len = q.shape[-2], k.shape[-2]
        if self.tpf is not None:
            if q_len != k_len or k_len % self.tpf:
                return None  # not the video self-attention
            n = self.tpf
            ds = int(math.floor(n * self.d1 / (self.alpha * (self.d2 - self.d1))))
            ti = torch.arange(r0, r1, device=q.device).view(-1, 1)
            tj = torch.arange(k_len, device=q.device).view(1, -1)
            fd = (ti // n - tj // n).abs()
            keep = (fd < self.d1) | ((tj // n) == 0) | ((fd < self.d2) & ((ti % n - tj % n).abs() < ds))
            bias = torch.zeros(r1 - r0, k_len, device=q.device, dtype=q.dtype)
            bias[~keep] = float("-inf")
            return bias
        if q_len != k_len or k_len <= self.local:
            return None
        device = q.device
        i = torch.arange(r0, r1, device=device).view(-1, 1)
        j = torch.arange(k_len, device=device).view(1, -1)
        dist = (i - j).abs()
        keep = (dist <= self.local) | ((j % self.stride) == 0)
        bias = torch.zeros(r1 - r0, k_len, device=device, dtype=q.dtype)
        bias[~keep] = float("-inf")
        return bias


# --------------------------------------------------------------------------- #
# A6b - FreeLOC VRPR (Video-based Relative Position Re-encoding), native core Wan
# --------------------------------------------------------------------------- #
# PORTED FROM: https://github.com/Westlake-AGI-Lab/FreeLOC (Apache-2.0) - wan/modules/model_freeloc.py
#   (WanSelfAttention.forward rp_map 'vrpr' branch, generate_VRPR_mask_mod) and wan/modules/attention.py
#   (vrpr_attention). Paper: arXiv:2603.25209. Re-expressed for ComfyUI core Wan (comfy/ldm/wan/model.py):
#   the official code runs one attention per tier over its key set and merges the five partial outputs by
#   their log-sum-exp. _vrpr_attention does the same with a blockwise online softmax (running max / sum, which
#   IS the LSE merge): per query block it visits only the key range of each tier's frame-offset band, so peak
#   extra memory is O(batch * heads * q_block * k_block), capped by max_block_elems.
#   Difference vs official: the diag tier width uses the real tokens-per-frame, not a fixed 1560.
_VRPR_DEFAULT_LAYERS = "0,1,4,6,7,9,10,11,13,14,15,16,18,22,23,24,25"   # official default_rope_relative_layers


def _vrpr_round128(n):
    return int(math.ceil(n / 128) * 128)


def _vrpr_positions(f, w1, w2, g1, g2, clip_max):
    """Official temporal position lists (FreeLOC model.py, rp_map 'vrpr'): A/B for the near tier, C/D far tier."""
    fp = torch.arange(f, dtype=torch.long)
    a = (fp // g1 + w1 - w1 / g1).to(dtype=torch.long)
    b = fp // g1
    c = torch.clip(fp // g2 + w2 - w2 // g2 - (w2 - w1) // g1, max=clip_max).to(dtype=torch.long)
    d = fp // g2
    return a, b, c, d


def _vrpr_freqs(rope_embedder, t_pos, h, w, device, dtype):
    """Core rope_encode() with an arbitrary temporal position per frame (spatial axes unchanged)."""
    f = t_pos.shape[0]
    ids = torch.zeros((f, h, w, 3), device=device, dtype=dtype)
    ids[:, :, :, 0] = ids[:, :, :, 0] + t_pos.to(device=device, dtype=dtype).reshape(-1, 1, 1)
    ids[:, :, :, 1] = ids[:, :, :, 1] + torch.linspace(0, h - 1, steps=h, device=device, dtype=dtype).reshape(1, -1, 1)
    ids[:, :, :, 2] = ids[:, :, :, 2] + torch.linspace(0, w - 1, steps=w, device=device, dtype=dtype).reshape(1, 1, -1)
    return rope_embedder(ids.reshape(1, -1, 3)).movedim(1, 2)


_VRPR_MAX_BLOCK_ELEMS = int(os.environ.get("WNE_VRPR_MAX_BLOCK_ELEMS", str(1 << 26)))   # fp32 logits per block
_VRPR_WARNED = set()


def _vrpr_warn_once(key, msg, *args):
    if key not in _VRPR_WARNED:
        _VRPR_WARNED.add(key)
        log.warning(msg, *args)


def _vrpr_tiers(freqs, ctx):
    """(q freqs, k freqs, lo, hi): key j is in the tier for query i when lo <= i - j <= hi (None = unbounded)."""
    pa, pb, pc, pd = ctx["freqs"]
    dg, w1, w2 = ctx["diag"], ctx["W1"], ctx["W2"]
    return [(freqs, freqs, -dg, dg), (pa, pb, w1, w2 - 1), (pb, pa, -w2 + 1, -w1), (pc, pd, w2, None),
            (pd, pc, None, -w2)]


def _vrpr_attention(q0, k0, v, freqs, ctx, heads, row_chunk=None, key_chunk=None, max_block_elems=None):
    """VRPR self-attention. q0/k0 = (b, s, n, d) BEFORE RoPE, v = (b, s, n*d).

    Key j for query i (token distance t = i - j, tpf tokens per frame):
      |t| <= (w1-1)*tpf            -> normal RoPE (diag tier)
      W1 <= t < W2 / -W2 < t <= -W1 -> q/k re-encoded with group_size_1 positions (shift 1 / 2)
      t >= W2 / t <= -W2           -> group_size_2 positions, clipped (shift 3 / 4)
    with W1 = round128(w1*tpf), W2 = round128(w2*tpf) as in the official block masks; other keys are masked.
    Blockwise online softmax over (query block x key block), visiting per tier only its band's key range;
    q/k are rotated per block (fp32 for the block only). Peak extra memory ~ 3 * b*n*row_chunk*key_chunk fp32.
    """
    from comfy.ldm.flux.math import apply_rope1
    b, s, n, d = q0.shape
    cap = int(max_block_elems or _VRPR_MAX_BLOCK_ELEMS)
    side = max(16, int(math.isqrt(max(1, cap // max(1, b * n)))))
    rc = int(row_chunk or min(s, side))
    kc = int(key_chunk or min(s, max(16, cap // max(1, b * n * rc))))
    scale = d ** -0.5
    out = torch.empty(b, s, n, d, device=v.device, dtype=v.dtype)
    v4 = v.view(b, s, n, d)
    tiers = _vrpr_tiers(freqs, ctx)
    for r0 in range(0, s, rc):
        r1 = min(s, r0 + rc)
        mx = torch.full((b, n, r1 - r0, 1), float("-inf"), device=v.device, dtype=torch.float32)
        den = torch.zeros((b, n, r1 - r0, 1), device=v.device, dtype=torch.float32)
        acc = torch.zeros((b, n, r1 - r0, d), device=v.device, dtype=torch.float32)
        ti = torch.arange(r0, r1, device=v.device).view(-1, 1)
        for fq, fk, lo, hi in tiers:
            j0 = 0 if hi is None else max(0, r0 - hi)
            j1 = s if lo is None else min(s, r1 - lo)      # exclusive
            if j0 >= j1:
                continue
            qt = apply_rope1(q0[:, r0:r1], fq[:, r0:r1]).float().transpose(1, 2)   # (b, n, rq, d)
            for c0 in range(j0, j1, kc):
                c1 = min(j1, c0 + kc)
                t = ti - torch.arange(c0, c1, device=v.device).view(1, -1)
                m = torch.ones_like(t, dtype=torch.bool)
                if lo is not None:
                    m &= t >= lo
                if hi is not None:
                    m &= t <= hi
                if not bool(m.any()):
                    continue
                kt = apply_rope1(k0[:, c0:c1], fk[:, c0:c1]).float().transpose(1, 2)
                sc = torch.matmul(qt, kt.transpose(-1, -2)).mul_(scale).masked_fill_(~m, float("-inf"))
                del kt
                nm = torch.maximum(mx, sc.amax(dim=-1, keepdim=True))
                safe = torch.where(torch.isinf(nm), torch.zeros_like(nm), nm)
                corr = torch.exp(mx - safe)
                p = torch.exp(sc.sub_(safe))
                del sc
                den = den * corr + p.sum(dim=-1, keepdim=True)
                acc = acc * corr + torch.matmul(p, v4[:, c0:c1].float().transpose(1, 2))
                del p
                mx = nm
        out[:, r0:r1] = (acc / den).transpose(1, 2).to(v.dtype)
    return out.reshape(b, s, n * d)


def _vrpr_self_attn_forward(mod, orig_forward, idx=0):
    def forward(x, freqs, transformer_options={}):
        ctx = transformer_options.get("wne_vrpr")
        patches = transformer_options.get("patches", {})
        b, s = x.shape[:2]
        if ctx is not None and patches.get("attn1_patch"):
            _vrpr_warn_once("attn1_patch", "[WanNodeExperiments] FreeLOC VRPR: an attn1_patch is active; VRPR "
                            "is skipped on those blocks (native attention + attn1_patch run instead)")
        if ctx is None or patches.get("attn1_patch") or s != ctx["seq"] or freqs.shape[1] != s:
            return orig_forward(x, freqs, transformer_options=transformer_options)
        n, d = mod.num_heads, mod.head_dim
        q0 = mod.norm_q(mod.q(x)).view(b, s, n, d)
        k0 = mod.norm_k(mod.k(x)).view(b, s, n, d)
        v = mod.v(x).view(b, s, n * d)
        return mod.o(_vrpr_attention(q0, k0, v, freqs, ctx, n, max_block_elems=ctx.get("max_block_elems")))
    return forward


def _install_vrpr(m, w1, w2, g1, g2, clip_max, skip_layers):
    """Patch a CLONE: DIFFUSION_MODEL wrapper builds the re-encoded RoPE per forward; object patches swap
    self_attn.forward on the VRPR blocks (blocks listed in skip_layers keep native attention, as in FreeLOC)."""
    import comfy.patcher_extension as pe
    dm = m.get_model_object("diffusion_model")
    blocks = getattr(dm, "blocks", None)
    if blocks is None or not hasattr(dm, "rope_embedder"):
        log.warning("[WanNodeExperiments] FreeLOC VRPR: model is not core Wan (no blocks/rope_embedder); VRPR inactive")
        return 0
    patch_size = dm.patch_size

    def wrapper(executor, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kw):
        topts = transformer_options
        if time_dim_concat is None and "reference_latent" not in kw and x.dim() == 5:
            f = (x.shape[2] + patch_size[0] // 2) // patch_size[0]
            h = (x.shape[3] + patch_size[1] // 2) // patch_size[1]
            w = (x.shape[4] + patch_size[2] // 2) // patch_size[2]
            tpf = h * w
            mdl = executor.class_obj
            if transformer_options.get("rope_options") is not None:
                _vrpr_warn_once("rope_options", "[WanNodeExperiments] FreeLOC VRPR: transformer_options "
                                "rope_options (RoPE scale/shift) is set; VRPR falls back to native attention")
                return executor(x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kw)
            a, bp, c, d = _vrpr_positions(f, w1, w2, g1, g2, clip_max)
            fr = [_vrpr_freqs(mdl.rope_embedder, p, h, w, x.device, x.dtype) for p in (a, bp, c, d)]
            topts = dict(transformer_options)
            topts["wne_vrpr"] = {"seq": f * tpf, "freqs": fr, "diag": (w1 - 1) * tpf,
                                 "W1": _vrpr_round128(w1 * tpf), "W2": _vrpr_round128(w2 * tpf)}
        return executor(x, timestep, context, clip_fea, time_dim_concat, topts, **kw)

    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "wne_freeloc_vrpr", wrapper)
    count = 0
    for i, blk in enumerate(blocks):
        if i in skip_layers:
            continue
        sa = blk.self_attn
        key = f"diffusion_model.blocks.{i}.self_attn.forward"
        prev = m.object_patches.get(key)
        if prev is not None:
            _vrpr_warn_once("objpatch", "[WanNodeExperiments] FreeLOC VRPR: %s is already patched by another node "
                            "(e.g. FETA); VRPR replaces it on VRPR frames and calls it otherwise", key)
        m.add_object_patch(key, _vrpr_self_attn_forward(sa, prev if prev is not None else sa.forward, i))
        count += 1
    return count


def _parse_layers(text):
    out = set()
    for tok in str(text or "").replace(";", ",").split(","):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out


class FreeLOCCorrection:
    """A6. FreeLOC — Layer-Adaptive OOD Correction (arXiv:2603.25209,
    Westlake-AGI-Lab/FreeLOC).

    VRPR (Video-based Relative Position Re-encoding) + TSA (Tiered Sparse
    Attention) with layer-adaptive probing. TSA is applied via the attention
    interceptor on native ComfyUI; VRPR params are written to transformer_options
    (frame-level RoPE re-encoding needs model RoPE access — exact on the Kijai
    path). ``probe_calibration_path`` loads per-layer sensitivity flags if present.

    ``vrpr_mode=native_rope`` (L9.414) binds VRPR's temporal RoPE re-encoding into core Wan self-attention
    on a patcher clone (default options_only = previous behaviour).

    Credits: Wan 2.2 wrapper foundations by Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Diffusion model to patch with FreeLOC long-video OOD corrections."}),
                "enable_vrpr": ("BOOLEAN", {"default": True,
                                            "tooltip": "Enable Video-based Relative Position Re-encoding options on the model for extended sequence lengths."}),
                "enable_tsa": ("BOOLEAN", {"default": True,
                                           "tooltip": "Enable Tiered Sparse Attention to keep a dense local window and stride distant keys."}),
                "probe_calibration_path": ("STRING", {"default": "", "multiline": False,
                                                      "tooltip": "Optional path to a layer-probe file specifying which layers use TSA; empty applies TSA to all layers."}),
            },
            "optional": {
                "local_window": ("INT", {"default": 512, "min": 16, "max": 100000,
                                         "tooltip": "Token distance kept dense in Tiered Sparse Attention. Raising retains more nearby context; lowering increases sparsity."}),
                "sparse_stride": ("INT", {"default": 4, "min": 2, "max": 64,
                                          "tooltip": "Key stride kept outside the local window. Raising makes distant attention sparser; lowering retains more distant tokens."}),
                # L7.136 (6): appended last; "tokens" = the legacy mask above (default, unchanged)
                "tsa_unit": (["tokens", "paper_frames"], {"default": "tokens",
                    "tooltip": "tokens = legacy mask (local_window tokens + sparse_stride). paper_frames = FreeLOC Eq. 4 "
                               "in latent frames: dense below D1, frame 0 a sink, spatial strips up to D2, pruned beyond "
                               "(experimental; latent-frame reading of the paper's frames is an assumption)."}),
                "tsa_d1": ("INT", {"default": 8, "min": 1, "max": 1024,
                    "tooltip": "paper_frames: dense window D1 in latent frames (paper: 8 for Wan2.1)."}),
                "tsa_d2": ("INT", {"default": 16, "min": 2, "max": 4096,
                    "tooltip": "paper_frames: striped tier ends at D2 latent frames (paper: 16 for 2x, 24 for 4x on Wan2.1)."}),
                "tsa_alpha": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 64.0, "step": 0.1,
                    "tooltip": "paper_frames: alpha in Ds = floor(n*D1 / (alpha*(D2-D1))) (paper: 4)."}),
                # L9.414: appended last; "options_only" = the old behaviour (VRPR settings written, RoPE untouched)
                "vrpr_mode": (["options_only", "native_rope"], {"default": "options_only",
                    "tooltip": "options_only = previous behaviour (no RoPE change). native_rope = FreeLOC VRPR on core "
                               "Wan: distant frames attend with re-encoded (grouped, clipped) temporal RoPE positions "
                               "(experimental, image quality NOT VERIFIED; blockwise attention, slower than native; block memory cap env "
                               "WNE_VRPR_MAX_BLOCK_ELEMS). Presets are in LATENT frames (81 latent ~ 321 pixel frames). Diag "
                               "width uses the real tokens per frame (official code fixes 1560)."}),
                "vrpr_window_1": ("INT", {"default": 10, "min": 2, "max": 1024,
                    "tooltip": "native_rope: near tier starts at this many latent frames (official 81-latent-frame preset: 10; 41-latent preset: 12)."}),
                "vrpr_window_2": ("INT", {"default": 14, "min": 3, "max": 4096,
                    "tooltip": "native_rope: far tier starts at this many latent frames (official 81-latent-frame preset: 14; 41-latent preset: 20)."}),
                "vrpr_group_1": ("INT", {"default": 2, "min": 1, "max": 64,
                    "tooltip": "native_rope: frames grouped per position in the near tier (official: 2)."}),
                "vrpr_group_2": ("INT", {"default": 8, "min": 1, "max": 256,
                    "tooltip": "native_rope: frames grouped per position in the far tier (official: 8)."}),
                "vrpr_clip_max": ("INT", {"default": 20, "min": 1, "max": 4096,
                    "tooltip": "native_rope: highest re-encoded far-tier position (official: 20)."}),
                "vrpr_skip_layers": ("STRING", {"default": _VRPR_DEFAULT_LAYERS,
                    "tooltip": "native_rope: comma list of blocks that keep native RoPE (official Wan2.1 default)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Cloned MODEL patched with FreeLOC VRPR options and optional Tiered Sparse Attention; connect to a sampler.",)
    FUNCTION = "patch"
    CATEGORY = CAT_LONG
    DESCRIPTION = "FreeLOC VRPR + tiered sparse attention for long video."

    def patch(self, model, enable_vrpr, enable_tsa, probe_calibration_path, local_window=512, sparse_stride=4,
              tsa_unit="tokens", tsa_d1=8, tsa_d2=16, tsa_alpha=4.0, vrpr_mode="options_only", vrpr_window_1=10,
              vrpr_window_2=14, vrpr_group_1=2, vrpr_group_2=8, vrpr_clip_max=20,
              vrpr_skip_layers=_VRPR_DEFAULT_LAYERS):
        try:
            m = compat.clone_model(model)
            layer_flags = None
            cal = (probe_calibration_path or "").strip()
            if cal:
                if not os.path.exists(cal):
                    raise FileNotFoundError(cal)
                try:
                    data = torch.load(cal, map_location="cpu", weights_only=True)
                    layer_flags = [bool(v) for v in (data.get("tsa_layers", []) if isinstance(data, dict) else data)]
                    log.info("[WanNodeExperiments] FreeLOC probe loaded: %d layers", len(layer_flags))
                except Exception as exc:  # noqa: BLE001
                    log.warning("[WanNodeExperiments] FreeLOC probe unreadable (%s); applying to all layers", exc)

            compat.set_transformer_option(m, "wne_freeloc", {
                "vrpr": bool(enable_vrpr), "tsa": bool(enable_tsa),
                "local_window": local_window, "sparse_stride": sparse_stride})

            if enable_vrpr and vrpr_mode == "native_rope":
                if vrpr_window_2 <= vrpr_window_1:
                    raise ValueError("vrpr_window_2 must be larger than vrpr_window_1.")
                if compat.detect_model(m) == "wanvideo" or not hasattr(m, "add_object_patch"):
                    log.warning("[WanNodeExperiments] FreeLOC VRPR native_rope needs a core ComfyUI Wan MODEL; inactive")
                else:
                    n = _install_vrpr(m, int(vrpr_window_1), int(vrpr_window_2), int(vrpr_group_1),
                                      int(vrpr_group_2), int(vrpr_clip_max), _parse_layers(vrpr_skip_layers))
                    log.info("[WanNodeExperiments] FreeLOC VRPR native_rope on %d blocks", n)

            if enable_tsa:
                modifier = _TSAModifier(local_window, sparse_stride, layer_flags)

                def unet_wrapper(apply_model, args):
                    mod = modifier
                    x = args.get("input")
                    if tsa_unit == "paper_frames" and torch.is_tensor(x) and x.dim() == 5:
                        tpf = math.ceil(x.shape[-2] / 2) * math.ceil(x.shape[-1] / 2)   # Wan patch_size (1, 2, 2)
                        mod = _TSAModifier(local_window, sparse_stride, layer_flags, tokens_per_frame=tpf,
                                           d1=tsa_d1, d2=tsa_d2, alpha=tsa_alpha)
                    with compat.attention_modifier(mod):
                        return apply_model(args["input"], args["timestep"], **args["c"])

                compat.set_unet_wrapper(m, unet_wrapper)
            return (m,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, enable_vrpr, enable_tsa, probe_calibration_path, **kw):
        sig = f"freeloc-{enable_vrpr}-{enable_tsa}-{probe_calibration_path}"
        if kw.get("tsa_unit", "tokens") != "tokens":
            sig += f"-{kw['tsa_unit']}-{kw.get('tsa_d1', 8)}-{kw.get('tsa_d2', 16)}-{kw.get('tsa_alpha', 4.0)}"
        if kw.get("vrpr_mode", "options_only") != "options_only":
            sig += "-vrpr-" + "-".join(str(kw.get(k, "")) for k in (
                "vrpr_mode", "vrpr_window_1", "vrpr_window_2", "vrpr_group_1", "vrpr_group_2", "vrpr_clip_max",
                "vrpr_skip_layers"))
        if probe_calibration_path and os.path.exists(probe_calibration_path):
            sig += f"-{os.path.getmtime(probe_calibration_path)}"
        return sig


# --------------------------------------------------------------------------- #
# A8 — FreeInit noise reinitialization
# --------------------------------------------------------------------------- #
class FreeInitNoise:
    """A8. FreeInit (Wu et al., arXiv:2312.07537).

    Reinitializes a latent by keeping its low-frequency structure and replacing
    the high-frequency content with fresh Gaussian noise (``freq_mix_3d`` with the
    chosen low-pass filter), repeated ``num_iters`` times. This is the core
    FreeInit reinitialization step — feed it a first-pass latent to remove
    temporal jitter, or loop it with a sampler for full FreeInit.

    Credits: Wan 2.2 wrapper foundations by Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Input latent whose low frequencies are preserved and high frequencies reinitialized with noise."}),
                "num_iters": ("INT", {"default": 1, "min": 1, "max": 10,
                                      "tooltip": "Number of frequency-mixing passes to apply. Raising reinforces the low-frequency mixing; lowering stays closer to one pass."}),
                "filter_method": (["gaussian", "butterworth", "ideal", "box"], {"default": "butterworth",
                                                                                 "tooltip": "3D low-pass filter shape used to separate low-frequency structure from high-frequency noise."}),
                "d_s": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Normalized spatial cutoff frequency. Raising preserves more spatial detail from the input latent; lowering replaces more with fresh noise."}),
                "d_t": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Normalized temporal cutoff frequency. Raising preserves more temporal motion structure; lowering injects more fresh temporal noise."}),
            },
            "optional": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                                 "tooltip": "Random seed for generating the high-frequency Gaussian noise."}),
                "butterworth_n": ("INT", {"default": 4, "min": 1, "max": 16,
                                          "tooltip": "Filter order when filter_method is butterworth. Raising sharpens the frequency cutoff; lowering makes the transition smoother."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("LATENT whose low frequencies come from the input latent and high frequencies are replaced with fresh Gaussian noise; connect to a sampler.",)
    FUNCTION = "reinit"
    CATEGORY = CAT_SAMPLING
    DESCRIPTION = "FreeInit low-frequency noise reinitialization."

    def reinit(self, latent, num_iters, filter_method, d_s, d_t, seed=0, butterworth_n=4):
        try:
            samples = latent["samples"]
            if samples.dim() < 3:
                raise RuntimeError("RuntimeError: latent must have at least [B,C,(T),H,W] dims")
            thw = tuple(samples.shape[-3:])  # (T,H,W) for video, (C,H,W) for image
            lpf = get_freq_filter(thw, samples.device, filter_method, butterworth_n, d_s, d_t,
                                  dtype=torch.float32)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            x = samples
            for _ in range(int(num_iters)):
                noise = torch.randn(x.shape, generator=gen).to(x.device, x.dtype)
                x = freq_mix_3d(x, noise, lpf)
            out = dict(latent)
            out["samples"] = x
            return (out,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, latent, num_iters, filter_method, d_s, d_t, seed=0, butterworth_n=4):
        return f"freeinit-{num_iters}-{filter_method}-{d_s}-{d_t}-{seed}-{butterworth_n}"


# --------------------------------------------------------------------------- #
# C4 — MotionMax flow-guided noise scheduling
# --------------------------------------------------------------------------- #
_RAFT_CACHE = {}  # device -> RAFT-small model (L9.111)


def _compute_flow_raft(frames):
    """BACKWARD optical flow between consecutive frames via torchvision RAFT (small).

    ``frames`` is [T,3,H,W] in 0..1. Returns flow [T-1,2,H,W] where flow[i] = F_{i+1 -> i}, i.e. frame i+1 at x
    matches frame i at x + flow[i]; so ``_warp(frame_i, flow[i])`` moves frame i's content into frame i+1's geometry.
    (L7.16: it returned the FORWARD flow, which warped the previous frame the wrong way - measured on a +3 px/frame
    shift the warped frame was 0.223 off the target, worse than not warping at all, 0.115.)
    Falls back to Farneback (opencv) then to zero-flow with a warning.
    """
    try:
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

        import torch.nn.functional as F

        dev = frames.device
        model = _RAFT_CACHE.get(str(dev))
        if model is None:  # L9.111: build (and fetch weights) once per device, not on every call
            model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).eval().to(dev)
            _RAFT_CACHE.clear()
            _RAFT_CACHE[str(dev)] = model
        T, _, H, W = frames.shape
        # L9.111: torchvision RAFT needs H and W divisible by 8 (latent sizes like 60x104 are not, which made
        # RAFT raise and fall back to Farneback). Run at a multiple of 8, at least 128 px, then map back.
        rh = max(128, -(-H // 8) * 8)
        rw = max(128, -(-W // 8) * 8)
        f = frames * 2.0 - 1.0  # RAFT expects [-1,1]
        if (rh, rw) != (H, W):
            f = F.interpolate(f, size=(rh, rw), mode="bilinear", align_corners=False)
        flows = []
        with torch.no_grad():
            for i in range(T - 1):
                _c2c_interrupt_check()  # L9.525 Stop button
                out = model(f[i + 1:i + 2], f[i:i + 1])[-1]
                flows.append(out[0])
        flow = torch.stack(flows, 0)
        if (rh, rw) != (H, W):
            flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False)
            flow = torch.stack((flow[:, 0] * (W / rw), flow[:, 1] * (H / rh)), dim=1)
        return flow
    except Exception as exc:  # noqa: BLE001
        log.warning("[WanNodeExperiments] MotionMax: RAFT unavailable (%s); trying Farneback", exc)
    try:
        import numpy as np

        gray = (frames.mean(1).clamp(0, 1).cpu().numpy() * 255).astype("uint8")  # [T,H,W]
        flows = []
        for i in range(gray.shape[0] - 1):
            _c2c_interrupt_check()  # L9.525 Stop button
            fl = cv2.calcOpticalFlowFarneback(gray[i + 1], gray[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flows.append(torch.from_numpy(fl).permute(2, 0, 1).float())
        return torch.stack(flows, 0).to(frames.device)
    except Exception as exc:  # noqa: BLE001
        log.warning("[WanNodeExperiments] MotionMax: Farneback failed (%s); zero flow", exc)
        T, _, H, W = frames.shape
        return torch.zeros(max(T - 1, 1), 2, H, W, device=frames.device)


def _warp(x, flow):
    """Backward-warp [C,H,W] by flow [2,H,W] (pixels) using grid_sample."""
    import torch.nn.functional as F

    C, H, W = x.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=x.device, dtype=x.dtype),
        torch.arange(W, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    gx = (xx + flow[0]) / max(W - 1, 1) * 2 - 1
    gy = (yy + flow[1]) / max(H - 1, 1) * 2 - 1
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
    return F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True)[0]


class MotionMaxNoiseInit:
    """C4. MotionMax — Flow-Guided Noise Scheduling.

    Computes optical flow from a reference video (torchvision RAFT, opencv
    fallback) and warps the latent's per-frame content along the motion paths so
    the model locks source motion immediately in V2V. ``flow_strength`` blends
    warped vs. original; ``motion_extrapolation`` repeats the last flow to extend
    motion past the reference.

    Credits: Wan 2.2 wrapper foundations by Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Input noise or video latent to warp along the reference motion."}),
                "reference_video": ("IMAGE", {"tooltip": "Reference video frames used to estimate optical flow between consecutive frames."}),
                "flow_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                            "tooltip": "Blend weight of the flow-warped previous latent frame into each frame. Raising locks motion more strongly to the reference; lowering keeps independent noise."}),
                "motion_extrapolation": ("INT", {"default": 0, "min": 0, "max": 64,
                                                 "tooltip": "Number of trailing latent frames that extend motion past the reference: the reference is mapped onto the first T - N latent frames and its last optical flow is repeated for the last N. 0 stretches the reference over the whole latent."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("LATENT whose frames are warped along reference optical flow to align initial motion; connect to a sampler.",)
    FUNCTION = "init"
    CATEGORY = CAT_SAMPLING
    DESCRIPTION = "Flow-guided noise structuring along reference motion (RAFT)."

    def init(self, latent, reference_video, flow_strength, motion_extrapolation):
        try:
            import torch.nn.functional as F

            samples = latent["samples"]
            if flow_strength <= 0 or reference_video is None or reference_video.shape[0] < 2:
                return (latent,)

            # latent dims: video [B,C,T,h,w] (preferred) or image [B,C,h,w]
            if samples.dim() == 5:
                B, C, T, h, w = samples.shape
            elif samples.dim() == 4:
                B, C, h, w = samples.shape
                T = 1
                samples = samples.unsqueeze(2)
            else:
                return (latent,)

            # reference [F,H,W,3] -> [T,3,h,w]
            ref = reference_video.permute(0, 3, 1, 2)  # [F,3,H,W]
            ref = F.interpolate(ref, size=(h, w), mode="bilinear", align_corners=False)
            Fr = ref.shape[0]
            # L9.111: motion_extrapolation = number of trailing latent frames NOT covered by the reference;
            # the reference is mapped onto the first T - motion_extrapolation frames and the last flow is
            # repeated for the rest (it used to be appended after flows that were never read).
            T_ref = max(2, T - int(motion_extrapolation)) if T >= 2 else T
            if Fr != T_ref:
                idx = torch.linspace(0, Fr - 1, T_ref).round().long().clamp(0, Fr - 1)
                ref = ref[idx]
            flows = _compute_flow_raft(ref.to(samples.device))  # [T_ref-1,2,h,w]

            need = T - 1 - flows.shape[0]
            if need > 0 and flows.shape[0] > 0:
                flows = torch.cat([flows, flows[-1:].repeat(need, 1, 1, 1)], 0)

            out = samples.clone()
            for b in range(B):
                _c2c_interrupt_check()  # L9.525 Stop button
                for ti in range(1, T):
                    _c2c_interrupt_check()  # L9.525 Stop button
                    fi = min(ti - 1, flows.shape[0] - 1)
                    warped = _warp(samples[b, :, ti - 1], flows[fi].to(samples.dtype))
                    out[b, :, ti] = (1.0 - flow_strength) * samples[b, :, ti] + flow_strength * warped

            if latent["samples"].dim() == 4:
                out = out.squeeze(2)
            res = dict(latent)
            res["samples"] = out
            return (res,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, latent, reference_video, flow_strength, motion_extrapolation):
        return f"motionmax-{flow_strength}-{motion_extrapolation}"


# --------------------------------------------------------------------------- #
# Forked scheduling/sampling (Phase 2) — refined from Kijai's sampler/schedulers
# --------------------------------------------------------------------------- #
def _flow_sigmas(steps, shift, denoise):
    """Flow-matching sigma schedule with Wan/SD3-style shift.

    sigma(t) = shift * t / (1 + (shift - 1) * t), for t in (1 -> 0]. Returns a
    1-D SIGMAS tensor of length steps+1 (ending at 0), honouring ``denoise``.
    """
    steps = max(1, int(steps))
    total = steps if denoise >= 1.0 else max(1, int(round(steps / max(denoise, 1e-3))))
    t = torch.linspace(1.0, 0.0, total + 1, dtype=torch.float32)
    s = float(shift)
    sig = s * t / (1.0 + (s - 1.0) * t)
    sig[-1] = 0.0
    if denoise < 1.0:
        sig = sig[-(steps + 1):]
    return sig


class WanFlowScheduler:
    """Wan flow-matching scheduler → SIGMAS (for SamplerCustomAdvanced).

    Standalone flow-shift sigma schedule used by Wan 2.2. Refined from the
    scheduling logic in Kijai's WanVideoWrapper; emits native ComfyUI SIGMAS so
    it chains with native SamplerCustom(Advanced).

    Credits: Wan scheduling studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {"default": 20, "min": 1, "max": 1000,
                                  "tooltip": "Number of sampling steps in the returned sigma schedule. Raising yields finer denoising steps; lowering speeds up sampling."}),
                "shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1,
                                    "tooltip": "Flow-matching shift (Wan 2.2 typically 3-8)."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Fraction of the sigma schedule to run. Raising toward 1.0 denoises from higher noise; lowering preserves more of the input latent."}),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    OUTPUT_TOOLTIPS = ("1-D flow-matching sigma schedule tensor ending at 0; connect to SamplerCustomAdvanced or compatible sigma inputs.",)
    FUNCTION = "get_sigmas"
    CATEGORY = CAT_SAMPLING
    DESCRIPTION = "Wan flow-matching sigma schedule (shift) as native SIGMAS."

    def get_sigmas(self, steps, shift, denoise):
        try:
            if denoise <= 0:
                return (torch.zeros(1, dtype=torch.float32),)
            return (_flow_sigmas(steps, shift, denoise),)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, steps, shift, denoise):
        return f"wanflowsched-{steps}-{shift}-{denoise}"


class WanModelSamplingShift:
    """Patch a model with Wan/SD3 flow-matching shift (ModelSamplingDiscreteFlow).

    Equivalent to ComfyUI's ModelSamplingSD3 but exposed here for Wan; sets the
    flow shift on the model's sampling so native KSampler/SamplerCustom resolve
    the correct sigma curve. Falls back to storing the shift in
    transformer_options on Kijai's WANVIDEOMODEL.

    Credits: Wan shift handling studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Diffusion model to patch with the flow-matching shift parameter."}),
                "shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1,
                                    "tooltip": "Discrete flow time-shift parameter. Raising allocates more steps to higher noise levels; lowering focuses more on fine detail."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Cloned MODEL patched with ModelSamplingDiscreteFlow shift settings (or transformer_options fallback); connect to KSampler or SamplerCustom.",)
    FUNCTION = "patch"
    CATEGORY = CAT_SAMPLING
    DESCRIPTION = "Apply Wan/SD3 flow-matching shift to the model sampling."

    def patch(self, model, shift):
        try:
            m = compat.clone_model(model)
            try:
                import comfy.model_sampling as cms

                class _Adv(cms.ModelSamplingDiscreteFlow, cms.CONST):
                    pass

                ms = _Adv(model.model.model_config)
                ms.set_parameters(shift=float(shift), multiplier=1000)
                m.add_object_patch("model_sampling", ms)
            except Exception as exc:  # noqa: BLE001
                log.warning("[WanNodeExperiments] WanModelSamplingShift: native patch "
                            "unavailable (%s); storing in transformer_options", exc)
                compat.set_transformer_option(m, "wne_flow_shift", float(shift))
            return (m,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, shift, **kw):
        return f"wanshift-{shift}"


NODE_CLASS_MAPPINGS = {
    "WNE_AnyFlowModelLoader": AnyFlowModelLoader,
    "WNE_WanMoECache": WanMoECache,
    "WNE_UltraViCoAttentionDecay": UltraViCoAttentionDecay,
    "WNE_FreeLOCCorrection": FreeLOCCorrection,
    "WNE_FreeInitNoise": FreeInitNoise,
    "WNE_MotionMaxNoiseInit": MotionMaxNoiseInit,
    "WNE_WanFlowScheduler": WanFlowScheduler,
    "WNE_WanModelSamplingShift": WanModelSamplingShift,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WNE_AnyFlowModelLoader": "AnyFlow Any-Step Loader (WNE)",
    "WNE_WanMoECache": "Wan MoE-Aware Cache (WNE)",
    "WNE_UltraViCoAttentionDecay": "RIFLEx + UltraViCo Attention Decay (WNE)",
    "WNE_FreeLOCCorrection": "FreeLOC OOD Correction (WNE)",
    "WNE_FreeInitNoise": "FreeInit Noise Reinit (WNE)",
    "WNE_MotionMaxNoiseInit": "MotionMax Flow Noise Init (WNE)",
    "WNE_WanFlowScheduler": "Wan Flow Scheduler · sigmas (WNE)",
    "WNE_WanModelSamplingShift": "Wan Model Sampling Shift (WNE)",
}
