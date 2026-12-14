"""
loaders.py — unified Wan 2.2 model loaders (Phase 2).

Forked/refined from the loading patterns in **Kijai**'s ComfyUI-WanVideoWrapper
(`nodes_model_loading.py`, `gguf/`) and **wuwukaka**'s ComfyUI-WanAnimatePlus,
both Apache-2.0. Studied to extract: base-precision/fp8 dtype handling, GGUF
dequant, VACE module loading, and the Wan 2.2 high/low-noise MoE expert split.

Design choice (deliberate, documented in MODIFICATIONS.md): these loaders emit
the **native ComfyUI `MODEL`** type via ``comfy.sd`` rather than Kijai's private
``WANVIDEOMODEL``. That keeps the pack truly standalone (no diffsynth / no
vendored model module) and 100% compatible with native ``KSampler`` *and* every
node in this pack — while my dual-mode ``compat`` layer still maps onto Kijai's
``WANVIDEOMODEL`` when one is passed in elsewhere.

GPU: weights load straight to the offload device where possible; fp8 dtypes and
an explicit ``force_offload`` (soft cache empty + gc) cover low-VRAM use.

All ``comfy`` / ``folder_paths`` imports are lazy so this module imports cleanly
without a running ComfyUI (for the standalone import check).
"""

from __future__ import annotations

import gc

import torch

from .compat import log, humanise

CATEGORY = "WanNodeExperiments/Loaders"

_DTYPES = ["default", "fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2"]


def _folder_list(*keys):
    """Filenames for given folder_paths keys; safe if folder_paths is absent."""
    try:
        import folder_paths

        out = []
        for k in keys:
            try:
                out += folder_paths.get_filename_list(k)
            except Exception:  # noqa: BLE001
                pass
        # de-dupe, keep order
        seen = set()
        return [x for x in out if not (x in seen or seen.add(x))]
    except Exception:  # noqa: BLE001
        return []


def _model_field(*keys):
    lst = _folder_list(*keys)
    if lst:
        return (lst, {"tooltip": "Model file from ComfyUI/models/diffusion_models (or unet)."})
    return ("STRING", {"default": "", "tooltip": "Path/name of the diffusion model file."})


def _dtype_options(name):
    """Map a dtype label to comfy load_diffusion_model model_options."""
    opts = {}
    if name == "fp16":
        opts["dtype"] = torch.float16
    elif name == "bf16":
        opts["dtype"] = torch.bfloat16
    elif name == "fp8_e4m3fn":
        opts["dtype"] = torch.float8_e4m3fn
        opts["fp8_optimizations"] = True
    elif name == "fp8_e5m2":
        opts["dtype"] = torch.float8_e5m2
        opts["fp8_optimizations"] = True
    return opts


def _resolve_path(name):
    import folder_paths

    for key in ("diffusion_models", "unet", "unet_gguf"):
        try:
            p = folder_paths.get_full_path(key, name)
            if p:
                return p
        except Exception:  # noqa: BLE001
            pass
    # already an absolute/relative path?
    import os

    if os.path.exists(name):
        return name
    # L7.87: FileNotFoundError(name) alone read "Error: " when the name was empty, and never said where we looked
    raise FileNotFoundError(f"Wan model {name!r} is not in models/diffusion_models, models/unet or models/unet_gguf "
                            "(nor an existing path). Pick a file from the list or copy it there.")


def _clean_vram():
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_native(name, weight_dtype, force_offload):
    """Load a diffusion model file → native ComfyUI MODEL (ModelPatcher)."""
    import comfy.sd

    path = _resolve_path(name)
    model_options = _dtype_options(weight_dtype)
    with torch.inference_mode():
        model = comfy.sd.load_diffusion_model(path, model_options=model_options)
    if force_offload:
        _clean_vram()
    log.info("[WanNodeExperiments] loaded Wan model '%s' (dtype=%s)", name, weight_dtype)
    return model


# --------------------------------------------------------------------------- #
# Unified T2V / I2V loader
# --------------------------------------------------------------------------- #
class WanModelLoader:
    """Unified Wan 2.2 T2V/I2V model loader (native MODEL).

    Credits: loading patterns from Kijai (ComfyUI-WanVideoWrapper) & wuwukaka
    (ComfyUI-WanAnimatePlus). T2V vs I2V is a conditioning difference, not a
    loading one — both load the same diffusion transformer here.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": _model_field("diffusion_models", "unet"),
                "weight_dtype": (_DTYPES, {"default": "default",
                                           "tooltip": "Precision used when loading weights (fp16/bf16 or fp8 optimizations for lower VRAM; default uses model dtype)."}),
            },
            "optional": {
                "force_offload": ("BOOLEAN", {"default": False,
                                              "tooltip": "Empty VRAM cache after load (low-VRAM)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Loaded Wan 2.2 diffusion model (native ComfyUI MODEL), ready to connect to samplers or model-patching nodes.",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "Load a Wan 2.2 T2V/I2V diffusion model as native ComfyUI MODEL."

    def load(self, model_name, weight_dtype, force_offload=False):
        try:
            return (_load_native(model_name, weight_dtype, force_offload),)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc


# --------------------------------------------------------------------------- #
# Wan 2.2 MoE expert loader (high-noise + low-noise)
# --------------------------------------------------------------------------- #
class WanMoEExpertLoader:
    """Load the Wan 2.2 MoE pair: high-noise + low-noise expert models.

    Outputs two native MODELs ready for ``WanMoECache`` / ``MoECrossFadeRouter``.

    Credits: Wan 2.2 MoE high/low-noise split studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "high_noise_model": _model_field("diffusion_models", "unet"),
                "low_noise_model": _model_field("diffusion_models", "unet"),
                "weight_dtype": (_DTYPES, {"default": "default",
                                           "tooltip": "Precision used when loading weights (fp16/bf16 or fp8 optimizations for lower VRAM; default uses model dtype)."}),
            },
            "optional": {
                "force_offload": ("BOOLEAN", {"default": True,
                                              "tooltip": "Empty VRAM cache after loading each expert model to reduce peak memory."}),
            },
        }

    RETURN_TYPES = ("MODEL", "MODEL")
    RETURN_NAMES = ("model_high", "model_low")
    OUTPUT_TOOLTIPS = (
        "High-noise Wan 2.2 MoE expert model (native MODEL); connect to WanMoECache, MoECrossFadeRouter, or a high-noise sampler.",
        "Low-noise Wan 2.2 MoE expert model (native MODEL); connect to WanMoECache, MoECrossFadeRouter, or a low-noise sampler.",
    )
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "Load Wan 2.2 high-noise + low-noise MoE expert models."

    def load(self, high_noise_model, low_noise_model, weight_dtype, force_offload=True):
        try:
            mh = _load_native(high_noise_model, weight_dtype, force_offload)
            ml = _load_native(low_noise_model, weight_dtype, force_offload)
            return (mh, ml)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc


_VACE_KEYS = ("vace_blocks.", "vace_patch_embedding.")
_SD_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def _strip_prefix(sd):
    """Drop a common checkpoint prefix so base and VACE keys line up."""
    for pre in _SD_PREFIXES:
        if any(k.startswith(pre) for k in sd):
            return {(k[len(pre):] if k.startswith(pre) else k): v for k, v in sd.items()}
    return sd


def _strip_name(k):
    for pre in _SD_PREFIXES:
        if k.startswith(pre):
            return k[len(pre):]
    return k


def _quant_kind(sd, metadata):
    """'mixed' (core _quantization_metadata), 'scaled_fp8' (legacy marker key) or 'plain'."""
    if metadata and "_quantization_metadata" in metadata:
        return "mixed"
    if any(_strip_name(k) == "scaled_fp8" for k in sd):
        return "scaled_fp8"
    return "plain"


def _scaled_fp8_marker(sd):
    for k, v in sd.items():
        if _strip_name(k) == "scaled_fp8":
            return v
    return None


def merge_vace_metadata(base_sd, vace_sd, base_meta=None, vace_meta=None):
    """L9.414: metadata for the merged state dict (base metadata + VACE quant layers).

    Raises ValueError when the two files use different quantisation formats, because core would
    then read the VACE weights with the wrong (or no) scales and load a silently wrong model.
    """
    import json

    bk, vk = _quant_kind(base_sd, base_meta), _quant_kind(vace_sd, vace_meta)
    if vk != "plain" and bk != vk:
        raise ValueError(
            f"vace_model is quantised ({vk}) but base_model is {bk}: the VACE scales cannot be applied "
            "to this base. Use a base_model and vace_model with the same quantisation "
            "(or a non-quantised vace_model).")
    if vk == "scaled_fp8":
        bm, vm = _scaled_fp8_marker(base_sd), _scaled_fp8_marker(vace_sd)
        if bm.dtype != vm.dtype or bm.nelement() != vm.nelement():
            raise ValueError("base_model and vace_model are both scaled_fp8 but with different fp8 "
                             f"settings ({bm.dtype}/{bm.nelement()} vs {vm.dtype}/{vm.nelement()}).")
    if base_meta is None and vk != "mixed":
        return None
    meta = dict(base_meta or {})
    if bk == "mixed":
        bq = json.loads(base_meta["_quantization_metadata"])
        layers = {_strip_name(k): v for k, v in bq.get("layers", {}).items()
                  if not _strip_name(k).startswith(_VACE_KEYS)}
        if vk == "mixed":
            vq = json.loads(vace_meta["_quantization_metadata"])
            for k, v in vq.get("layers", {}).items():
                if _strip_name(k).startswith(_VACE_KEYS):
                    layers[_strip_name(k)] = v
        bq["layers"] = layers
        meta["_quantization_metadata"] = json.dumps(bq)
    return meta


def merge_vace_state_dict(base_sd, vace_sd):
    """L9.414: base Wan state dict + the VACE keys of ``vace_sd`` -> one state dict.

    Only ``vace_blocks.*`` / ``vace_patch_embedding.*`` are taken from ``vace_sd`` (a Kijai VACE
    module, or a full VACE model), including their quant companions (``.scale_weight``,
    ``.scale_input``, ``.comfy_quant``); every base key (incl. a ``scaled_fp8`` marker) is kept.
    Raises when ``vace_sd`` has no VACE keys.
    """
    base = _strip_prefix(base_sd)
    vace = {k: v for k, v in _strip_prefix(vace_sd).items() if k.startswith(_VACE_KEYS)}
    if not vace:
        raise ValueError("vace_model has no 'vace_blocks.' / 'vace_patch_embedding.' weights - "
                         "it is not a Wan VACE module, so there is nothing to merge.")
    if not any(k.startswith("blocks.") for k in base):
        raise ValueError("base_model has no Wan 'blocks.*' weights - pick the base Wan diffusion model file.")
    merged = {k: v for k, v in base.items() if not k.startswith(_VACE_KEYS)}
    merged.update(vace)
    return merged


def load_vace_merged_patcher(base_path, vace_path, model_options=None, disable_dynamic=False):
    """Build the merged VACE ModelPatcher from two files; also the ``cached_patcher_init`` factory."""
    import comfy.sd
    import comfy.utils

    model_options = dict(model_options or {})
    base_sd, base_meta = comfy.utils.load_torch_file(base_path, return_metadata=True)
    vace_sd, vace_meta = comfy.utils.load_torch_file(vace_path, return_metadata=True)
    meta = merge_vace_metadata(base_sd, vace_sd, base_meta, vace_meta)
    sd = merge_vace_state_dict(base_sd, vace_sd)
    del base_sd, vace_sd
    gc.collect()
    with torch.inference_mode():
        model = comfy.sd.load_diffusion_model_state_dict(sd, model_options=model_options, metadata=meta,
                                                         disable_dynamic=disable_dynamic)
    del sd
    if model is None:
        raise RuntimeError(f"Could not detect a Wan VACE model from {base_path!r} + {vace_path!r}.")
    model.cached_patcher_init = (load_vace_merged_patcher, (base_path, vace_path, model_options))
    return model


def _load_vace_merged(base_name, vace_name, weight_dtype, force_offload):
    model = load_vace_merged_patcher(_resolve_path(base_name), _resolve_path(vace_name),
                                     _dtype_options(weight_dtype))
    if force_offload:
        _clean_vram()
    log.info("[WanNodeExperiments] merged VACE '%s' into '%s' (dtype=%s)", vace_name, base_name, weight_dtype)
    return model


# --------------------------------------------------------------------------- #
# VACE module loader
# --------------------------------------------------------------------------- #
class WanVACELoader:
    """Load a Wan VACE control module file as native MODEL.

    VACE adds control blocks to Wan; here it is loaded as a diffusion model so it
    can be used standalone or merged downstream.

    L9.414: optional ``base_model`` merges the VACE keys (``vace_blocks.*`` +
    ``vace_patch_embedding.*``) into that base Wan file's state dict and builds ONE
    combined native MODEL (ComfyUI detects ``model_type="vace"`` from the merged
    keys). ``base_model="none"`` (default) = the old standalone load, unchanged.

    Credits: VACE handling studied from Kijai (ComfyUI-WanVideoWrapper).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vace_model": _model_field("diffusion_models", "unet"),
                "weight_dtype": (_DTYPES, {"default": "default",
                                           "tooltip": "Precision used when loading VACE weights (fp16/bf16 or fp8 optimizations for lower VRAM; default uses model dtype)."}),
            },
            "optional": {"force_offload": ("BOOLEAN", {"default": False,
                                                     "tooltip": "Empty VRAM cache after loading the VACE model."}),
                         # L9.414 (appended): merge the VACE module into a base Wan model file.
                         "base_model": (["none"] + _folder_list("diffusion_models", "unet"),
                                        {"default": "none",
                                         "tooltip": "Optional base Wan model file. When set, the VACE blocks of "
                                                    "vace_model are merged into it and one combined VACE MODEL is "
                                                    "returned (needs both files in RAM while loading). 'none' = load "
                                                    "vace_model on its own (old behaviour)."})},
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Loaded Wan VACE control module (native ComfyUI MODEL), ready to connect to samplers or downstream merging nodes.",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = "Load a Wan VACE control module as native ComfyUI MODEL."

    def load(self, vace_model, weight_dtype, force_offload=False, base_model="none"):
        try:
            if base_model and base_model != "none":
                return (_load_vace_merged(base_model, vace_model, weight_dtype, force_offload),)
            return (_load_native(vace_model, weight_dtype, force_offload),)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc


# --------------------------------------------------------------------------- #
# GGUF loader
# --------------------------------------------------------------------------- #
def _gguf_fp16_bytes(reader) -> int:
    """RAM the fp16 state dict of a GGUF takes (every tensor dequantized)."""
    total = 0
    for t in reader.tensors:
        n = 1
        for d in t.shape:
            n *= int(d)
        total += n * 2
    return total


class WanGGUFModelLoader:
    """Load a GGUF-quantized Wan model → native MODEL.

    Reads the GGUF with the ``gguf`` library, dequantizes tensors to fp16 (RAM = the fp16 size, checked before
    loading; ComfyUI-GGUF keeps weights quantized), and
    builds a native model via ``comfy.sd.load_diffusion_model_state_dict``. If
    the ``gguf`` package's dequantizer is unavailable for a given quant type, a
    clear error is raised (install/route through ComfyUI-GGUF for K-quants).

    Credits: GGUF approach adapted from Kijai's gguf path (after city96's GGUF
    nodes), Apache-2.0.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_name": _model_field("unet_gguf", "diffusion_models"),
            },
            "optional": {"force_offload": ("BOOLEAN", {"default": True,
                                                     "tooltip": "Empty VRAM cache after loading the dequantized GGUF model."})},
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Dequantized fp16 Wan diffusion model (native ComfyUI MODEL), ready to connect to samplers or model-patching nodes.",)
    FUNCTION = "load"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Load a GGUF-quantized Wan model as a native ComfyUI MODEL. The weights are dequantized to fp16, "
                   "so it needs the fp16 size in RAM (checked first); ComfyUI-GGUF keeps them quantized.")

    def load(self, gguf_name, force_offload=True):
        try:
            import comfy.sd
            import gguf as _gguf
            import numpy as np

            path = _resolve_path(gguf_name)
            reader = _gguf.GGUFReader(path)
            # A22 L9.123 N12: every tensor becomes fp16 in RAM here (a Q4 14B file of ~8 GB is ~28 GB). Refuse
            # up front when that does not fit, instead of swapping the machine or getting the process killed.
            need = _gguf_fp16_bytes(reader)
            try:
                import psutil
                avail = int(psutil.virtual_memory().available)
            except Exception:  # noqa: BLE001 - no reading: let the load try
                avail = None
            if avail is not None and need > avail * 0.9:
                raise RuntimeError(
                    f"WNE GGUF loader: this model needs about {need / 1e9:.1f} GB of RAM once dequantized to fp16, "
                    f"and {avail / 1e9:.1f} GB is free. This loader does not keep the weights quantized: use "
                    "ComfyUI-GGUF's 'Unet Loader (GGUF)' for low-RAM loading, or free memory.")
            sd = {}
            for tensor in reader.tensors:
                name = str(tensor.name)
                qtype = tensor.tensor_type
                if qtype in (_gguf.GGMLQuantizationType.F32, _gguf.GGMLQuantizationType.F16):
                    arr = np.array(tensor.data)
                else:
                    try:
                        arr = _gguf.quants.dequantize(np.array(tensor.data), qtype)
                    except Exception as exc:  # noqa: BLE001
                        raise RuntimeError(
                            f"ModuleNotFoundError: GGUF quant {qtype} not dequantizable by the "
                            f"installed gguf lib — install/route through ComfyUI-GGUF. ({exc})")
                t = torch.from_numpy(arr.astype(np.float16, copy=False))
                sd[name] = t.reshape(tuple(reversed(tensor.shape)))
            with torch.inference_mode():
                model = comfy.sd.load_diffusion_model_state_dict(sd)
            if model is None:
                raise RuntimeError("RuntimeError: could not detect a diffusion model in the GGUF.")
            if force_offload:
                _clean_vram()
            log.info("[WanNodeExperiments] loaded GGUF Wan model '%s' (%d tensors)", gguf_name, len(sd))
            return (model,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc


NODE_CLASS_MAPPINGS = {
    "WNE_WanModelLoader": WanModelLoader,
    "WNE_WanMoEExpertLoader": WanMoEExpertLoader,
    "WNE_WanVACELoader": WanVACELoader,
    "WNE_WanGGUFModelLoader": WanGGUFModelLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WNE_WanModelLoader": "Wan Model Loader · T2V/I2V (WNE)",
    "WNE_WanMoEExpertLoader": "Wan MoE Expert Loader · high/low (WNE)",
    "WNE_WanVACELoader": "Wan VACE Loader (WNE)",
    "WNE_WanGGUFModelLoader": "Wan GGUF Model Loader (WNE)",
}
