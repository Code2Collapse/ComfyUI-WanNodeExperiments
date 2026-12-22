"""
vae_nodes.py — decode-side colour / detail / temporal nodes.

Nodes: B1 RefDecoderVAEDecode, B2 WanLockedDecode, B3 WaveletColorLock,
       D1 TemporalCausalVAEDecode, D2 YUVColorLockDecode, D3 Latent3DAntiAlias.

Credits: Wan VAE tiling + context-window decode patterns studied from **Kijai**
(ComfyUI-WanVideoWrapper) and **wuwukaka** (ComfyUI-WanAnimatePlus). No code is
imported from them.

Algorithm sources:
  * WF-VAE wavelet continuity — Li et al. 2411.17459.
  * RefDecoder reference attention — Fan et al. 2605.15196.
"""

from __future__ import annotations

import torch

from .compat import log, humanise
from .color_utils import color_match, rgb_to_ycbcr, ycbcr_to_rgb, wavelet_lock
from .freq_utils import laplacian_highfreq_3d, edge_aware_blur_3d

CAT_VAE = "WanNodeExperiments/VAE"


# --------------------------------------------------------------------------- #
# Shared decode helper
# --------------------------------------------------------------------------- #
def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    try:
        import comfy.model_management as _c2c_mm
    except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
        return
    _c2c_mm.throw_exception_if_processing_interrupted()


def _tensor_fp(t) -> str:
    """IS_CHANGED part for a tensor input. Core passes LINKED inputs as None (constants only, execution.py
    get_input_data(..., None)) and its own cache key already covers them; a tensor passed directly is hashed.
    A22 L9.123 N13: dereferencing None raised, the value became NaN, and these VAE nodes never cached."""
    if t is None or not hasattr(t, "detach"):
        return "link"
    import hashlib
    return hashlib.md5(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _latent_units(vae, tile_px, overlap_px):
    """Pixel tile / overlap (what the widgets say) -> latent cells (what vae.decode_tiled takes), the conversion
    core's VAE Decode (Tiled) does with vae.spacial_compression_decode(). A22 L9.123 N10: pixels were passed straight
    through, so a 512 px tile became 512 latent cells (4096 px) and nothing was tiled."""
    try:
        comp = int(vae.spacial_compression_decode())
    except Exception:  # noqa: BLE001 - older VAE objects: Wan 2.1 is 8x
        comp = 8
    comp = max(1, comp)
    return max(1, int(tile_px) // comp), max(0, int(overlap_px) // comp)


def _vae_decode(vae, samples, tile_size=0, overlap=64):
    """Decode a latent to IMAGE [N,H,W,3], with a tiled fallback on failure. tile_size / overlap are pixels."""
    if tile_size and tile_size > 0 and hasattr(vae, "decode_tiled"):
        try:
            t_lat, o_lat = _latent_units(vae, tile_size, overlap)
            return vae.decode_tiled(samples, tile_x=t_lat, tile_y=t_lat, overlap=o_lat)
        except Exception as exc:  # noqa: BLE001
            log.warning("[WanNodeExperiments] decode_tiled failed (%s); plain decode", exc)
    try:
        return vae.decode(samples)
    except Exception as exc:  # noqa: BLE001
        if hasattr(vae, "decode_tiled"):
            log.warning("[WanNodeExperiments] decode OOM/err (%s); falling back to tiled", exc)
            t_lat, o_lat = _latent_units(vae, 256, overlap)
            return vae.decode_tiled(samples, tile_x=t_lat, tile_y=t_lat, overlap=o_lat)
        raise


def _as_nhwc(img):
    """Ensure decoded output is [N,H,W,3]."""
    if img.dim() == 4 and img.shape[-1] in (1, 3, 4):
        return img
    if img.dim() == 3:
        return img.unsqueeze(0)
    if img.dim() == 5:
        # A video VAE decodes to [B,T,H,W,C]; IMAGE is frames-as-batch, as core VAEDecode reshapes it.
        return img.reshape(-1, *img.shape[-3:])
    return img


# A causal video VAE keeps 1 + k*f frames (f = its temporal factor, 4 for Wan) and drops the rest without a
# message (core comfy/ldm/wan/vae.py: "t = 1 + ((t - 1) // 4) * 4"). Measured on Wan 2.1: 10, 11 and 12 frames
# in -> 9 out (docs/research/precision_loss.md M4). WNE_WanVAEEncode can pad instead; the latent then carries
# c2c_source_frames so WNE_WanVAEDecodeTiled and CNP C2CVAEQualityDecode trim back to the source length.
FRAME_MODES = ("as core", "pad to 4n+1")       # short: a long combo value clips the "frames" label
SOURCE_FRAMES_KEY = "c2c_source_frames"


def _temporal_factor(vae):
    try:
        f = vae.temporal_compression_decode()
    except Exception:  # noqa: BLE001 - image VAEs have no temporal factor
        return None
    return f if isinstance(f, int) and f > 1 else None


def _fit_frames(pixels, vae, mode):
    """Return (pixels, source_frames or None) for the encoder's 1 + k*f frame rule."""
    n = int(pixels.shape[0])
    f = _temporal_factor(vae)
    if f is None or n < 1:
        return pixels, None
    keep = 1 + ((n - 1) // f) * f
    if keep == n:
        return pixels, None
    if str(mode).startswith("pad"):
        target = keep + f
        pad = pixels[-1:].expand(target - n, *pixels.shape[1:])
        log.info("[WanNodeExperiments] %d frames padded to %d (last frame repeated); decode trims back to %d",
                 n, target, n)
        return torch.cat([pixels, pad], dim=0), n
    log.warning("[WanNodeExperiments] this VAE keeps 1+%dk frames: the encoder will drop the last %d of %d frames. "
                "Set frames to 'pad to 4n+1' on WNE_WanVAEEncode to keep them.", f, n - keep, n)
    return pixels, None


def _trim_to_source(img, samples):
    """Cut padded frames back off when the latent says how long the source was (single-clip latents only)."""
    src = samples.get(SOURCE_FRAMES_KEY) if isinstance(samples, dict) else None
    s = samples.get("samples") if isinstance(samples, dict) else None
    if isinstance(src, int) and src > 0 and s is not None and s.shape[0] == 1 and img.shape[0] > src:
        return img[:src]
    return img


_LOCK_MASK_TIP = ("Optional: where the colour lock applies. White = fully locked to the reference, black = left as "
                  "generated (free to relight), grey = partial. Invert a subject mask to keep the plate locked and let "
                  "the replaced subject change colour. Resized to the frame; one mask frame is used for every frame. "
                  "Not connected = whole frame locked (same output as before).")


def _lock_weight(mask, like):
    """MASK [B,H,W] / [H,W] -> lock weight [N,H,W,1] matching ``like`` [N,H,W,C] (resized, clamped 0..1).
    One mask frame is broadcast; a shorter mask repeats its last frame, a longer one is cut to N frames."""
    import torch.nn.functional as F
    m = mask
    if m.dim() == 2:
        m = m.unsqueeze(0)
    elif m.dim() == 4:                                  # [B,H,W,1] or [B,1,H,W]
        m = m[..., 0] if m.shape[-1] == 1 else m[:, 0]
    m = m.to(device=like.device, dtype=torch.float32)
    n, h, w = int(like.shape[0]), int(like.shape[1]), int(like.shape[2])
    if tuple(m.shape[-2:]) != (h, w):
        m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    if m.shape[0] < n:
        m = torch.cat([m, m[-1:].expand(n - m.shape[0], h, w)], dim=0)
    m = m[:n] if m.shape[0] > 1 else m
    return m.clamp(0.0, 1.0).unsqueeze(-1).to(like.dtype)


def _masked_lock(free, locked, mask):
    """Blend: weight 1 -> ``locked``, weight 0 -> ``free``. ``mask`` None returns ``locked`` untouched."""
    if mask is None:
        return locked
    wgt = _lock_weight(mask, locked)
    return free.to(locked.dtype) + wgt * (locked - free.to(locked.dtype))


# --------------------------------------------------------------------------- #
# B1 — RefDecoder-style reference-conditioned decode
# --------------------------------------------------------------------------- #
class RefDecoderVAEDecode:
    """B1. RefDecoder-style Reference-Conditioned Decode (Fan et al., 2605.15196).

    The paper injects reference-frame tokens at the decoder's up-sampling stages
    via reference attention to recover detail/colour the unconditional decoder
    loses. Without the trained decoder adapter we provide a faithful functional
    fallback: decode normally, then transfer the reference's high-frequency
    detail (3D Laplacian) and colour statistics onto every frame. ``dropout_rate``
    scales down the reference influence (the training-time regularizer).

    No RefDecoder adapter weights are loaded or run: this node is the
    pixel-space fallback only (paper +PSNR numbers do not apply).

    Credits: Wan 2.2 wrapper foundations by Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Video or image latent samples to decode."}),
                "vae": ("VAE", {"tooltip": "Wan VAE model used to decode the latent."}),
                "reference_image": ("IMAGE", {"tooltip": "Reference frame whose color statistics and high-frequency detail are transferred onto decoded frames."}),
                "dropout_rate": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "Reduces reference influence (1 - dropout_rate). Raising weakens reference color and detail transfer; lowering toward 0 applies full transfer."}),
            },
            "optional": {
                "detail_weight": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.01,
                                            "tooltip": "Strength of high-frequency Laplacian detail transferred from the reference image. Raising sharpens transferred detail; 0 disables it."}),
                "color_match_method": (["reinhard", "mkl", "hm-mvgd"], {"default": "reinhard",
                                                                        "tooltip": "Color transfer algorithm used to match decoded frames to the reference image."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Decoded RGB IMAGE frames [N,H,W,3] with reference color statistics and Laplacian high-frequency detail transferred; connect to video save or postprocess nodes.",)
    FUNCTION = "decode"
    CATEGORY = CAT_VAE
    DESCRIPTION = ("Reference-conditioned decode (pixel-space fallback): normal VAE decode, then "
                   "3D-Laplacian detail + colour-statistics transfer from the reference. "
                   "The trained RefDecoder adapter is not used.")

    def decode(self, samples, vae, reference_image, dropout_rate, detail_weight=0.25,
               color_match_method="reinhard"):
        try:
            img = _as_nhwc(_vae_decode(vae, samples["samples"]))
            ref = reference_image
            if ref.dim() == 3:
                ref = ref.unsqueeze(0)
            ref0 = ref[0]
            influence = max(0.0, 1.0 - float(dropout_rate))

            # colour transfer toward reference
            matched = color_match(img, ref0, method=color_match_method)
            img = (1.0 - influence) * img + influence * matched

            # high-frequency detail transfer from reference (resized to frame size)
            import torch.nn.functional as F
            ref_chw = ref0.permute(2, 0, 1).unsqueeze(0)
            ref_rs = F.interpolate(ref_chw, size=img.shape[1:3], mode="bilinear", align_corners=False)
            ref_hf = laplacian_highfreq_3d(ref_rs, spatial_sigma=1.5)  # [1,3,H,W]
            ref_hf = ref_hf[0].permute(1, 2, 0).unsqueeze(0)  # [1,H,W,3]
            img = img + (detail_weight * influence) * ref_hf
            return (img.clamp(0.0, 1.0),)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, samples, vae, reference_image, dropout_rate, **kw):
        h = _tensor_fp(reference_image)
        return f"refdec-{dropout_rate}-{h}"


# --------------------------------------------------------------------------- #
# B2 — Forced non-tiled decode + auto colour-lock
# --------------------------------------------------------------------------- #
class WanLockedDecode:
    """B2. Forced Non-Tiled Decode + Auto Colour-Lock.

    Decodes with the largest tile the user allows (``max_tile_size``; 0 = fully
    non-tiled) and colour-matches each context-window chunk back to a reference
    frame to stop the saturation drift that tiled decode introduces.

    Credits: Wan VAE tiling studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Video latent samples to decode."}),
                "vae": ("VAE", {"tooltip": "Wan VAE model used to decode the latent."}),
                "reference_frame": ("IMAGE", {"tooltip": "Reference frame whose color distribution is locked onto decoded frames."}),
                "max_tile_size": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 64,
                                          "tooltip": "0 = fully non-tiled (largest)."}),
                "color_match_method": (["reinhard", "mkl", "hm-mvgd"], {"default": "reinhard",
                                                                        "tooltip": "Color matching method used to align decoded frames to the reference frame."}),
                "apply_every_window": ("BOOLEAN", {"default": True,
                                                   "tooltip": "Color-match each temporal window separately instead of across the whole clip at once."}),
            },
            "optional": {"window_size": ("INT", {"default": 16, "min": 1, "max": 1024,
                                                 "tooltip": "Number of decoded frames per color-lock window when apply_every_window is enabled. Raising widens each window; lowering matches smaller chunks."})},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Decoded RGB IMAGE frames [N,H,W,3] color-matched per window (or globally) to the reference frame; connect to video save or postprocess nodes.",)
    FUNCTION = "decode"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Largest-tile decode with per-window colour-lock to a reference."

    def decode(self, samples, vae, reference_frame, max_tile_size, color_match_method,
               apply_every_window, window_size=16):
        try:
            img = _as_nhwc(_vae_decode(vae, samples["samples"], tile_size=max_tile_size))
            ref = reference_frame[0] if reference_frame.dim() == 4 else reference_frame
            if not apply_every_window:
                out = color_match(img, ref, method=color_match_method)
                return (out,)
            out = img.clone()
            n = img.shape[0]
            for start in range(0, n, window_size):
                end = min(start + window_size, n)
                out[start:end] = color_match(img[start:end], ref, method=color_match_method)
            return (out,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, samples, vae, reference_frame, max_tile_size, color_match_method,
                   apply_every_window, window_size=16):
        h = _tensor_fp(reference_frame)
        return f"locked-{max_tile_size}-{color_match_method}-{apply_every_window}-{window_size}-{h}"


# --------------------------------------------------------------------------- #
# B3 — WF-VAE wavelet colour-lock
# --------------------------------------------------------------------------- #
class WaveletColorLock:
    """B3. WF-VAE Wavelet Colour-Lock (Li et al., arXiv:2411.17459).

    Keeps low-frequency wavelet subbands continuous with a reference frame to fix
    tiling/chunk colour seams at the mechanism level. Accepts already-decoded
    frames (``images``) or decodes ``samples`` with ``vae``.

    Credits: Wan VAE behaviour studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_frame": ("IMAGE", {"tooltip": "Reference frame whose low-frequency wavelet subbands are matched."}),
                "wavelet_levels": ("INT", {"default": 2, "min": 1, "max": 5,
                                           "tooltip": "Number of Haar wavelet decomposition levels. Raising locks broader color structure; lowering restricts locking to finer bands."}),
                "lock_subbands": (["LLL only", "LLL+LLH", "all-low"], {"default": "LLL only",
                                                                       "tooltip": "Which low-frequency wavelet subbands to match to the reference frame."}),
                "cache_mode": ("BOOLEAN", {"default": False,
                                           "tooltip": "Cache-key flag reserved for wavelet decode state tracking."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Pre-decoded video frames to color-lock directly; if omitted, samples and vae are decoded."}),
                "samples": ("LATENT", {"tooltip": "Latent samples to decode with vae when images is not connected."}),
                "vae": ("VAE", {"tooltip": "Wan VAE used to decode samples when images is not connected."}),
                "mask": ("MASK", {"tooltip": _LOCK_MASK_TIP}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("RGB IMAGE frames [N,H,W,3] with low-frequency Haar wavelet subbands locked to the reference frame; connect to video save or preview nodes.",)
    FUNCTION = "lock"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Lock low-frequency wavelet subbands to a reference (kill tiling seams)."

    def lock(self, reference_frame, wavelet_levels, lock_subbands, cache_mode,
             images=None, samples=None, vae=None, mask=None):
        try:
            if images is None:
                if samples is None or vae is None:
                    raise RuntimeError("Connect either 'images', or both 'samples' and 'vae'.")
                images = _as_nhwc(_vae_decode(vae, samples["samples"]))
            ref = reference_frame[0] if reference_frame.dim() == 4 else reference_frame
            out = wavelet_lock(images, ref, levels=wavelet_levels, lock_mode=lock_subbands)
            if mask is not None:
                out = _masked_lock(images, out, mask).clamp(0.0, 1.0)
            return (out,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, reference_frame, wavelet_levels, lock_subbands, cache_mode, mask=None, **kw):
        h = _tensor_fp(reference_frame)
        if mask is None:
            return f"wavelet-{wavelet_levels}-{lock_subbands}-{cache_mode}-{h}"
        return f"wavelet-{wavelet_levels}-{lock_subbands}-{cache_mode}-{h}-m{_tensor_fp(mask)}"


# --------------------------------------------------------------------------- #
# D1 — Temporal causal VAE decode (overlap + cross-fade)
# --------------------------------------------------------------------------- #
class TemporalCausalVAEDecode:
    """D1. Temporal Causal VAE Tiler.

    Decodes the latent in overlapping temporal windows and cross-fades the
    overlapping pixel frames, eliminating chunk-boundary strobing in long video.
    Spatial tiling (``spatial_tile_size``/``spatial_overlap``) is forwarded to the
    VAE's tiled decode.

    Credits: Wan VAE temporal tiling studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Video latent samples to decode in overlapping temporal chunks."}),
                "vae": ("VAE", {"tooltip": "Wan VAE model used to decode each temporal chunk."}),
                "temporal_overlap": ("INT", {"default": 9, "min": 0, "max": 64,
                                             "tooltip": "Overlapping pixel frames cross-faded between windows."}),
                "spatial_tile_size": ("INT", {"default": 512, "min": 0, "max": 4096, "step": 64,
                                              "tooltip": "Spatial tile size in pixels for tiled VAE decode (0 disables spatial tiling). Raising reduces seam artifacts at higher VRAM cost; lowering saves VRAM."}),
                "spatial_overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 16,
                                            "tooltip": "Spatial overlap in pixels between adjacent tiles. Raising smooths tile seams at extra compute; lowering reduces overlap."}),
            },
            "optional": {
                "latent_window": ("INT", {"default": 16, "min": 2, "max": 256,
                                          "tooltip": "Latent frames decoded per window."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Decoded RGB IMAGE frames [N,H,W,3] stitched across overlapping temporal chunks with linear cross-fading; connect to video save or postprocess nodes.",)
    FUNCTION = "decode"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Temporal-overlap decode with pixel-space cross-fade (no strobing)."

    def decode(self, samples, vae, temporal_overlap, spatial_tile_size, spatial_overlap, latent_window=16):
        try:
            s = samples["samples"]
            # Non-temporal latent → straight (optionally tiled) decode.
            if s.dim() != 5 or s.shape[2] <= latent_window:
                return (_as_nhwc(_vae_decode(vae, s, tile_size=spatial_tile_size, overlap=spatial_overlap)),)

            T = s.shape[2]
            # L9.111: the Wan causal VAE decodes L latents to 1+4(L-1) frames, and a window that starts at
            # latent `start` > 0 decodes to global pixel frames 4*start .. 4*(end-1). Two windows sharing
            # `lat_overlap` latents therefore share 4*lat_overlap-3 pixel frames. Choose the smallest latent
            # overlap (at least 1) whose decoded overlap covers `temporal_overlap`, then place every window at
            # its true pixel offset so the stitched clip has exactly 1+4(T-1) frames.
            lat_overlap = max(1, -(-(int(temporal_overlap) + 3) // 4))
            lat_overlap = min(lat_overlap, latent_window - 1)
            step = max(1, latent_window - lat_overlap)
            pieces = []  # (global pixel offset, frames)
            for start in range(0, T, step):
                _c2c_interrupt_check()  # L9.525 Stop button
                end = min(start + latent_window, T)
                chunk = s[:, :, start:end]
                dec = _as_nhwc(_vae_decode(vae, chunk, tile_size=spatial_tile_size, overlap=spatial_overlap))
                pieces.append((4 * start, dec))
                if end >= T:
                    break

            if len(pieces) == 1:
                return (pieces[0][1],)

            result = pieces[0][1]
            for offset, nxt in pieces[1:]:
                ov = result.shape[0] - offset  # frames both windows decoded
                ov = max(0, min(ov, nxt.shape[0]))
                if ov <= 0:
                    result = torch.cat([result, nxt], dim=0)
                    continue
                # weight 0 on the restart frame of the new window (causal cold start), 1 at the end
                w = torch.linspace(0, 1, ov, device=result.device).view(ov, 1, 1, 1).to(result.dtype)
                blended = (1.0 - w) * result[-ov:] + w * nxt[:ov]
                result = torch.cat([result[:-ov], blended, nxt[ov:]], dim=0)
            return (result.clamp(0.0, 1.0),)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, samples, vae, temporal_overlap, spatial_tile_size, spatial_overlap, latent_window=16):
        return f"tcvae-{temporal_overlap}-{spatial_tile_size}-{spatial_overlap}-{latent_window}"


# --------------------------------------------------------------------------- #
# D2 — YUV colour-lock decode
# --------------------------------------------------------------------------- #
class YUVColorLockDecode:
    """D2. YUV Colour-Lock Decode.

    Converts decoded frames + reference to YCbCr and selectively matches channels:
    ``luma_only`` keeps generated Y and matches chroma to the reference (fixes
    washed-out/neon colour without touching generated lighting), ``chroma_only``
    matches luma, ``both`` matches all. ``chroma_blend`` controls strength.

    Credits: Wan VAE behaviour studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Video or image latent samples to decode."}),
                "vae": ("VAE", {"tooltip": "Wan VAE model used to decode the latent."}),
                "reference_frame": ("IMAGE", {"tooltip": "Reference frame whose luma or chroma statistics are matched in YCbCr space."}),
                "yuv_lock_mode": (["luma_only", "chroma_only", "both"], {"default": "luma_only",
                                                                        "tooltip": "Which channels to color-match: luma_only matches chroma while keeping generated brightness; chroma_only matches luma; both matches all channels."}),
                "chroma_blend": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "Blend strength toward the reference-matched YCbCr channels. Raising matches the reference more strongly; 0 leaves decoded colors unchanged."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": _LOCK_MASK_TIP}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Decoded RGB IMAGE frames [N,H,W,3] with YCbCr luma and/or chroma matched to the reference frame; connect to video save or postprocess nodes.",)
    FUNCTION = "decode"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Lock luma, colour-match chroma (or vice-versa) in YCbCr space."

    def decode(self, samples, vae, reference_frame, yuv_lock_mode, chroma_blend, mask=None):
        try:
            img = _as_nhwc(_vae_decode(vae, samples["samples"]))
            ref = reference_frame[0] if reference_frame.dim() == 4 else reference_frame
            img_ycc = rgb_to_ycbcr(img)
            ref_ycc = rgb_to_ycbcr(ref.unsqueeze(0))

            out = img_ycc.clone()
            blend = float(chroma_blend)
            if yuv_lock_mode in ("chroma_only", "both"):
                # match luma (Y)
                matched_y = color_match(img_ycc[..., 0:1], ref_ycc[..., 0:1], method="reinhard")
                out[..., 0:1] = (1 - blend) * img_ycc[..., 0:1] + blend * matched_y
            if yuv_lock_mode in ("luma_only", "both"):
                # match chroma (Cb, Cr)
                matched_c = color_match(img_ycc[..., 1:3], ref_ycc[..., 1:3], method="reinhard")
                out[..., 1:3] = (1 - blend) * img_ycc[..., 1:3] + blend * matched_c

            if mask is not None:
                out = _masked_lock(img_ycc, out, mask)
            return (ycbcr_to_rgb(out),)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, samples, vae, reference_frame, yuv_lock_mode, chroma_blend, mask=None, **kw):
        h = _tensor_fp(reference_frame)
        if mask is None:
            return f"yuv-{yuv_lock_mode}-{chroma_blend}-{h}"
        return f"yuv-{yuv_lock_mode}-{chroma_blend}-{h}-m{_tensor_fp(mask)}"


# --------------------------------------------------------------------------- #
# D3 — 3D anti-alias latent upscaler
# --------------------------------------------------------------------------- #
class Latent3DAntiAlias:
    """D3. 3D Anti-Alias Latent Upscaler.

    Applies an edge-aware 3D Gaussian filter (spatial + temporal) in latent space
    before decode, removing temporal jitter/shimmer on upscaled edges while
    preserving real edges (``threshold``).

    Credits: Wan latent behaviour studied from Kijai & wuwukaka.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Latent tensor to apply edge-aware 3D anti-aliasing to."}),
                "spatial_sigma": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 5.0, "step": 0.05,
                                            "tooltip": "Spatial Gaussian smoothing sigma in latent space. Raising blurs spatial noise more strongly; 0 disables spatial filtering."}),
                "temporal_sigma": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 5.0, "step": 0.05,
                                             "tooltip": "Temporal Gaussian smoothing sigma across latent frames. Raising reduces temporal shimmer; 0 disables temporal filtering."}),
                "threshold": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "Edge preservation: higher keeps more edges sharp."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Edge-aware 3D smoothed LATENT ready to connect to a VAE decode node.",)
    FUNCTION = "filter"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Edge-aware 3D anti-alias filter in latent space."

    def filter(self, samples, spatial_sigma, temporal_sigma, threshold):
        try:
            s = samples["samples"]
            if spatial_sigma <= 0 and temporal_sigma <= 0:
                return (samples,)
            if s.dim() == 5:
                B, C, T, H, W = s.shape
                x = s.reshape(B, C, T, H, W)
            elif s.dim() == 4:
                x = s  # [B,C,H,W] treated as single frame
            else:
                return (samples,)
            filtered = edge_aware_blur_3d(x, spatial_sigma, temporal_sigma, threshold)
            out = dict(samples)
            out["samples"] = filtered.to(s.dtype)
            return (out,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, samples, spatial_sigma, temporal_sigma, threshold):
        return f"aa3d-{spatial_sigma}-{temporal_sigma}-{threshold}"


# --------------------------------------------------------------------------- #
# Phase 4 — refined tiling/context decode + encode (forked from Kijai's Wan VAE)
# Wan VAE is a causal 3D VAE (8x spatial / 4x temporal, z_dim=16) processed in
# temporal chunks with a feature cache. These nodes drive the native ComfyUI VAE
# with explicit spatial+temporal tiling and graceful fallbacks.
# --------------------------------------------------------------------------- #
def _vae_encode(vae, pixels, tile_size=0, overlap=64):
    """Encode IMAGE [N,H,W,3] -> latent samples, tiled fallback on failure."""
    import torch as _t

    with _t.inference_mode():
        if tile_size and tile_size > 0 and hasattr(vae, "encode_tiled"):
            try:
                return vae.encode_tiled(pixels, tile_x=tile_size, tile_y=tile_size, overlap=overlap)
            except Exception as exc:  # noqa: BLE001
                log.warning("[WanNodeExperiments] encode_tiled failed (%s); plain encode", exc)
        try:
            return vae.encode(pixels)
        except Exception as exc:  # noqa: BLE001
            if hasattr(vae, "encode_tiled"):
                log.warning("[WanNodeExperiments] encode err (%s); tiled fallback", exc)
                return vae.encode_tiled(pixels, tile_x=256, tile_y=256, overlap=overlap)
            raise


def _clean_vram():
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass


class WanVAEDecodeTiled:
    """Refined spatial+temporal tiled VAE decode (native VAE).

    Exposes spatial tile size/overlap and an optional temporal tile (Wan VAE is
    causal-3D); forwards temporal params to the VAE's tiled decode when supported,
    else falls back to spatial tiling, else plain decode. Empties VRAM after.

    Credits: Wan VAE tiling/context studied from Kijai (wan_video_vae.py).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Video or image latent samples to decode."}),
                "vae": ("VAE", {"tooltip": "Wan VAE model used to decode the latent."}),
                "tile_size": ("INT", {"default": 512, "min": 0, "max": 4096, "step": 64,
                                      "tooltip": "0 = no spatial tiling."}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 16,
                                    "tooltip": "Spatial overlap in pixels between adjacent decode tiles. Raising reduces tile seams at extra compute; lowering saves time."}),
            },
            "optional": {
                "temporal_tile": ("INT", {"default": 0, "min": 0, "max": 256,
                                          "tooltip": "Latent frames per temporal tile (0 = off)."}),
                "temporal_overlap": ("INT", {"default": 8, "min": 0, "max": 64,
                                             "tooltip": "Overlapping latent frames between temporal tiles when supported by the VAE. Raising smooths temporal boundaries; lowering reduces overlap."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("Decoded RGB IMAGE frames [N,H,W,3] decoded with spatial/temporal tiling and trimmed to source length if padded; connect to video save or postprocess nodes.",)
    FUNCTION = "decode"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Spatial+temporal tiled Wan VAE decode with graceful fallback."

    def decode(self, samples, vae, tile_size, overlap, temporal_tile=0, temporal_overlap=8):
        try:
            s = samples["samples"]
            if temporal_tile and temporal_tile > 0 and hasattr(vae, "decode_tiled"):
                try:
                    t_lat, o_lat = _latent_units(vae, tile_size or 512, overlap)
                    img = vae.decode_tiled(
                        s, tile_x=t_lat, tile_y=t_lat,
                        overlap=o_lat, tile_t=temporal_tile, overlap_t=temporal_overlap)
                    _clean_vram()
                    return (_trim_to_source(_as_nhwc(img), samples),)
                except TypeError:
                    log.info("[WanNodeExperiments] VAE has no temporal-tile params; spatial only")
                except Exception as exc:  # noqa: BLE001
                    log.warning("[WanNodeExperiments] temporal tiled decode failed (%s)", exc)
            img = _trim_to_source(_as_nhwc(_vae_decode(vae, s, tile_size=tile_size, overlap=overlap)), samples)
            _clean_vram()
            return (img,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, samples, vae, tile_size, overlap, temporal_tile=0, temporal_overlap=8):
        return f"wvaedec-{tile_size}-{overlap}-{temporal_tile}-{temporal_overlap}"


class WanVAEEncode:
    """Tiled Wan VAE encode: IMAGE (video frames) -> LATENT.

    The encode-side counterpart for V2V / I2V pipelines (Wan VAE handles the
    temporal dimension internally). Tiled with graceful fallback; empties VRAM.

    Credits: Wan VAE behaviour studied from Kijai (wan_video_vae.py).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pixels": ("IMAGE", {"tooltip": "Video frames or images to encode into Wan latent space."}),
                "vae": ("VAE", {"tooltip": "Wan VAE model used to encode the pixels."}),
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 64,
                                      "tooltip": "0 = no spatial tiling."}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 16,
                                    "tooltip": "Spatial overlap in pixels between adjacent encode tiles. Raising reduces tile seams; lowering reduces redundant compute."}),
            },
            "optional": {
                "frames": (list(FRAME_MODES), {
                    "default": FRAME_MODES[0],
                    "tooltip": "The Wan VAE keeps 4n+1 frames and silently drops the rest (10, 11 or 12 frames "
                               "in -> 9 out).\nas core: unchanged behaviour, with a warning naming the frames "
                               "dropped.\npad to 4n+1: repeat the last frame up to the next 4n+1; WNE Wan VAE "
                               "Decode (tiled) and C2C VAE Quality Decode trim the result back to the source "
                               "length. Core VAE Decode does not know the padding and keeps the extra frames."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Encoded Wan LATENT dict (preserving c2c_source_frames if padded); connect to samplers or WanVAEDecodeTiled.",)
    FUNCTION = "encode"
    CATEGORY = CAT_VAE
    DESCRIPTION = "Encode video frames to a Wan latent (tiled, V2V/I2V)."

    def encode(self, pixels, vae, tile_size, overlap, frames=FRAME_MODES[0]):
        try:
            pixels, source_frames = _fit_frames(pixels, vae, frames)
            latent = _vae_encode(vae, pixels, tile_size=tile_size, overlap=overlap)
            _clean_vram()
            out = {"samples": latent}
            if source_frames is not None:
                out[SOURCE_FRAMES_KEY] = source_frames
            return (out,)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(humanise(exc)) from exc

    @classmethod
    def IS_CHANGED(cls, pixels, vae, tile_size, overlap, frames=FRAME_MODES[0]):
        h = _tensor_fp(pixels)
        return f"wvaeenc-{tile_size}-{overlap}-{frames}-{h}"


NODE_CLASS_MAPPINGS = {
    "WNE_RefDecoderVAEDecode": RefDecoderVAEDecode,
    "WNE_WanLockedDecode": WanLockedDecode,
    "WNE_WaveletColorLock": WaveletColorLock,
    "WNE_TemporalCausalVAEDecode": TemporalCausalVAEDecode,
    "WNE_YUVColorLockDecode": YUVColorLockDecode,
    "WNE_Latent3DAntiAlias": Latent3DAntiAlias,
    "WNE_WanVAEDecodeTiled": WanVAEDecodeTiled,
    "WNE_WanVAEEncode": WanVAEEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WNE_RefDecoderVAEDecode": "RefDecoder VAE Decode (WNE)",
    "WNE_WanLockedDecode": "Wan Locked Decode + Colour-Lock (WNE)",
    "WNE_WaveletColorLock": "Wavelet Colour-Lock · WF-VAE (WNE)",
    "WNE_TemporalCausalVAEDecode": "Temporal Causal VAE Decode (WNE)",
    "WNE_YUVColorLockDecode": "YUV Colour-Lock Decode (WNE)",
    "WNE_Latent3DAntiAlias": "3D Anti-Alias Latent (WNE)",
    "WNE_WanVAEDecodeTiled": "Wan VAE Decode · tiled (WNE)",
    "WNE_WanVAEEncode": "Wan VAE Encode · tiled (WNE)",
}
