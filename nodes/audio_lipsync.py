"""Audio Separation + InfiniteTalk V2V lip-sync suite (Kijai-compatible).

WNE_AdvancedAudioSeparator — AUDIO → isolated vocals (+instrumental) via a
    native model dropdown. Real backends only, all guarded with actionable
    install hints (no fake DSP):
      * bs_roformer_viperx — python-audio-separator (viperx BS-RoFormer ckpts)
      * flow_bs_roformer   — audio-separator roformer family (flow variant
                             checkpoint if present in its registry)
      * htdemucs_v4        — demucs package (hybrid transformer v4)
      * uvr_mdx_net        — audio-separator MDX-Net
      * msr_hifi_restore   — optional HiFi++ GAN post-stage (guarded; requires
                             a hifi_pp checkpoint — warns + passes through if
                             absent, never silently fakes restoration)

WNE_InfiniteTalkV2V — IMAGE [B,H,W,C] + AUDIO (+optional MASK) → lip-synced
    IMAGE batch, delegating to the vendored Kijai MultiTalk/InfiniteTalk
    pipeline (wanwrapper/multitalk). Auto face mask via the in-repo
    fantasyportrait ONNX face detector when MASK is absent. Generation needs
    the Wan model stack wired (WANVIDEOMODEL/WANVAE/WAV2VECMODEL from the
    vendored loaders) — missing pieces raise precise guidance instead of
    producing fake output. Progress is reported natively (comfy ProgressBar)
    plus a `wne.lipsync.progress` websocket message for the JS step bar.

All tensors follow ComfyUI standards: IMAGE [B,H,W,C] float 0-1,
MASK [B,H,W], AUDIO {"waveform": [B,C,S], "sample_rate": int}.
"""

import contextlib
import os
import shutil
import sys
import logging
import tempfile

import numpy as np
import torch

logger = logging.getLogger(__name__)

_SEP_MODELS = ["bs_roformer_viperx", "flow_bs_roformer", "htdemucs_v4", "uvr_mdx_net"]

# audio-separator model filenames (its registry downloads on demand).
_SEP_FILES = {
    "bs_roformer_viperx": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "flow_bs_roformer": "model_bs_roformer_ep_937_sdr_10.5309.ckpt",
    "uvr_mdx_net": "UVR-MDX-NET-Inst_HQ_3.onnx",
}


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    try:
        import comfy.model_management as _c2c_mm
    except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
        return
    _c2c_mm.throw_exception_if_processing_interrupted()


def _progress(node_id, step, pct, label):
    """Native-style progress: websocket message the JS bar listens to."""
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(
            "wne.lipsync.progress",
            {"node": str(node_id) if node_id is not None else "",
             "step": step, "pct": float(pct), "label": label},
        )
    except Exception:  # noqa: BLE001 — progress must never break inference
        pass


@contextlib.contextmanager
def _ffmpeg_on_path(work_dir, node_label):
    """L9.485: audio-separator and demucs start a program called exactly "ffmpeg". When it is not on PATH, the copy that
    ships with the imageio-ffmpeg package (its file name carries a version) is made visible under that name in
    ``work_dir`` for this call only; PATH is put back afterwards. Nothing is installed or downloaded."""
    if shutil.which("ffmpeg"):
        yield
        return
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001 - package absent, or it found no binary
        raise RuntimeError(
            f"{node_label} needs ffmpeg and none was found. Install ffmpeg and add it to PATH, or run: "
            f"\"{sys.executable}\" -m pip install imageio-ffmpeg   then restart ComfyUI."
        ) from exc
    link_dir = os.path.join(work_dir, "ffmpeg_bin")
    os.makedirs(link_dir, exist_ok=True)
    target = os.path.join(link_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    for place in (os.symlink, os.link, shutil.copy2):  # Windows often allows only the copy
        try:
            place(exe, target)
            break
        except OSError:
            if place is shutil.copy2:
                raise
    old = os.environ.get("PATH")
    os.environ["PATH"] = link_dir + (os.pathsep + old if old else "")
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = old


def _audio_to_wav(audio, path):
    """Write a ComfyUI AUDIO dict to a wav file.

    soundfile first: torchaudio >= 2.9 delegates save/load to torchcodec,
    which is NOT installed in the portable env (torchaudio.save raises
    ModuleNotFoundError there). soundfile ships with audio-separator.
    """
    w = audio["waveform"]
    if w.ndim == 3:
        w = w[0]
    w = w.detach().cpu().float()
    try:
        import soundfile as sf
        sf.write(path, w.numpy().T, int(audio["sample_rate"]))  # [S, C]
    except Exception:  # noqa: BLE001 — fall back to torchaudio if it can
        import torchaudio
        torchaudio.save(path, w, int(audio["sample_rate"]))


def _wav_to_audio(path, fallback_sr):
    try:
        import soundfile as sf
        import torch
        data, sr = sf.read(path, dtype="float32", always_2d=True)  # [S, C]
        w = torch.from_numpy(data.T).contiguous()                  # [C, S]
    except Exception:  # noqa: BLE001
        import torchaudio
        w, sr = torchaudio.load(path)
    return {"waveform": w.unsqueeze(0), "sample_rate": int(sr or fallback_sr)}


def _stack_padded(waves):
    """Concatenate [1, C, S] waveforms along the batch axis, zero-padding channels/samples to the largest."""
    c = max(w.shape[1] for w in waves)
    n = max(w.shape[2] for w in waves)
    out = []
    for w in waves:
        if w.shape[1] != c or w.shape[2] != n:
            w = torch.nn.functional.pad(w, (0, n - w.shape[2], 0, c - w.shape[1]))
        out.append(w)
    return torch.cat(out, dim=0)


class WNE_AdvancedAudioSeparator:
    """Isolate vocals with selectable state-of-the-art separation backends."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Mixed audio ({'waveform':[B,C,S],'sample_rate'})."}),
                "model": (_SEP_MODELS, {
                    "default": "bs_roformer_viperx",
                    "tooltip": "bs_roformer_viperx = Band-Split RoFormer (viperx ckpt, clean "
                               "vocal isolation + mid-range retention). flow_bs_roformer = "
                               "roformer variant tuned for compressed inputs. htdemucs_v4 = "
                               "hybrid transformer (heavy acoustic/synth bleed). uvr_mdx_net = "
                               "classic MDX-Net frequency filtering. Backends: pip install "
                               "audio-separator (roformer/mdx) / demucs (htdemucs)."}),
                "msr_hifi_restore": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Multi-Stage Restoration: pipe the separated vocals through a "
                               "HiFi++ GAN artifact restorer (ComfyUI/models/audio_restore/hifi_pp.ckpt). "
                               "NOT AVAILABLE YET: the HiFi++ network is not included in this pack, so "
                               "the stage passes the vocals through unchanged and the info output says "
                               "why (it never fakes a restore)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "STRING")
    RETURN_NAMES = ("vocals", "instrumental", "info")
    OUTPUT_TOOLTIPS = (
        "Isolated vocals AUDIO dict (waveform and sample_rate); connect to InfiniteTalk V2V Lip-Sync or audio nodes.",
        "Isolated instrumental AUDIO dict (or silence if no instrumental stem was produced); connect to audio mixing or save nodes.",
        "Status summary string naming the separation backend and whether HiFi++ restoration ran or was skipped; connect to a text display node.",
    )
    FUNCTION = "separate"
    CATEGORY = "WanNodeExperiments/Audio"
    DESCRIPTION = "Isolate clean vocals (BS-RoFormer/Demucs/MDX) for lip-sync driving."

    def separate(self, audio, model, msr_hifi_restore, unique_id=None):
        sr = int(audio.get("sample_rate", 44100))
        _progress(unique_id, "separate", 0.02, f"loading {model}")
        wave = audio["waveform"]
        # L7.136 (7): every batch item is separated (the wav round trip only holds one clip, so the old
        # path silently returned item 0 alone). Batch size 1 takes exactly the old single-clip path.
        if wave.ndim == 3 and wave.shape[0] > 1:
            vs, ins = [], []
            for b in range(wave.shape[0]):
                _c2c_interrupt_check()  # L9.525 Stop button
                vb, ib = self._separate_one({"waveform": wave[b:b + 1], "sample_rate": sr},
                                            model, sr, unique_id)
                vs.append(vb)
                ins.append(ib)
            v = {"waveform": _stack_padded([x["waveform"] for x in vs]), "sample_rate": vs[0]["sample_rate"]}
            i = {"waveform": _stack_padded([x["waveform"] for x in ins]), "sample_rate": ins[0]["sample_rate"]}
        else:
            v, i = self._separate_one(audio, model, sr, unique_id)

        note = f"model={model}"
        if wave.ndim == 3 and wave.shape[0] > 1:
            note += f" · batch={wave.shape[0]}"
        if msr_hifi_restore:
            v, restored, why = self._hifi_restore(v)
            note += " · hifi++ restored" if restored else f" · hifi++ SKIPPED ({why})"
        _progress(unique_id, "done", 1.0, "separation complete")
        return (v, i, note)

    def _separate_one(self, audio, model, sr, unique_id):
        with tempfile.TemporaryDirectory(prefix="wne_sep_") as td:
            mix = os.path.join(td, "mix.wav")
            _audio_to_wav(audio, mix)

            with _ffmpeg_on_path(td, "Advanced Audio Separator"):
                if model == "htdemucs_v4":
                    vocals, inst = self._run_demucs(mix, td, unique_id)
                else:
                    vocals, inst = self._run_audio_separator(model, mix, td, unique_id)

            v = _wav_to_audio(vocals, sr)
            i = _wav_to_audio(inst, sr) if inst else {"waveform": torch.zeros_like(v["waveform"]),
                                                      "sample_rate": v["sample_rate"]}
        return v, i

    # ── backends (all real, all guarded) ──────────────────────────────
    def _run_audio_separator(self, model, mix_path, out_dir, node_id):
        try:
            from audio_separator.separator import Separator
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "audio-separator is not installed — run: "
                f"\"{sys.executable}\" -m pip install audio-separator  "
                f"(backend for {model}; original error: {exc})"
            ) from exc
        _progress(node_id, "separate", 0.15, f"{model}: loading checkpoint (downloads on first use)")
        sep = Separator(output_dir=out_dir, output_format="wav")
        sep.load_model(model_filename=_SEP_FILES[model])
        _progress(node_id, "separate", 0.35, f"{model}: separating")
        outs = sep.separate(mix_path)
        outs = [o if os.path.isabs(o) else os.path.join(out_dir, o) for o in outs]
        voc = next((o for o in outs if "vocal" in os.path.basename(o).lower()), None)
        ins = next((o for o in outs if o != voc), None)
        if not voc:
            raise RuntimeError(f"{model}: no vocals stem produced (outputs: {outs})")
        return voc, ins

    def _run_demucs(self, mix_path, out_dir, node_id):
        try:
            import demucs.separate  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"demucs is not installed — run: \"{sys.executable}\" -m pip install demucs "
                f"(backend for htdemucs_v4; original error: {exc})"
            ) from exc
        _progress(node_id, "separate", 0.15, "htdemucs_v4: separating (model downloads on first use)")
        import demucs.separate as ds
        ds.main(["--two-stems", "vocals", "-n", "htdemucs", "-o", out_dir, mix_path])
        base = os.path.join(out_dir, "htdemucs", os.path.splitext(os.path.basename(mix_path))[0])
        voc = os.path.join(base, "vocals.wav")
        ins = os.path.join(base, "no_vocals.wav")
        if not os.path.exists(voc):
            raise RuntimeError(f"htdemucs_v4 produced no vocals at {voc}")
        return voc, (ins if os.path.exists(ins) else None)

    def _hifi_restore(self, vocals):
        """HiFi++ GAN post-stage: (vocals, restored, reason). A real checkpoint + network, or an explicit
        pass-through with the reason. A22 L9.143: nodes/hifi_pp_arch.py is not part of the pack, so with a checkpoint
        installed the stage always failed and the info said "no checkpoint"; the network is now checked first, and a
        checkpoint is only read with weights_only=True (no pickled code)."""
        try:
            import folder_paths
            ckpt = os.path.join(folder_paths.models_dir, "audio_restore", "hifi_pp.ckpt")
        except Exception:  # noqa: BLE001
            ckpt = ""
        if not (ckpt and os.path.exists(ckpt)):
            why = "checkpoint not found: models/audio_restore/hifi_pp.ckpt"
            logger.warning("WNE_AdvancedAudioSeparator: HiFi++ %s - passing vocals through.", why)
            return vocals, False, why
        try:
            from .hifi_pp_arch import HiFiPlusPlus  # optional in-repo arch (not shipped yet)
        except ImportError:
            why = "the HiFi++ network is not included in this pack yet, so the checkpoint cannot be used"
            logger.warning("WNE_AdvancedAudioSeparator: %s - passing vocals through.", why)
            return vocals, False, why
        try:
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            net = HiFiPlusPlus(); net.load_state_dict(state, strict=False); net.eval()
            with torch.inference_mode():
                w = net(vocals["waveform"])
            return ({"waveform": w, "sample_rate": vocals["sample_rate"]}, True, "")
        except Exception as exc:  # noqa: BLE001
            why = f"restore failed: {exc}"
            logger.warning("HiFi++ %s - passing vocals through.", why)
            return vocals, False, why


class WNE_InfiniteTalkV2V:
    """Video-to-video lip-sync via the vendored Kijai MultiTalk/InfiniteTalk stack."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Source video frames [B,H,W,C] 0-1."}),
                "audio": ("AUDIO", {"tooltip": "Driving vocals (from Advanced Audio Separator)."}),
                "fps": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 120.0, "step": 0.5,
                                  "tooltip": "Video fps — aligns audio embeds to frames."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Face region [B,H,W]. Omit = automatic ONNX "
                                             "face-detection bounding-box mask (in-repo)."}),
                "wav2vec_model": ("WAV2VECMODEL", {"tooltip": "From the vendored 'Wav2Vec Model Loader' "
                                                              "node (wanwrapper/multitalk)."}),
                "wan_model": ("WANVIDEOMODEL", {"tooltip": "Wan video model with the InfiniteTalk/"
                                                            "MultiTalk weights loaded (vendored loader)."}),
                "vae": ("WANVAE", {"tooltip": "Wan VAE (vendored loader)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "face_mask")
    OUTPUT_TOOLTIPS = (
        "Lip-synced video frames as RGB IMAGE [B,H,W,3] decoded from the delegated MultiTalk pipeline; connect to video save or postprocess nodes.",
        "Face region MASK [B,H,W] (input mask or auto-detected soft Gaussian bbox mask); connect to compositing or preview nodes.",
    )
    FUNCTION = "process"
    CATEGORY = "WanNodeExperiments/LipSync"
    DESCRIPTION = ("InfiniteTalk V2V lip-sync. Auto face mask when none provided; audio embeds + "
                   "generation delegate to the vendored MultiTalk pipeline (wire the Wan model stack).")

    def process(self, images, audio, fps, mask=None, wav2vec_model=None,
                wan_model=None, vae=None, unique_id=None):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        B, H, W, C = images.shape

        # Fail FAST on missing models — before any face detection or embeds,
        # so a mis-wired graph errors in <1s with the fix spelled out.
        if wav2vec_model is None:
            raise RuntimeError(
                "WNE_InfiniteTalkV2V: wire `wav2vec_model` from the vendored "
                "'Wav2Vec Model Loader' (WanNodeExperiments → MultiTalk). The audio "
                "embeddings are computed by the real wav2vec2 model — no fake path."
            )
        if wan_model is None or vae is None:
            raise RuntimeError(
                "WNE_InfiniteTalkV2V: generation needs the Wan model stack — wire "
                "`wan_model` (WanVideo Model Loader with InfiniteTalk/MultiTalk weights, "
                "e.g. Wan2_1-InfiniteTalk fp8) and `vae` (WanVideo VAE Loader)."
            )

        _progress(unique_id, "mask", 0.05, "face mask")
        if mask is None:
            mask = self._auto_face_mask(images, unique_id)

        # Audio embeds — delegate to the REAL vendored MultiTalkWav2VecEmbeds.
        _progress(unique_id, "embeds", 0.25, "wav2vec audio embeds")
        from ..wanwrapper.multitalk.nodes import MultiTalkWav2VecEmbeds
        emb_node = MultiTalkWav2VecEmbeds()
        # By name, against the vendored signature (wav2vec_model, normalize_loudness, fps, num_frames, audio_1, ...):
        # the old positional `[audio]` landed in normalize_loudness and audio_1 was missing - TypeError on every run.
        emb = emb_node.process(wav2vec_model=wav2vec_model, normalize_loudness=True, fps=float(fps),
                               num_frames=int(B), audio_1=audio, audio_scale=1.0, audio_cfg_scale=1.0,
                               multi_audio_type="para")
        multitalk_embeds = emb[0]

        _progress(unique_id, "generate", 0.35, "InfiniteTalk sampling (delegated)")
        frames = self._delegate_generation(images, mask, multitalk_embeds,
                                           wan_model, vae, fps, unique_id)
        # L7.16: the vendored loop's length follows the audio (and pads its last window), its size the /16 resize -
        # keep the face mask frame-for-frame and pixel-for-pixel with the returned frames.
        mask = mask[: frames.shape[0]]
        if tuple(mask.shape[-2:]) != tuple(frames.shape[1:3]):
            mask = torch.nn.functional.interpolate(mask.unsqueeze(1).float(), size=tuple(frames.shape[1:3]),
                                                   mode="bilinear", align_corners=False).squeeze(1)
        _progress(unique_id, "done", 1.0, "lip-sync complete")
        return (frames, mask)

    # ── real in-repo ONNX face detection → soft bbox mask ─────────────
    def _auto_face_mask(self, images, node_id):
        import cv2
        from ..fantasyportrait.pd_fgc.face_align import FaceAlignment
        from ..fantasyportrait.pd_fgc.camer import CameraDemo
        from ..fantasyportrait.pd_fgc.pdf import det_landmarks
        base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "fantasyportrait", "models")
        aligner = CameraDemo(face_alignment_module=FaceAlignment(
            providers=["CPUExecutionProvider"],
            alignment_model_path=os.path.join(base, "face_landmark.onnx"),
            det_model_path=os.path.join(base, "face_det.onnx")), reset=False)
        B, H, W, _ = images.shape
        step = max(1, B // 8)                      # detect on ≤8 sampled frames
        sample = [(images[i].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                  for i in range(0, B, step)]
        # det_landmarks calls comfy_pbar.update(1) unconditionally — a real
        # ProgressBar is required (None crashes with AttributeError).
        from comfy.utils import ProgressBar
        _, _, rects = det_landmarks(aligner, sample, ProgressBar(1))
        boxes = [r for r in rects if r is not None]
        if not boxes:
            logger.warning("WNE_InfiniteTalkV2V: no face detected — full-frame mask.")
            return torch.ones((B, H, W), dtype=torch.float32)
        arr = np.array(boxes, dtype=np.float32)
        x1, y1 = arr[:, 0].min(), arr[:, 1].min()
        x2, y2 = arr[:, 2].max(), arr[:, 3].max()
        pad_x, pad_y = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        x2, y2 = min(W, int(x2 + pad_x)), min(H, int(y2 + pad_y))
        m = np.zeros((H, W), dtype=np.float32)
        m[y1:y2, x1:x2] = 1.0
        m = cv2.GaussianBlur(m, (31, 31), 8)
        return torch.from_numpy(m).unsqueeze(0).repeat(B, 1, 1)

    def _delegate_generation(self, images, mask, multitalk_embeds, wan_model, vae, fps, node_id):
        """Run the vendored MultiTalk I2V/V2V path programmatically."""
        from ..wanwrapper.multitalk.nodes import WanVideoImageToVideoMultiTalk
        from ..wanwrapper.nodes_sampler import WanVideoSampler
        from ..wanwrapper.nodes import WanVideoDecode, WanVideoEncode
        B, H, W, _ = images.shape
        if B < 5:
            raise RuntimeError(f"WNE_InfiniteTalkV2V: the clip has {B} frames; InfiniteTalk needs at least 5 frames.")
        # the vendored loop adds (window - motion_frame) new frames per window, so motion_frame must stay below the
        # window: 25 for the usual 81-frame window, half the window for short clips (26 frames used to divide by 0)
        window = ((min(81, B) - 1) // 4) * 4 + 1
        motion = min(25, (window - 1) // 2)
        # L7.16: the vendored infinitetalk loop takes reference frame k (of start_image) for window k, and window k
        # starts at source frame k * (window - motion) (its audio index advances by window - motion). Passing every
        # frame made window 2 use source frame 2; pass the frame each window starts on.
        stride = max(1, window - motion)
        try:
            embed_node = WanVideoImageToVideoMultiTalk()
            image_embeds = embed_node.process(
                vae=vae, width=W - W % 16, height=H - H % 16, frame_window_size=min(81, B),
                motion_frame=motion, force_offload=True, colormatch="disabled", start_image=images[::stride],
                tiled_vae=False, mode="infinitetalk")[0]
            # L7.16: V2V = the source video's latents go to the sampler (Kijai's official V2V InfiniteTalk example:
            # WanVideoEncode -> sampler `samples`, start_step 2 of 4, add_noise_to_samples). Without them the
            # source was only used as reference images (per-window I2V, source motion lost).
            _progress(node_id, "generate", 0.40, "encoding source video")
            source = WanVideoEncode().encode(vae=vae, image=images, enable_vae_tiling=False, tile_x=272,
                                             tile_y=272, tile_stride_x=144, tile_stride_y=128)[0]
            _progress(node_id, "generate", 0.45, "sampling")
            sampler = WanVideoSampler()
            # multitalk_embeds belong to the SAMPLER (nodes_sampler.py signature); riflex_freq_index is required.
            # flowmatch_distill is a fixed 4-step schedule: steps=6 raised "This scheduler is only for 4 steps"
            # on every run (L7.16).
            samples = sampler.process(
                model=wan_model, image_embeds=image_embeds, shift=7.0, steps=4, cfg=1.0,
                seed=0, scheduler="flowmatch_distill", riflex_freq_index=0, force_offload=True,
                multitalk_embeds=multitalk_embeds, samples=source, start_step=2,
                add_noise_to_samples=True)[0]
            _progress(node_id, "decode", 0.9, "VAE decode")
            frames = WanVideoDecode().decode(vae=vae, samples=samples, enable_vae_tiling=False,
                                             tile_x=272, tile_y=272, tile_stride_x=144,
                                             tile_stride_y=128)[0]
            return frames[:B]  # the last window is padded past the source length
        except TypeError as exc:
            raise RuntimeError(
                "WNE_InfiniteTalkV2V: the vendored MultiTalk pipeline signature changed "
                f"({exc}). Wire the standard Kijai graph instead: MultiTalk Wav2Vec Embeds → "
                "WanVideo ImageToVideo MultiTalk → WanVideo Sampler → WanVideo Decode — this "
                "node's embeds/mask outputs remain valid inputs for it."
            ) from exc


NODE_CLASS_MAPPINGS = {
    "WNE_AdvancedAudioSeparator": WNE_AdvancedAudioSeparator,
    "WNE_InfiniteTalkV2V": WNE_InfiniteTalkV2V,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WNE_AdvancedAudioSeparator": "Advanced Audio Separator (Vocals)",
    "WNE_InfiniteTalkV2V": "InfiniteTalk V2V Lip-Sync",
}
