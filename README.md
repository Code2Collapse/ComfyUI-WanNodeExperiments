# ComfyUI-WanNodeExperiments (WNE)

- **2026-12-29 ReCamMaster and WanMove inputs (L9.485):** Camera Embed with an image latent, Default Camera with more than 81 frames, and Add WanMove Tracks without tracks now say what to connect or change instead of a Python error; Generate Orbit Camera works with `num_frames` 1. Results for valid inputs are unchanged.
- **2026-12-29 Audio separator without ffmpeg on PATH (L9.485):** Advanced Audio Separator stopped with "cannot find the file" when ffmpeg was not on PATH; it now uses the copy that comes with the `imageio-ffmpeg` package, or says what to install. RAFT optical flow says which file is missing and where to put it when the computer is offline.
- **2026-12-28 Wan Anchor Color-Match at 16 bit (L9.677):** the `histogram` method worked in 8 bit: smooth areas banded, and the brightest pixels of every frame, the anchor frame included, could jump to white. It now works at 16 bit and leaves the anchor frame as it is, so `histogram` results change slightly. It no longer needs OpenCV, and Stop now stops it. The default `mean_std` is unchanged.
- **2026-12-28 Frames without a person, pictures with alpha (L7.28):** UniAnimate DWPose Detector stopped with an error, on its default setting, when the person was missing from any later frame; that frame is now drawn empty. With `repeat` and a reference picture, a repeated pose was fitted to the reference twice; now once. Wan Anchor Color-Match and Draw Gaussian Noise On Image no longer stop on RGBA pictures. Other results are unchanged.
- **2026-12-28 LongCat Avatar Extend Embeds, node reference (L10.13):** `overlap` 0 with a `ref_latent` connected stopped with an error (UnboundLocalError); it now runs. Other overlaps give the same result as before. [NODE_REFERENCE.md](NODE_REFERENCE.md) now covers all 208 nodes instead of 40. The VACE example workflow connects its VACE module to the loader's `extra_model` input again; it used the input's old name.
- **2026-12-22 Stop button (L9.525):** pressing Stop now ends long VAE encode/decode, video import, optical-flow, MotionMax, lip-sync, director and wrapper per-frame/per-chunk loops at the next frame instead of after the whole loop; video readers are released on Stop. Output is unchanged (checked on CPU against the previous version). Not yet checked with a real Stop click in the UI or with real model weights.
- **2026-12-21 MoE Cross-Fade Router (L9.414):** a connected `model_low` expert is now loaded and offloaded by ComfyUI with sampling and its own LoRA/patches apply. Before, it crashed on GPU (CUDA/CPU mismatch) and its LoRA was ignored on CPU. Single-model use is bit-identical. Each expert now uses only its own patches. Real Wan 2.2 high/low image quality not yet verified; MultiGPU not yet supported for `model_low`.
- **2026-12-21 MoE Cross-Fade Router MultiGPU (L9.617):** under core MultiGPU each extra GPU now calls its own copy of the `model_low` expert instead of the main GPU's copy (core already clones and loads `model_low` per device). Single-GPU output is unchanged. Checked on CPU with a simulated second device only; not yet run on real multi-GPU hardware.

> **Recent changes (2026-11-29).** Every node now has input + output tooltips (and a mislabelled audio-loudness tooltip fixed). WanDirector no longer duplicates the global prompt when there are no local prompts. Shared theme module unified with the other packs.

An R&D node pack for **Wan 2.2** (MoE DiT) — model loaders, text encoders, VAE,
samplers, guidance experiments, long-video strategies, optical-flow temporal
consistency, audio/lip-sync, and the **WanDirector** multi-track timeline.

> **Full per-parameter documentation lives in [NODE_REFERENCE.md](NODE_REFERENCE.md)**
> — every node, every input, its type, default, valid range and what it does,
> generated directly from the code so it cannot drift out of date.
> This README is the orientation layer: what the groups are *for* and which
> node to reach for.

**License:** Apache-2.0. Built on work by **Kijai** (ComfyUI-WanVideoWrapper),
**wuwukaka** (ComfyUI-WanAnimatePlus) and **WhatDreamsCost** (LTX Director,
used with permission). See `NOTICE` and `MODIFICATIONS.md`.

---

## Is this the pack you want?

This is the **experimental / research** pack. Nodes here explore techniques
that may change shape between versions.

| If you want… | Use |
|---|---|
| Wan-Animate **preprocessing** (pose, face crops, gaze, landmarks) | `ComfyUI-WanAnimatePreprocessV2` |
| General VFX / compositing / masking utilities | `ComfyUI-CustomNodePacks` |
| Nuke-style compositing operators | `ComfyUI-NukeMaxNodes` |
| Wan 2.2 model loading, sampling, guidance R&D, the Director timeline | **this pack** |

> **Load-order note:** WanDirector exists in both this pack and
> `ComfyUI-CustomNodePacks`. **WNE wins the load order** — if you edit the
> Director and see no change, you edited the CNP copy. Keep both in sync.

---

## Node groups

### `WanNodeExperiments/Loaders`, `/TextEncoders`, `/VAE`
Getting a Wan 2.2 model, its text encoder and VAE into memory. Includes the
**T5Gemma** encoder path (research — T5Gemma does *not* share UMT5's embedding
space, so it is not a drop-in replacement for the stock encoder).
The T5Gemma loader looks for the tokenizer beside the converted encoder, then in the Hugging Face cache; it fetches it from the Hub only with its `allow_download` switch (last input, off by default, 2026-11-07).

### `WanNodeExperiments/Sampling`, `/Guidance`
The sampler and the guidance stack (APG, TCFG, rescaling, attention
interception). Guidance nodes are where most of the R&D churn happens —
read each node's description before wiring it into a production graph.
On ComfyUI 0.39 and later (fixed 2026-11-03), STG, T5 Attention Amplifier, UltraViCo and FreeLOC reach the model's
attention again:
- Core now passes attention inputs in a wrapper that these nodes did not read. STG crashed and the other three
  silently did nothing.
- The fix is tested on CPU with stand-in attention; it has **not yet been run with real Wan weights on a GPU**.
- UltraViCo and FreeLOC (fixed 2026-11-05) no longer build the whole token-by-token bias at once. On large clips
  (more than about 8k tokens) attention runs in row chunks with at most 256 MB of bias each; the result is the
  same. Before, one 81x832x480 clip needed about 4 GB of bias per attention call.
- FreeLOC VRPR (2026-12-14, experimental): the new last input `vrpr_mode = native_rope` re-encodes the temporal
  RoPE positions of distant frames inside core Wan self-attention, following the official FreeLOC code
  (arXiv:2603.25209, Apache-2.0). The default `options_only` keeps the old behaviour exactly. Attention runs in
  blocks and visits only the keys of each frame band, so the extra memory per block is capped (env
  `WNE_VRPR_MAX_BLOCK_ELEMS`, default 2^26 fp32 values). It is still slower than native attention. Presets are in
  latent frames. Tested on CPU with a tiny model only, image quality **not verified**.
- STG's `layer_indices` are transformer **block** numbers. Only the self-attention of those blocks is skipped.
- Chaining (fixed 2026-11-04): two guidance or sampler nodes that wrap the model, or one of them after another
  pack's model wrapper (TeaCache, MagCache ...), now all run. Before, the last one silently replaced the others.
- CFG-Zero* and Tangential-Damping CFG (fixed 2026-11-04) work on the noise / velocity prediction, as core's
  versions and the papers do. Before, they worked on the denoised image. CFG-Zero*'s zero-init now leaves the
  first step's latent as it is; it used to push that step toward an all-zero latent.
- ZeResFDG (fixed 2026-11-04) leaves the prediction alone at cfg 1. At cfg 1 core skips the negative pass, and the
  node re-weighted the whole prediction's frequencies, changing every cfg-1 (distilled / lightx2v) image.
- MoE Cross-Fade Router (fixed 2026-11-04) with `model_low` connected hands over to the low expert after the fade
  window. It kept the high one. A failing low expert now stops the run with the reason; it used to fall back
  silently to single-model smoothing.

- Wan MoE Cache (fixed 2026-11-05) keeps a separate cache for the positive and the negative pass. When ComfyUI
  ran them as two model calls (low memory, or prompts that cannot be batched), the negative pass got the positive
  pass's cached result, so CFG did nothing. Steps are counted by sigma, so the high-to-low reset lands on
  `switch_step`; the same applies to the guidance nodes' step counter (MoE Cross-Fade Router window).

- WNE GGUF loader (2026-11-05): it dequantizes every weight to fp16, so it needs the fp16 size in RAM (a Q4 14B
  file of about 8 GB needs about 28 GB). It now checks that before loading and stops with a message if it does
  not fit. ComfyUI-GGUF's Unet Loader (GGUF) keeps the weights quantized.
- Video Import (2026-11-05) holds about one copy of the clip while it builds the output (it held three to four).
- FantasyPortrait face detection / alignment (2026-11-06) no longer needs the `onnx` package (only onnxruntime).
  Where `onnx` is installed but cannot be imported (a protobuf version mismatch), they failed to load.
- Advanced Audio Separator: the HiFi++ restore stage (`msr_hifi_restore`) is not available yet - its network is
  not included in this pack. The info output now says so (it said "no checkpoint" even with one installed), and
  the vocals pass through unchanged.

These guidance fixes are tested on CPU with stand-in predictions. They are **not run with real Wan weights on a
GPU**, and no image-quality A/B was made. `model_low` is called without being loaded through ComfyUI's model
management first, which on a GPU may be the failure that used to be hidden (NOT VERIFIED).

The VAE decode nodes (fixed 2026-11-04) tile in pixels, like core's VAE Decode (Tiled). Before, a 512 px tile was
passed to the VAE as 512 latent cells (4096 px), so a large decode was not tiled at all. The VAE nodes' cache
check no longer fails on every run, so an unchanged re-queue can reuse their result (unit tested; not yet run
live with a real Wan VAE).

### `WanNodeExperiments/LongVideo`
Strategies for generating past the model's native window: segment splicing,
context handoff, and the parameters governing how neighbouring segments blend.

### `WanNodeExperiments/Flow`
Optical-flow temporal consistency (RAFT-based warping, forward-backward
occlusion, FlowVid/FRESCO-style deflicker) for editing *existing* video rather
than generating from scratch.

### `WanNodeExperiments/Audio`, `/LipSync`
Audio separation and lip-sync driving (InfiniteTalk-style). The lip-sync progress bar also follows nodes that sit inside subgraphs.
**InfiniteTalk V2V** passes the whole source clip and the driving audio to the bundled MultiTalk pipeline (fixed
2026-11-03; before, every run stopped with a TypeError).

### `WanNodeExperiments/Video`, `/Postprocess`
Video import/export helpers and post passes.

### `WanNodeExperiments/Director` + `C2C/Wan_Director`
**WanDirector** — a multi-track timeline for authoring a shot: a Scene track
(image/text segments), an Audio track, a Control-Video track, and four
automation lanes (LoRA, Camera, Seed, Pose). All seven tracks render as real
DOM elements. `WanDirectorExtraArgs` carries the advanced quality-stack
options as a single connectable bundle so the main node stays readable.

The Director's preview proxies (2026-10-26) now show true colours from RGB sources such as PNG-coded clips:
- Before, ffmpeg converted those with its default BT.601 matrix into an untagged file, and players show that as
  BT.709, so pure green was 40/255 off.
- Now they convert with BT.709 in limited range, and the file is tagged.
- A YUV source keeps its own colour tags, as before.

`vae_fp32_decode` (fixed 2026-11-05) no longer changes the VAE you wired in. The Director encodes its reference
image with the VAE in fp32 and then puts the VAE back as it was. Before, it converted the shared VAE for the whole
session (every other node using it was changed too) and left its input precision at bf16. Tested with a stand-in
VAE; not yet run with a real Wan VAE.

---

## Two things that will save you time

**1. `cfg` does not control face-expression strength at `cfg = 1.0`.**
Kijai's sampler skips the unconditional pass entirely when `cfg == 1.0`
(`if math.isclose(cfg_scale, 1.0): return noise_pred_cond`), which is the
regime any distilled few-step workflow runs in (e.g. a 4-step lightx2v LoRA).
The lever that works in **every** CFG regime is
`WanVideoAnimateEmbeds.face_strength` (and `pose_strength` for pose), because
it multiplies the adapter residual unconditionally.

**2. Wan-Animate's face conditioning is 100% pixel-driven.**
Landmarks are used *only* to place the face-crop rectangle; the pixels inside
are encoded directly by a LIA-style implicit motion encoder. Editing landmark
data alone changes nothing downstream — an expression edit only reaches the
model if it also rewrites the crop's actual pixels.

---

## Regenerating the reference

`NODE_REFERENCE.md` is generated from the live `NODE_CLASS_MAPPINGS`, so it
always matches the installed code. Regenerate it after changing any node's
`INPUT_TYPES` — the parameter tables are the node tooltips themselves, which
means the tooltip you see in ComfyUI and the docs here are the same string.

## Accessibility update (2026-11-18)

The sliders, number boxes, drop-downs, colour pickers and switches in this pack's node panels now carry their row
label, so screen readers announce them by name. Typing 0 into a number box whose range starts below zero keeps 0
(it used to jump to the minimum).

## Model downloads switch (2026-11-18)

This pack now also follows the C2C setting **Settings > C2C > Models & Downloads > Never download models** (from
ComfyUI-CustomNodePacks): when it is on, no node downloads model weights, even with its own Allow Download ticked.
The `C2C_NO_DOWNLOADS` environment variable still works and takes priority.

## Video proxy cache size in Settings (2026-11-18)

The disk space the Video Import preview proxies may use is now a setting: *Settings > C2C > WNE > Video* (default
2048 MB, as before; the oldest proxies are removed first). The `WNE_PROXY_CACHE_MB` environment variable still
overrides it when set. Works without CustomNodePacks installed.

## Kijai WanVideoWrapper compatibility (2026-11-21)

- Guidance nodes (APG, CFG-Zero*, NAG, ...) now recognise a model loaded by a current Kijai WanVideoWrapper (a plain
  ComfyUI model patcher around `WanVideoModel`) and take the path Kijai's sampler actually runs; before, the effect
  was silently skipped.
- **Prompt Relay works on models from a current Kijai loader (2026-11-23).** It drives Kijai's own text-to-video
  and image-to-video cross-attention (`x, context, grid_sizes, clip_embed`), masks only the text attention, and never
  penalises the negative prompt. When no mask applies, the result is identical to Kijai's own output (checked on
  Kijai's real classes). Kijai feature paths Prompt Relay does not cover (NAG, audio, Lynx, FantasyPortrait, EchoShot,
  LongCat, Ovi) run unchanged, and the log says once that relay is off there. Not yet run on GPU with real weights.
- **Prompt Extender / Prompt Extender Select (WNE) keep their seed (2026-11-23).** Saved workflows used to reload
  with the seed replaced by "randomize" (frontend 1.53 dropped a value on every load and Convert to Subgraph). Saves
  made while the bug was live already carry the wrong seed; set it again once.
- Checked against Kijai's WanVideoWrapper v1.4.8 (commit a7439db).

## Drop-downs fit the panel (2026-11-23)

A drop-down in this pack's node panels with a long option (an OCIO view name, a long file name) no longer runs
past the node edge: it shrinks to the panel and ends the text with "...". The full name is still in the list.

## Readable in light and dark themes (2026-11-23)

Node panels from this pack were checked in both renderers, light and dark themes, two display scales and three zoom
levels. Dim text, badges and chips now reach the WCAG contrast of 4.5:1, and the C2C colours apply wherever a panel is
shown. Saved workflows are unchanged.

## WanDirector fixes (2026-12-02)

- Dragging a clip's left edge stops at the first frame of its source (it could expose time before the clip started); SCENE-track videos now respect their source length too.
- The sidebar mute (eye) button is saved with the workflow and is one undo step.
- A thin guide line shows where a dragged or resized clip snapped (hold Shift to drag without snapping).
- Importing many audio files no longer runs out of browser audio contexts.
- Honest descriptions: the token amplifier uses per-key vector norms (no word tagging), RefDecoder VAE Decode is a pixel-space fallback (no trained adapter), and an AnyFlow checkpoint path only activates the NFE schedule. fp8_fast / UniAnimate / Control LoRA errors now say exactly what to change.

## Clearer errors for missing or wrong inputs (2026-12-09)

- WanVideo VAE Loader, WanAnimatePlus VAE Loader, WanVideo Tiny VAE Loader and FlashVSR Decoder Loader run when a prompt leaves out the optional `precision`; they use the same default the widget shows.
- WanVideo LoRA Block Edit works when `layer_filter` is absent.
- WanVideo Latent ReScale accepts 4-D and 5-D Wan latents. A 4-channel SD/SDXL latent (for example from Empty Latent Image) now gets a message naming the Wan latent node to use.
- Pass Images From Samples, VACE Start To End Frame, HuMo Embeds, ATI Tracks (Visualize), UniAnimate DWPose Detector and Lynx InsightFace Crop name the missing input or package and how to fix it, instead of showing a Python error.
- Control / Phantom / ReCamMaster / SVI Pro embeds given an image latent say they need a 5-D video latent.
- Defaults and saved workflows are unchanged.

## Wan Director layout in Nodes 2.0 and loader errors (2026-12-09)

- Wan Director (C2C) in Nodes 2.0: the timeline stays inside its own row. It no longer covers the top 34 px of the live player and no longer runs 39 px below the node. The classic renderer looks the same as before, and saved node sizes are kept.
- WanVideo Tiny VAE Loader and WanVideo FlashVSR Decoder Loader, given the wrong kind of model file, now say which file they expect (a TAEHV/TAEW tiny VAE in `models/vae_approx`, or the FlashVSR TCDecoder in `models/vae`) instead of showing a raw `KeyError` / `state_dict` error.

## Fix 2026-12-10: settings read fresh

- C2C settings: two quick saves of the settings file that carry the same file time are both picked up, instead of the first one sticking.

## Shared editor window and text size (2026-12-11)

- The shared C2C interface files match ComfyUI-CustomNodePacks again: the smallest labels are 11 px instead of 10 px (chart ticks, help badge, chips).
- The shared editor window can now belong to a node: Cancel puts the old values back, Save is one undo step, and a node deleted while the window is open is reported instead of written. No node of this pack uses that yet. Saved workflows are unchanged.

## Shared C2C interface files synced (2026-12-12)

- Nodes 2.0: C2C panels fill their row, a new node keeps the height it is shown with, and the ? help button sits in the node header instead of over the first control (shared files match ComfyUI-CustomNodePacks, L9.516). Saved workflows are unchanged.

## Bug fixes (2026-12-12, L9.517)

- WanVideo samplers: the default RoPE setting (comfy, comfy_chunked) works again on ComfyUI versions without DirectML support (they stopped with an AttributeError).
- Diffusion Forcing sampler: rope_function=default now really selects the original RoPE in every block.
- Animate-Plus sampler: plain text-to-video accepts text embeds from the text embed bridge; a model from the plain WanVideo Model Loader works, or the sampler says which option needs the Animate-Plus loader.
- LongCat Avatar Extend Embeds accepts MultiTalk Silent Embeds.
- MoCha Embeds: a mask video works; its first frame is used (the model takes the mask of the first frame).
- Dual Control Embeds: frame counts other than 4n+1 are trimmed to 4n+1 with a warning instead of a reshape error.
- Example workflows open without missing WanVideo nodes: they now use the WNE_ names this pack registers. A workflow saved with the other naming (Kijai's original names, or WNE_ names on a machine where the upstream pack is installed and this copy is skipped) is opened under the installed names. Saved workflows are unchanged.

## Clear messages for missing inputs (2026-12-12, L9.520)

- WanMove Native, WanVideo Add Bindweave Embeds, WanVideo ATI Comfy and WanVideo Preview Embeds now say which input is missing and how to fix it (for example "connect the output of WanVideo ImageToVideo Encode"). Before, they stopped with a raw KeyError or IndexError.
- The audio separator's install hint names the Python that runs ComfyUI, so it is correct on Linux too.

## Stop button reaches long frame loops (2026-12-14, L9.525)

- The Stop button now ends long per-frame work promptly instead of after the whole batch: latent batch encode, EverAnimate / SCAIL2 frame encode, resize and mask chunks, the Director control-video builder, spatially tiled VAE decode, RAFT flow, anchor colour match, image-sequence import, tiled CLIP encode, DWPose batches and ATI track painting. Each loop asks ComfyUI once per frame; results are unchanged (bit-identical outputs measured before/after). Upstream WanVideoWrapper copy under `wanwrapper/` is untouched.

## Bug fixes: temporal decode and MotionMax (2026-12-14, L9.111)

- **TemporalCausalVAEDecode** now returns the correct number of frames, 1+4(T-1) for T latent frames. Before, it returned too few: 77 instead of 81 with the defaults and 21 latents. The cross-fade also now lines up with the frames both windows really decode. Windows always share at least one latent frame. `temporal_overlap` is rounded up to the next overlap the causal VAE can produce (4n-3 frames), so the default 9 gives exactly 9. This is a bug fix: long clips decode to different (correct) frames than before.
- **MotionMaxNoiseInit** now really uses RAFT. Before, RAFT failed at latent sizes that are not a multiple of 8 and quietly switched to Farneback. Flow is now computed at a multiple of 8 (at least 128 px) and scaled back. The RAFT model is built once and reused, with no new downloads. Default output changes because RAFT flow replaces Farneback (bug fix).
- **motion_extrapolation** now works. The reference covers the first T-N latent frames, and its last motion repeats for the last N. Before, this setting had no effect. With the default of 0, nothing changes.

## VACE merge in the VACE loader (2026-12-14)

- WanVACELoader has a new optional `base_model`. Pick your base Wan model file there and the loader merges the VACE blocks into it, giving one VACE model for native samplers. Both files are held in RAM while loading. Left at `none`, the loader works as before.

## Video Comparer keeps transparency (2026-12-22, L9.404)

- Video Comparer (C2C): a source file with alpha (ProRes 4444, QuickTime Animation, PNG in MOV) now gets a VP9 WebM edit proxy with alpha instead of an opaque MP4, so the comparer shows the checkerboard through transparent areas. The proxy URL ends in `.webm` and carries `alpha=1`; the response also has `has_alpha` and `alpha`. Files without alpha use the same proxy as before. If the alpha encoder is missing, the old MP4 proxy is used and a `warning` says why. Pairs with ComfyUI-CustomNodePacks L9.404.
- Fix: an alpha clip whose opaque MP4 proxy was cached before this update is now rebuilt with transparency on the next request, instead of showing the old opaque proxy until the temp folder is cleared.
