# ComfyUI-WanNodeExperiments (WNE)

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

## Nodes

WanNodeExperiments registers **209 nodes**. Every node's parameters, defaults and tooltips are in [NODE_REFERENCE.md](NODE_REFERENCE.md), generated from the code, so it cannot drift. This list is generated from the same registration (`tools/c2c_readme_nodes.py` in the C2C workspace).

### 🐺 C2C/🌊 Wan Experiments/Audio

| Node | id | What it does |
|---|---|---|
| Advanced Audio Separator (Vocals) | [`WNE_AdvancedAudioSeparator`](NODE_REFERENCE.md#wne_advancedaudioseparator) | Isolate clean vocals (BS-RoFormer/Demucs/MDX) for lip-sync driving. |

### 🐺 C2C/🌊 Wan Experiments/Code2Collapse/Sampling

| Node | id | What it does |
|---|---|---|
| Frequency-Energy CFG (experimental, WNE) | [`WNE_FreqEnergyCFG`](NODE_REFERENCE.md#wne_freqenergycfg) | EXPERIMENTAL. |

### 🐺 C2C/🌊 Wan Experiments/Director

| Node | id | What it does |
|---|---|---|
| Wan Director | [`WanDirectorC2C`](NODE_REFERENCE.md#wandirectorc2c) | Visual timeline director for Wan 2.1 / 2.2 / Fun / Animate. |
| Wan Director — Extra Args | [`WanDirectorExtraArgs`](NODE_REFERENCE.md#wandirectorextraargs) | Advanced quality stack for WanDirector (PAG/NAG/SLG/RIFLEx/FETA/cache/dynamic-CFG/phase-shift/multi-clip/prompt-relay/EverAnimate). |
| Wan Director — Inspector | [`WanDirectorInspector`](NODE_REFERENCE.md#wandirectorinspector) | Reads the Wan Director's JSON status outputs (info / quality_recipe / tracks_program / guide_data) and renders a human-readable plan summary plus typed scalars (segment count, frame rate, prompt-relay flag, active-feature list). |

### 🐺 C2C/🌊 Wan Experiments/Flow

| Node | id | What it does |
|---|---|---|
| Flow Temporal Consistency — FlowVid/FRESCO (WNE) | [`WNE_FlowTemporalConsistency`](NODE_REFERENCE.md#wne_flowtemporalconsistency) | Lock frame-to-frame geometry / kill jitter: blends every frame with the occlusion-masked, flow-aligned PREVIOUS output frame (FlowVid/FRESCO forward-backward-consistency propagation). |
| RAFT Optical Flow (WNE) | [`WNE_RAFTOpticalFlow`](NODE_REFERENCE.md#wne_raftopticalflow) | RAFT optical flow (torchvision, official) for an IMAGE video batch — forward+backward flow and forward-backward-consistency occlusion masks, the shared foundation for the FlowVid/FRESCO/TokenFlow consistency stages. |

### 🐺 C2C/🌊 Wan Experiments/Guidance

| Node | id | What it does |
|---|---|---|
| APG Guidance (WNE) | [`WNE_APGGuidance`](NODE_REFERENCE.md#wne_apgguidance) | Adaptive Projected Guidance: eliminate oversaturation at high CFG. |
| CFG-Zero★ (WNE) | [`WNE_CFGZeroStar`](NODE_REFERENCE.md#wne_cfgzerostar) | CFG-Zero*: optimized uncond scale + early-step zero-init. |
| High-Frequency Latent Injector (WNE) | [`WNE_HighFreqLatentInjector`](NODE_REFERENCE.md#wne_highfreqlatentinjector) | Inject conditional high-frequency texture during final steps. |
| Rescale CFG · anti-burn (WNE) | [`WNE_RescaleCFG`](NODE_REFERENCE.md#wne_rescalecfg) | Rescale CFG to the conditional std (anti-burn). |
| STG Spatiotemporal Skip Guidance (WNE) | [`WNE_STGGuidance`](NODE_REFERENCE.md#wne_stgguidance) | Spatiotemporal Skip Guidance: self-perturbation weak model. |
| T5 Token Attention Amplifier (WNE) | [`WNE_T5AttentionAmplifier`](NODE_REFERENCE.md#wne_t5attentionamplifier) | Amplify salient T5 tokens / damp low-salience ones in cross-attention. |
| Tangential-Damping CFG (WNE) | [`WNE_TangentialDampingCFG`](NODE_REFERENCE.md#wne_tangentialdampingcfg) | Tangential-damping CFG: damp the radial part of the negative branch. |
| ZeResFDG Guidance · CADE 2.5 (WNE) | [`WNE_ZeResFDGuidance`](NODE_REFERENCE.md#wne_zeresfdguidance) | Frequency-decoupled + rescaled + zero-projected guidance (CADE 2.5). |

### 🐺 C2C/🌊 Wan Experiments/Lip Sync

| Node | id | What it does |
|---|---|---|
| InfiniteTalk V2V Lip-Sync | [`WNE_InfiniteTalkV2V`](NODE_REFERENCE.md#wne_infinitetalkv2v) | InfiniteTalk V2V lip-sync. |

### 🐺 C2C/🌊 Wan Experiments/Loaders

| Node | id | What it does |
|---|---|---|
| Wan GGUF Model Loader (WNE) | [`WNE_WanGGUFModelLoader`](NODE_REFERENCE.md#wne_wanggufmodelloader) | Load a GGUF-quantized Wan model as a native ComfyUI MODEL. |
| Wan Model Loader · T2V/I2V (WNE) | [`WNE_WanModelLoader`](NODE_REFERENCE.md#wne_wanmodelloader) | Load a Wan 2.2 T2V/I2V diffusion model as native ComfyUI MODEL. |
| Wan MoE Expert Loader · high/low (WNE) | [`WNE_WanMoEExpertLoader`](NODE_REFERENCE.md#wne_wanmoeexpertloader) | Load Wan 2.2 high-noise + low-noise MoE expert models. |
| Wan VACE Loader (WNE) | [`WNE_WanVACELoader`](NODE_REFERENCE.md#wne_wanvaceloader) | Load a Wan VACE control module as native ComfyUI MODEL. |

### 🐺 C2C/🌊 Wan Experiments/Long Video

| Node | id | What it does |
|---|---|---|
| FreeLOC OOD Correction (WNE) | [`WNE_FreeLOCCorrection`](NODE_REFERENCE.md#wne_freeloccorrection) | FreeLOC VRPR + tiered sparse attention for long video. |
| RIFLEx + UltraViCo Attention Decay (WNE) | [`WNE_UltraViCoAttentionDecay`](NODE_REFERENCE.md#wne_ultravicoattentiondecay) | UltraViCo logit decay + RIFLEx RoPE for long-video extrapolation. |

### 🐺 C2C/🌊 Wan Experiments/Mask

| Node | id | What it does |
|---|---|---|
| Draw Gaussian Noise On Image (WNE) | [`WNE_DrawGaussianNoiseOnImage`](NODE_REFERENCE.md#wne_drawgaussiannoiseonimage) | Fills the background (masked area) with Gaussian noise sampled using the mean and variance of the subject (unmasked) region. |

### 🐺 C2C/🌊 Wan Experiments/Postprocess

| Node | id | What it does |
|---|---|---|
| Face Mask From Pose Keypoints (WNE) | [`WNE_FaceMaskFromPoseKeypoints`](NODE_REFERENCE.md#wne_facemaskfromposekeypoints) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Wan Anchor Color-Match (anti-drift) | [`WanAnchorColorMatchC2C`](NODE_REFERENCE.md#wananchorcolormatchc2c) | Remove Wan colour/contrast DRIFT in long / extended / looped video by matching every frame to a fixed anchor (first frame or a wired reference), not to the previous frame — so bias never accumulates. |

### 🐺 C2C/🌊 Wan Experiments/Sampling

| Node | id | What it does |
|---|---|---|
| AnyFlow Any-Step Loader (WNE) | [`WNE_AnyFlowModelLoader`](NODE_REFERENCE.md#wne_anyflowmodelloader) | AnyFlow flow-map any-step schedule (4→32 NFE, monotonic). |
| FreeInit Noise Reinit (WNE) | [`WNE_FreeInitNoise`](NODE_REFERENCE.md#wne_freeinitnoise) | FreeInit low-frequency noise reinitialization. |
| MoE Cross-Fade Router (WNE) | [`WNE_MoECrossFadeRouter`](NODE_REFERENCE.md#wne_moecrossfaderouter) | Cross-fade across the MoE expert switch to remove boundary pops. |
| MotionMax Flow Noise Init (WNE) | [`WNE_MotionMaxNoiseInit`](NODE_REFERENCE.md#wne_motionmaxnoiseinit) | Flow-guided noise structuring along reference motion (RAFT). |
| Wan Flow Scheduler · sigmas (WNE) | [`WNE_WanFlowScheduler`](NODE_REFERENCE.md#wne_wanflowscheduler) | Wan flow-matching sigma schedule (shift) as native SIGMAS. |
| Wan Model Sampling Shift (WNE) | [`WNE_WanModelSamplingShift`](NODE_REFERENCE.md#wne_wanmodelsamplingshift) | Apply Wan/SD3 flow-matching shift to the model sampling. |
| Wan MoE-Aware Cache (WNE) | [`WNE_WanMoECache`](NODE_REFERENCE.md#wne_wanmoecache) | Per-expert TeaCache/MagCache with high→low boundary reset. |

### 🐺 C2C/🌊 Wan Experiments/Text Encoders

| Node | id | What it does |
|---|---|---|
| T5Gemma Encoder Loader (WNE) | [`WNE_WanT5GemmaLoader`](NODE_REFERENCE.md#wne_want5gemmaloader) | Load a converted T5Gemma encoder (safetensors or GGUF Q8_0) with selectable attention backend. |
| T5Gemma Text Encode (WNE) | [`WNE_WanT5GemmaTextEncode`](NODE_REFERENCE.md#wne_want5gemmatextencode) | T5Gemma text encoding → CONDITIONING (last hidden states + mask + mean-pooled). |

### 🐺 C2C/🌊 Wan Experiments/VAE

| Node | id | What it does |
|---|---|---|
| 3D Anti-Alias Latent (WNE) | [`WNE_Latent3DAntiAlias`](NODE_REFERENCE.md#wne_latent3dantialias) | Edge-aware 3D anti-alias filter in latent space. |
| RefDecoder VAE Decode (WNE) | [`WNE_RefDecoderVAEDecode`](NODE_REFERENCE.md#wne_refdecodervaedecode) | Reference-conditioned decode (pixel-space fallback): normal VAE decode, then 3D-Laplacian detail + colour-statistics transfer from the reference. |
| Temporal Causal VAE Decode (WNE) | [`WNE_TemporalCausalVAEDecode`](NODE_REFERENCE.md#wne_temporalcausalvaedecode) | Temporal-overlap decode with pixel-space cross-fade (no strobing). |
| Wan Locked Decode + Colour-Lock (WNE) | [`WNE_WanLockedDecode`](NODE_REFERENCE.md#wne_wanlockeddecode) | Largest-tile decode with per-window colour-lock to a reference. |
| Wan VAE Decode · tiled (WNE) | [`WNE_WanVAEDecodeTiled`](NODE_REFERENCE.md#wne_wanvaedecodetiled) | Spatial+temporal tiled Wan VAE decode with graceful fallback. |
| Wan VAE Encode · tiled (WNE) | [`WNE_WanVAEEncode`](NODE_REFERENCE.md#wne_wanvaeencode) | Encode video frames to a Wan latent (tiled, V2V/I2V). |
| Wavelet Colour-Lock · WF-VAE (WNE) | [`WNE_WaveletColorLock`](NODE_REFERENCE.md#wne_waveletcolorlock) | Lock low-frequency wavelet subbands to a reference (kill tiling seams). |
| YUV Colour-Lock Decode (WNE) | [`WNE_YUVColorLockDecode`](NODE_REFERENCE.md#wne_yuvcolorlockdecode) | Lock luma, colour-match chroma (or vice-versa) in YCbCr space. |

### 🐺 C2C/🌊 Wan Experiments/Video

| Node | id | What it does |
|---|---|---|
| Video Import — any format + EXR (WNE) | [`WNE_VideoImport`](NODE_REFERENCE.md#wne_videoimport) | Import ANY video (.mp4/.mov/.webm/.mkv/.avi/.gif…) or an OpenEXR file/sequence (linear-HDR, view-transformed to sRGB) or an image-sequence folder, as an IMAGE batch — the source for WanDirector control-video / the flow vid2vid editor. |

### 🐺 C2C/🌊 Wan Experiments/Wan Animate Plus

| Node | id | What it does |
|---|---|---|
| WanAnimatePlus AnimateEmbeds (WNE) | [`WNE_AP_WanAnimatePlus AnimateEmbeds`](NODE_REFERENCE.md#wne_ap_wananimateplus-animateembeds) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus Bernini (WNE) | [`WNE_AP_WanAnimatePlus Bernini`](NODE_REFERENCE.md#wne_ap_wananimateplus-bernini) | Bernini in-context conditioning for Wan2.x models. |
| WanAnimatePlus BlockSwap (WNE) | [`WNE_AP_WanAnimatePlus BlockSwap`](NODE_REFERENCE.md#wne_ap_wananimateplus-blockswap) | Settings for block swapping, reduces VRAM use by swapping blocks to CPU memory |
| WanAnimatePlus ClipVisionEncode (WNE) | [`WNE_AP_WanAnimatePlus ClipVisionEncode`](NODE_REFERENCE.md#wne_ap_wananimateplus-clipvisionencode) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus ClipVisionEncode V2 (WNE) | [`WNE_AP_WanAnimatePlus ClipVisionEncode V2`](NODE_REFERENCE.md#wne_ap_wananimateplus-clipvisionencode-v2) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus ContextOptions (WNE) | [`WNE_AP_WanAnimatePlus ContextOptions`](NODE_REFERENCE.md#wne_ap_wananimateplus-contextoptions) | Context options for WanVideo, allows splitting the video into context windows and attemps blending them for longer generations than the model and memory otherwise would allow. |
| WanAnimatePlus Decode (WNE) | [`WNE_AP_WanAnimatePlus Decode`](NODE_REFERENCE.md#wne_ap_wananimateplus-decode) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus Encode (WNE) | [`WNE_AP_WanAnimatePlus Encode`](NODE_REFERENCE.md#wne_ap_wananimateplus-encode) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus EverAnimate Embeds (WNE) | [`WNE_AP_WanAnimatePlus EverAnimate Embeds`](NODE_REFERENCE.md#wne_ap_wananimateplus-everanimate-embeds) | EverAnimate conditioning bundle for segmented WanAnimatePlus sampling. |
| WanAnimatePlus LoraSelect (WNE) | [`WNE_AP_WanAnimatePlus LoraSelect`](NODE_REFERENCE.md#wne_ap_wananimateplus-loraselect) | Select a LoRA model from ComfyUI/models/loras |
| WanAnimatePlus LoraSelectMulti (WNE) | [`WNE_AP_WanAnimatePlus LoraSelectMulti`](NODE_REFERENCE.md#wne_ap_wananimateplus-loraselectmulti) | Select a LoRA model from ComfyUI/models/loras |
| WanAnimatePlus ModelLoader (WNE) | [`WNE_AP_WanAnimatePlus ModelLoader`](NODE_REFERENCE.md#wne_ap_wananimateplus-modelloader) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus Sampler (WNE) | [`WNE_AP_WanAnimatePlus Sampler`](NODE_REFERENCE.md#wne_ap_wananimateplus-sampler) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus SamplerExtraArgs (WNE) | [`WNE_AP_WanAnimatePlus SamplerExtraArgs`](NODE_REFERENCE.md#wne_ap_wananimateplus-samplerextraargs) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus SamplerFromSettings (WNE) | [`WNE_AP_WanAnimatePlus SamplerFromSettings`](NODE_REFERENCE.md#wne_ap_wananimateplus-samplerfromsettings) | Utility node with no other functionality than to look cleaner, useful for the live preview as the main sampler node has become a messy monster |
| WanAnimatePlus SamplerSettings (WNE) | [`WNE_AP_WanAnimatePlus SamplerSettings`](NODE_REFERENCE.md#wne_ap_wananimateplus-samplersettings) | Node to output all settings and inputs for the WanVideoSamplerFromSettings -node |
| WanAnimatePlus Samplerv2 (WNE) | [`WNE_AP_WanAnimatePlus Samplerv2`](NODE_REFERENCE.md#wne_ap_wananimateplus-samplerv2) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus SCAIL_2 Embeds (WNE) | [`WNE_AP_WanAnimatePlus SCAIL_2 Embeds`](NODE_REFERENCE.md#wne_ap_wananimateplus-scail_2-embeds) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus Scheduler (WNE) | [`WNE_AP_WanAnimatePlus Scheduler`](NODE_REFERENCE.md#wne_ap_wananimateplus-scheduler) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus Schedulerv2 (WNE) | [`WNE_AP_WanAnimatePlus Schedulerv2`](NODE_REFERENCE.md#wne_ap_wananimateplus-schedulerv2) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus SetBlockSwap (WNE) | [`WNE_AP_WanAnimatePlus SetBlockSwap`](NODE_REFERENCE.md#wne_ap_wananimateplus-setblockswap) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus SetLoRAs (WNE) | [`WNE_AP_WanAnimatePlus SetLoRAs`](NODE_REFERENCE.md#wne_ap_wananimateplus-setloras) | Sets the LoRA weights to be used directly in linear layers of the model, this does NOT merge LoRAs |
| WanAnimatePlus TextEncodeCached (WNE) | [`WNE_AP_WanAnimatePlus TextEncodeCached`](NODE_REFERENCE.md#wne_ap_wananimateplus-textencodecached) | Encodes text prompts into text embeddings. |
| WanAnimatePlus TorchCompileSettings (WNE) | [`WNE_AP_WanAnimatePlus TorchCompileSettings`](NODE_REFERENCE.md#wne_ap_wananimateplus-torchcompilesettings) | torch.compile settings, when connected to the model loader, torch.compile of the selected layers is attempted. |
| WanAnimatePlus Uni3C ControlnetLoader (WNE) | [`WNE_AP_WanAnimatePlus Uni3C ControlnetLoader`](NODE_REFERENCE.md#wne_ap_wananimateplus-uni3c-controlnetloader) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus Uni3C Embeds (WNE) | [`WNE_AP_WanAnimatePlus Uni3C Embeds`](NODE_REFERENCE.md#wne_ap_wananimateplus-uni3c-embeds) | Vendored from wuwukaka's ComfyUI-WanAnimatePlus, re-registered here so this pack is self-contained. |
| WanAnimatePlus VAELoader (WNE) | [`WNE_AP_WanAnimatePlus VAELoader`](NODE_REFERENCE.md#wne_ap_wananimateplus-vaeloader) | Loads Wan VAE model from 'ComfyUI/models/vae' |

### 🐺 C2C/🌊 Wan Experiments/Wan Video Wrapper

| Node | id | What it does |
|---|---|---|
| (Down)load Wav2Vec Model (WNE) | [`WNE_DownloadAndLoadWav2VecModel`](NODE_REFERENCE.md#wne_downloadandloadwav2vecmodel) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| (Download)Load NLF Model (WNE) | [`WNE_DownloadAndLoadNLFModel`](NODE_REFERENCE.md#wne_downloadandloadnlfmodel) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Create CFG Schedule Float List (WNE) | [`WNE_CreateCFGScheduleFloatList`](NODE_REFERENCE.md#wne_createcfgschedulefloatlist) | Helper node to generate a list of floats that can be used to schedule cfg scale for the steps, outside the set range cfg is set to 1.0 |
| Create Schedule Float List (WNE) | [`WNE_CreateScheduleFloatList`](NODE_REFERENCE.md#wne_createschedulefloatlist) | Helper node to generate a list of floats that can be used to schedule things like cfg and lora scale per step |
| Draw ArcFace Landmarks (WNE) | [`WNE_DrawArcFaceLandmarks`](NODE_REFERENCE.md#wne_drawarcfacelandmarks) | Draw face landmarks on an image for visualization/debugging |
| Draw NLF Poses (WNE) | [`WNE_DrawNLFPoses`](NODE_REFERENCE.md#wne_drawnlfposes) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Dummy Comfy Wan Model Object (WNE) | [`WNE_DummyComfyWanModelObject`](NODE_REFERENCE.md#wne_dummycomfywanmodelobject) | Helper node to create empty Wan model to use with BasicScheduler -node to get sigmas |
| Extract Start Frames For Continuations (WNE) | [`WNE_ExtractStartFramesForContinuations`](NODE_REFERENCE.md#wne_extractstartframesforcontinuations) | Extracts the first N frames from a video sequence for continuations. |
| FantasyTalking Model Loader (WNE) | [`WNE_FantasyTalkingModelLoader`](NODE_REFERENCE.md#wne_fantasytalkingmodelloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| FantasyTalking Wav2Vec Embeds (WNE) | [`WNE_FantasyTalkingWav2VecEmbeds`](NODE_REFERENCE.md#wne_fantasytalkingwav2vecembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| HuMo Embeds (WNE) | [`WNE_HuMoEmbeds`](NODE_REFERENCE.md#wne_humoembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Load Lynx Resampler (WNE) | [`WNE_LoadLynxResampler`](NODE_REFERENCE.md#wne_loadlynxresampler) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Load NLF Model (WNE) | [`WNE_LoadNLFModel`](NODE_REFERENCE.md#wne_loadnlfmodel) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Load VQVAE (WNE) | [`WNE_LoadVQVAE`](NODE_REFERENCE.md#wne_loadvqvae) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Lynx Encode Face IP (WNE) | [`WNE_LynxEncodeFaceIP`](NODE_REFERENCE.md#wne_lynxencodefaceip) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Lynx InsightFace Crop (WNE) | [`WNE_LynxInsightFaceCrop`](NODE_REFERENCE.md#wne_lynxinsightfacecrop) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Mocha Embeds (WNE) | [`WNE_MochaEmbeds`](NODE_REFERENCE.md#wne_mochaembeds) | Input for MoCha model: https://github.com/Orange-3DV-Team/MoCha |
| MTV Crafter Encode Poses (WNE) | [`WNE_MTVCrafterEncodePoses`](NODE_REFERENCE.md#wne_mtvcrafterencodeposes) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Multi/InfiniteTalk Model Loader (WNE) | [`WNE_MultiTalkModelLoader`](NODE_REFERENCE.md#wne_multitalkmodelloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Multi/InfiniteTalk Wav2vec2 Embeds (WNE) | [`WNE_MultiTalkWav2VecEmbeds`](NODE_REFERENCE.md#wne_multitalkwav2vecembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| MultiTalk Silent Embeds (WNE) | [`WNE_MultiTalkSilentEmbeds`](NODE_REFERENCE.md#wne_multitalksilentembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| NLF Predict (WNE) | [`WNE_NLFPredict`](NODE_REFERENCE.md#wne_nlfpredict) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Normalize Audio Loudness (WNE) | [`WNE_NormalizeAudioLoudness`](NODE_REFERENCE.md#wne_normalizeaudioloudness) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Qwen Loader (WNE) | [`WNE_QwenLoader`](NODE_REFERENCE.md#wne_qwenloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| ReCamMaster Pose Visualizer (WNE) | [`WNE_ReCamMasterPoseVisualizer`](NODE_REFERENCE.md#wne_recammasterposevisualizer) | Visualizes the camera poses, from Animatediff-Evolved CameraCtrl Pose or a .txt file with RealEstate camera intrinsics and coordinates, in a 3D plot. |
| TextImageEncodeQwenVL (WNE) | [`WNE_TextImageEncodeQwenVL`](NODE_REFERENCE.md#wne_textimageencodeqwenvl) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Wan Video Prompt Extender (WNE) | [`WNE_WanVideoPromptExtender`](NODE_REFERENCE.md#wne_wanvideopromptextender) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Wan Video Prompt Extender Select (WNE) | [`WNE_WanVideoPromptExtenderSelect`](NODE_REFERENCE.md#wne_wanvideopromptextenderselect) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanMove Native (WNE) | [`WNE_WanMove_native`](NODE_REFERENCE.md#wne_wanmove_native) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add Bindweave Embeds (WNE) | [`WNE_WanVideoAddBindweaveEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddbindweaveembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add Control Embeds (WNE) | [`WNE_WanVideoAddControlEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddcontrolembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add Dual Control Embeds (WNE) | [`WNE_WanVideoAddDualControlEmbeds`](NODE_REFERENCE.md#wne_wanvideoadddualcontrolembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add Extra Latent (WNE) | [`WNE_WanVideoAddExtraLatent`](NODE_REFERENCE.md#wne_wanvideoaddextralatent) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add FlashVSR Input (WNE) | [`WNE_WanVideoAddFlashVSRInput`](NODE_REFERENCE.md#wne_wanvideoaddflashvsrinput) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add LucyEdit Latents (WNE) | [`WNE_WanVideoAddLucyEditLatents`](NODE_REFERENCE.md#wne_wanvideoaddlucyeditlatents) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add Lynx Embeds (WNE) | [`WNE_WanVideoAddLynxEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddlynxembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add OneToAll Extend Embeds (WNE) | [`WNE_WanVideoAddOneToAllExtendEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddonetoallextendembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add OneToAll Pose Embeds (WNE) | [`WNE_WanVideoAddOneToAllPoseEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddonetoallposeembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add OneToAll Reference Embeds (WNE) | [`WNE_WanVideoAddOneToAllReferenceEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddonetoallreferenceembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add Pusa Noise (WNE) | [`WNE_WanVideoAddPusaNoise`](NODE_REFERENCE.md#wne_wanvideoaddpusanoise) | Adds latent and timestep noise multipliers when using flowmatch_pusa |
| WanVideo Add S2V Embeds (WNE) | [`WNE_WanVideoAddS2VEmbeds`](NODE_REFERENCE.md#wne_wanvideoadds2vembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add SCAIL Pose Embeds (WNE) | [`WNE_WanVideoAddSCAILPoseEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddscailposeembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add SCAIL Reference Embeds (WNE) | [`WNE_WanVideoAddSCAILReferenceEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddscailreferenceembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add StandIn Latent (WNE) | [`WNE_WanVideoAddStandInLatent`](NODE_REFERENCE.md#wne_wanvideoaddstandinlatent) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add SteadyDancer Embeds (WNE) | [`WNE_WanVideoAddSteadyDancerEmbeds`](NODE_REFERENCE.md#wne_wanvideoaddsteadydancerembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add StoryMem Latents (WNE) | [`WNE_WanVideoAddStoryMemLatents`](NODE_REFERENCE.md#wne_wanvideoaddstorymemlatents) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Add TTMLatents (WNE) | [`WNE_WanVideoAddTTMLatents`](NODE_REFERENCE.md#wne_wanvideoaddttmlatents) | https://github.com/time-to-move/TTM |
| WanVideo Add WanMove Tracks (WNE) | [`WNE_WanVideoAddWanMoveTracks`](NODE_REFERENCE.md#wne_wanvideoaddwanmovetracks) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Animate Embeds (WNE) | [`WNE_WanVideoAnimateEmbeds`](NODE_REFERENCE.md#wne_wanvideoanimateembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Apply NAG (WNE) | [`WNE_WanVideoApplyNAG`](NODE_REFERENCE.md#wne_wanvideoapplynag) | Adds NAG prompt embeds to original prompt embeds: 'https://github.com/ChenDarYen/Normalized-Attention-Guidance' |
| WanVideo ATI Comfy (WNE) | [`WNE_WanVideoATI_comfy`](NODE_REFERENCE.md#wne_wanvideoati_comfy) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo ATI Tracks (WNE) | [`WNE_WanVideoATITracks`](NODE_REFERENCE.md#wne_wanvideoatitracks) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo ATI Tracks Visualize (WNE) | [`WNE_WanVideoATITracksVisualize`](NODE_REFERENCE.md#wne_wanvideoatitracksvisualize) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Block List (WNE) | [`WNE_WanVideoBlockList`](NODE_REFERENCE.md#wne_wanvideoblocklist) | Comma separated list of blocks to apply block swap to, can also use ranges like '0-5' or '0,2,3-5' etc., can be connected to the dense_blocks input of 'WanVideoSetRadialAttention' node |
| WanVideo Block Swap (WNE) | [`WNE_WanVideoBlockSwap`](NODE_REFERENCE.md#wne_wanvideoblockswap) | Settings for block swapping, reduces VRAM use by swapping blocks to CPU memory |
| WanVideo CLIP Text Encoder Loader (WNE) | [`WNE_LoadWanVideoClipTextEncoder`](NODE_REFERENCE.md#wne_loadwanvideocliptextencoder) | Loads Wan clip_vision model from 'ComfyUI/models/clip_vision' |
| WanVideo ClipVision Encode (WNE) | [`WNE_WanVideoClipVisionEncode`](NODE_REFERENCE.md#wne_wanvideoclipvisionencode) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Combine Embeds (WNE) | [`WNE_WanVideoCombineEmbeds`](NODE_REFERENCE.md#wne_wanvideocombineembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Context Options (WNE) | [`WNE_WanVideoContextOptions`](NODE_REFERENCE.md#wne_wanvideocontextoptions) | Context options for WanVideo, allows splitting the video into context windows and attemps blending them for longer generations than the model and memory otherwise would allow. |
| WanVideo Control Embeds (WNE) | [`WNE_WanVideoControlEmbeds`](NODE_REFERENCE.md#wne_wanvideocontrolembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Controlnet Apply (WNE) | [`WNE_WanVideoControlnet`](NODE_REFERENCE.md#wne_wanvideocontrolnet) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Controlnet Loader (WNE) | [`WNE_WanVideoControlnetLoader`](NODE_REFERENCE.md#wne_wanvideocontrolnetloader) | Loads ControlNet model from 'https://huggingface.co/collections/TheDenk/wan21-controlnets-68302b430411dafc0d74d2fc' |
| WanVideo Decode (WNE) | [`WNE_WanVideoDecode`](NODE_REFERENCE.md#wne_wanvideodecode) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Draw WanMove Tracks (WNE) | [`WNE_WanVideoWanDrawWanMoveTracks`](NODE_REFERENCE.md#wne_wanvideowandrawwanmovetracks) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo EasyCache (WNE) | [`WNE_WanVideoEasyCache`](NODE_REFERENCE.md#wne_wanvideoeasycache) | EasyCache for WanVideoWrapper, source https://github.com/H-EmbodVis/EasyCache |
| WanVideo Empty Embeds (WNE) | [`WNE_WanVideoEmptyEmbeds`](NODE_REFERENCE.md#wne_wanvideoemptyembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Encode (WNE) | [`WNE_WanVideoEncode`](NODE_REFERENCE.md#wne_wanvideoencode) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Encode Latent Batch (WNE) | [`WNE_WanVideoEncodeLatentBatch`](NODE_REFERENCE.md#wne_wanvideoencodelatentbatch) | Encodes a batch of images individually to create a latent video batch where each video is a single frame, useful for I2V init purposes, for example as multiple context window inits |
| WanVideo Enhance-A-Video (WNE) | [`WNE_WanVideoEnhanceAVideo`](NODE_REFERENCE.md#wne_wanvideoenhanceavideo) | https://github.com/NUS-HPC-AI-Lab/Enhance-A-Video |
| WanVideo Experimental Args (WNE) | [`WNE_WanVideoExperimentalArgs`](NODE_REFERENCE.md#wne_wanvideoexperimentalargs) | Experimental stuff |
| WanVideo Extra Model Select (WNE) | [`WNE_WanVideoExtraModelSelect`](NODE_REFERENCE.md#wne_wanvideoextramodelselect) | Extra model to load and add to the main model, ie. |
| WanVideo FlashVSR Decoder Loader (WNE) | [`WNE_WanVideoFlashVSRDecoderLoader`](NODE_REFERENCE.md#wne_wanvideoflashvsrdecoderloader) | Loads Wan VAE model from 'ComfyUI/models/vae' |
| WanVideo Free Init Args (WNE) | [`WNE_WanVideoFreeInitArgs`](NODE_REFERENCE.md#wne_wanvideofreeinitargs) | https://github.com/TianxingWu/FreeInit; FreeInit, a concise yet effective method to improve temporal consistency of videos generated by diffusion models |
| WanVideo FunCamera Embeds (WNE) | [`WNE_WanVideoFunCameraEmbeds`](NODE_REFERENCE.md#wne_wanvideofuncameraembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Image Resize To Closest (WNE) | [`WNE_WanVideoImageResizeToClosest`](NODE_REFERENCE.md#wne_wanvideoimageresizetoclosest) | Resizes image to the closest supported resolution based on aspect ratio and max pixels, according to the original code |
| WanVideo ImageClip Encode (Deprecated) (WNE) | [`WNE_WanVideoImageClipEncode`](NODE_REFERENCE.md#wne_wanvideoimageclipencode) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo ImageToVideo Encode (WNE) | [`WNE_WanVideoImageToVideoEncode`](NODE_REFERENCE.md#wne_wanvideoimagetovideoencode) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Latent ReScale (WNE) | [`WNE_WanVideoLatentReScale`](NODE_REFERENCE.md#wne_wanvideolatentrescale) | Rescale latents to match the expected range for encoding or decoding between native ComfyUI VAE and the WanVideoWrapper VAE. |
| WanVideo Long I2V Multi/InfiniteTalk (WNE) | [`WNE_WanVideoImageToVideoMultiTalk`](NODE_REFERENCE.md#wne_wanvideoimagetovideomultitalk) | Enables Multi/InfiniteTalk long video generation sampling method, the video is created in windows with overlapping frames. |
| WanVideo Long SkyReelsV3 A2V (WNE) | [`WNE_WanVideoImageToVideoSkyreelsv3_audio`](NODE_REFERENCE.md#wne_wanvideoimagetovideoskyreelsv3_audio) | Enables Multi/InfiniteTalk long video generation sampling method, the video is created in windows with overlapping frames. |
| WanVideo LongCat Avatar Extend Embeds (WNE) | [`WNE_WanVideoLongCatAvatarExtendEmbeds`](NODE_REFERENCE.md#wne_wanvideolongcatavatarextendembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Loop Args (WNE) | [`WNE_WanVideoLoopArgs`](NODE_REFERENCE.md#wne_wanvideoloopargs) | Looping through latent shift as shown in https://github.com/YisuiTT/Mobius/ |
| WanVideo Lora Block Edit (WNE) | [`WNE_WanVideoLoraBlockEdit`](NODE_REFERENCE.md#wne_wanvideolorablockedit) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Lora Select (WNE) | [`WNE_WanVideoLoraSelect`](NODE_REFERENCE.md#wne_wanvideoloraselect) | Select a LoRA model from ComfyUI/models/loras |
| WanVideo Lora Select By Name (WNE) | [`WNE_WanVideoLoraSelectByName`](NODE_REFERENCE.md#wne_wanvideoloraselectbyname) | Select a LoRA model from ComfyUI/models/loras |
| WanVideo Lora Select Multi (WNE) | [`WNE_WanVideoLoraSelectMulti`](NODE_REFERENCE.md#wne_wanvideoloraselectmulti) | Select a LoRA model from ComfyUI/models/loras |
| WanVideo MagCache (WNE) | [`WNE_WanVideoMagCache`](NODE_REFERENCE.md#wne_wanvideomagcache) | MagCache for WanVideoWrapper, source https://github.com/Zehong-Ma/MagCache |
| WanVideo MiniMax Remover Embeds (WNE) | [`WNE_WanVideoMiniMaxRemoverEmbeds`](NODE_REFERENCE.md#wne_wanvideominimaxremoverembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Model Loader (WNE) | [`WNE_WanVideoModelLoader`](NODE_REFERENCE.md#wne_wanvideomodelloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo MTV Crafter Motion (WNE) | [`WNE_WanVideoAddMTVMotion`](NODE_REFERENCE.md#wne_wanvideoaddmtvmotion) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Pass Images From Samples (WNE) | [`WNE_WanVideoPassImagesFromSamples`](NODE_REFERENCE.md#wne_wanvideopassimagesfromsamples) | Gets possible already decoded images from the samples dictionary, used with Multi/InfiniteTalk sampling |
| WanVideo Phantom Embeds (WNE) | [`WNE_WanVideoPhantomEmbeds`](NODE_REFERENCE.md#wne_wanvideophantomembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Preview Embeds (WNE) | [`WNE_WanVideoPreviewEmbeds`](NODE_REFERENCE.md#wne_wanvideopreviewembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo RealisDance Latents (WNE) | [`WNE_WanVideoRealisDanceLatents`](NODE_REFERENCE.md#wne_wanvideorealisdancelatents) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo ReCamMaster Camera Embed (WNE) | [`WNE_WanVideoReCamMasterCameraEmbed`](NODE_REFERENCE.md#wne_wanvideorecammastercameraembed) | https://github.com/KwaiVGI/ReCamMaster |
| WanVideo ReCamMaster Default Camera (WNE) | [`WNE_WanVideoReCamMasterDefaultCamera`](NODE_REFERENCE.md#wne_wanvideorecammasterdefaultcamera) | https://github.com/KwaiVGI/ReCamMaster |
| WanVideo ReCamMaster Generate Orbit Camera (WNE) | [`WNE_WanVideoReCamMasterGenerateOrbitCamera`](NODE_REFERENCE.md#wne_wanvideorecammastergenerateorbitcamera) | https://github.com/KwaiVGI/ReCamMaster |
| WanVideo RoPE Function (WNE) | [`WNE_WanVideoRoPEFunction`](NODE_REFERENCE.md#wne_wanvideoropefunction) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Sampler (WNE) | [`WNE_WanVideoSampler`](NODE_REFERENCE.md#wne_wanvideosampler) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Sampler From Settings (WNE) | [`WNE_WanVideoSamplerFromSettings`](NODE_REFERENCE.md#wne_wanvideosamplerfromsettings) | Utility node with no other functionality than to look cleaner, useful for the live preview as the main sampler node has become a messy monster |
| WanVideo Sampler Settings (WNE) | [`WNE_WanVideoSamplerSettings`](NODE_REFERENCE.md#wne_wanvideosamplersettings) | Node to output all settings and inputs for the WanVideoSamplerFromSettings -node |
| WanVideo Sampler v2 (WNE) | [`WNE_WanVideoSamplerv2`](NODE_REFERENCE.md#wne_wanvideosamplerv2) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Scheduler (WNE) | [`WNE_WanVideoScheduler`](NODE_REFERENCE.md#wne_wanvideoscheduler) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Scheduler v2 (WNE) | [`WNE_WanVideoSchedulerv2`](NODE_REFERENCE.md#wne_wanvideoschedulerv2) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Set Attention Mode Override (WNE) | [`WNE_WanVideoSetAttentionModeOverride`](NODE_REFERENCE.md#wne_wanvideosetattentionmodeoverride) | Override the attention mode for the model for specific step and/or block range |
| WanVideo Set BlockSwap (WNE) | [`WNE_WanVideoSetBlockSwap`](NODE_REFERENCE.md#wne_wanvideosetblockswap) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Set LoRAs (WNE) | [`WNE_WanVideoSetLoRAs`](NODE_REFERENCE.md#wne_wanvideosetloras) | Sets the LoRA weights to be used directly in linear layers of the model, this does NOT merge LoRAs |
| WanVideo Set Radial Attention (WNE) | [`WNE_WanVideoSetRadialAttention`](NODE_REFERENCE.md#wne_wanvideosetradialattention) | Sets radial attention parameters, dense attention refers to normal attention |
| WanVideo Sigma To Step (WNE) | [`WNE_WanVideoSigmaToStep`](NODE_REFERENCE.md#wne_wanvideosigmatostep) | Simply passes a float value as an integer, used to set start/end steps with sigma threshold |
| WanVideo SLG (WNE) | [`WNE_WanVideoSLG`](NODE_REFERENCE.md#wne_wanvideoslg) | Skips uncond on the selected blocks |
| WanVideo SVIPro Embeds (WNE) | [`WNE_WanVideoSVIProEmbeds`](NODE_REFERENCE.md#wne_wanvideosviproembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo T5 Text Encoder Loader (WNE) | [`WNE_LoadWanVideoT5TextEncoder`](NODE_REFERENCE.md#wne_loadwanvideot5textencoder) | Loads Wan text_encoder model from 'ComfyUI/models/LLM' |
| WanVideo TeaCache (WNE) | [`WNE_WanVideoTeaCache`](NODE_REFERENCE.md#wne_wanvideoteacache) | Patch WanVideo model to use TeaCache. |
| WanVideo TextEmbed Bridge (WNE) | [`WNE_WanVideoTextEmbedBridge`](NODE_REFERENCE.md#wne_wanvideotextembedbridge) | Bridge between ComfyUI native text embedding and WanVideoWrapper text embedding |
| WanVideo TextEncode (WNE) | [`WNE_WanVideoTextEncode`](NODE_REFERENCE.md#wne_wanvideotextencode) | Encodes text prompts into text embeddings. |
| WanVideo TextEncode Cached (WNE) | [`WNE_WanVideoTextEncodeCached`](NODE_REFERENCE.md#wne_wanvideotextencodecached) | Encodes text prompts into text embeddings. |
| WanVideo TextEncodeSingle (WNE) | [`WNE_WanVideoTextEncodeSingle`](NODE_REFERENCE.md#wne_wanvideotextencodesingle) | Encodes text prompt into text embedding. |
| WanVideo Tiny VAE Loader (WNE) | [`WNE_WanVideoTinyVAELoader`](NODE_REFERENCE.md#wne_wanvideotinyvaeloader) | Loads Wan VAE model from 'ComfyUI/models/vae_approx' |
| WanVideo Torch Compile Settings (WNE) | [`WNE_WanVideoTorchCompileSettings`](NODE_REFERENCE.md#wne_wanvideotorchcompilesettings) | torch.compile settings, when connected to the model loader, torch.compile of the selected layers is attempted. |
| WanVideo UltraVico Settings (WNE) | [`WNE_WanVideoUltraVicoSettings`](NODE_REFERENCE.md#wne_wanvideoultravicosettings) | Set UltraVico parameters, attention mode still needs to be set to sageattn_ultravico, https://github.com/thu-ml/DiT-Extrapolation |
| WanVideo Uni3C Controlnet Loader (WNE) | [`WNE_WanVideoUni3C_ControlnetLoader`](NODE_REFERENCE.md#wne_wanvideouni3c_controlnetloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Uni3C Embeds (WNE) | [`WNE_WanVideoUni3C_embeds`](NODE_REFERENCE.md#wne_wanvideouni3c_embeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo UniAnimate DWPose Detector (WNE) | [`WNE_WanVideoUniAnimateDWPoseDetector`](NODE_REFERENCE.md#wne_wanvideounianimatedwposedetector) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo UniAnimate Pose Input (WNE) | [`WNE_WanVideoUniAnimatePoseInput`](NODE_REFERENCE.md#wne_wanvideounianimateposeinput) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo UniLumos Embeds (WNE) | [`WNE_WanVideoUniLumosEmbeds`](NODE_REFERENCE.md#wne_wanvideounilumosembeds) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo VACE Encode (WNE) | [`WNE_WanVideoVACEEncode`](NODE_REFERENCE.md#wne_wanvideovaceencode) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo VACE Module Select (WNE) | [`WNE_WanVideoVACEModelSelect`](NODE_REFERENCE.md#wne_wanvideovacemodelselect) | VACE model to use when not using model that has it included, loaded from 'ComfyUI/models/diffusion_models' |
| WanVideo VACE Start To End Frame (WNE) | [`WNE_WanVideoVACEStartToEndFrame`](NODE_REFERENCE.md#wne_wanvideovacestarttoendframe) | Helper node to create start/end frame batch and masks for VACE |
| WanVideo VAE Loader (WNE) | [`WNE_WanVideoVAELoader`](NODE_REFERENCE.md#wne_wanvideovaeloader) | Loads Wan VAE model from 'ComfyUI/models/vae' |
| WanVideo VRAM Management (WNE) | [`WNE_WanVideoVRAMManagement`](NODE_REFERENCE.md#wne_wanvideovrammanagement) | Alternative offloading method from DiffSynth-Studio, more aggressive in reducing memory use than block swapping, but can be slower |
| WanVideoSampler v2 Extra Args (WNE) | [`WNE_WanVideoSamplerExtraArgs`](NODE_REFERENCE.md#wne_wanvideosamplerextraargs) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Wav2vec2 Model Loader (WNE) | [`WNE_Wav2VecModelLoader`](NODE_REFERENCE.md#wne_wav2vecmodelloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| Whisper Model Loader (WNE) | [`WNE_WhisperModelLoader`](NODE_REFERENCE.md#wne_whispermodelloader) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |

### 🐺 C2C/🌊 Wan Experiments/Wan Video Wrapper/Ovi

| Node | id | What it does |
|---|---|---|
| Ovi MMAudio VAE Loader (WNE) | [`WNE_OviMMAudioVAELoader`](NODE_REFERENCE.md#wne_ovimmaudiovaeloader) | Loads MMAudio VAE for Ovi audio generation |
| WanVideo Add MMAudio To Latents (WNE) | [`WNE_WanVideoAddOviAudioToLatents`](NODE_REFERENCE.md#wne_wanvideoaddoviaudiotolatents) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Decode Ovi Audio (WNE) | [`WNE_WanVideoDecodeOviAudio`](NODE_REFERENCE.md#wne_wanvideodecodeoviaudio) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Empty MMAudio Latents (WNE) | [`WNE_WanVideoEmptyMMAudioLatents`](NODE_REFERENCE.md#wne_wanvideoemptymmaudiolatents) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Encode Ovi Audio (WNE) | [`WNE_WanVideoEncodeOviAudio`](NODE_REFERENCE.md#wne_wanvideoencodeoviaudio) | Vendored from Kijai's ComfyUI-WanVideoWrapper, re-registered here so this pack is self-contained. |
| WanVideo Ovi CFG (WNE) | [`WNE_WanVideoOviCFG`](NODE_REFERENCE.md#wne_wanvideoovicfg) | Adds Ovi negative text embeddings and audio CFG scale to the text embeddings dictionary |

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
