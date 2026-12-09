import folder_paths
import torch

from comfy.utils import load_torch_file
import comfy.model_management as mm
device = mm.get_torch_device()
offload_device = mm.unet_offload_device()

class WanVideoAddFlashVSRInput:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "embeds": ("WANVIDIMAGE_EMBEDS", {"tooltip": "Base image embeddings dictionary to attach FlashVSR low-resolution reference frames to"}),
                    "images": ("IMAGE", {"tooltip": "Low-res video frames to enhance"}),
                    "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Strength to apply the FlashVSR latent"}),
                }
        }

    RETURN_TYPES = ("WANVIDIMAGE_EMBEDS",)
    RETURN_NAMES = ("image_embeds",)
    OUTPUT_TOOLTIPS = ("Image embeddings dictionary with FlashVSR low-resolution reference frames and strength attached; connect to the sampler's image_embeds input.",)
    FUNCTION = "add"
    CATEGORY = "WanVideoWrapper"

    def add(self, embeds, images, strength):
        updated = dict(embeds)
        updated["flashvsr_LQ_images"] = images
        updated["flashvsr_strength"] = strength
        return (updated,)


class WanVideoFlashVSRDecoderLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_name": (folder_paths.get_filename_list("vae"), {"tooltip": "These models are loaded from 'ComfyUI/models/vae'"}),
            },
            "optional": {
                "precision": (["fp16", "fp32", "bf16"],
                    {"default": "bf16", "tooltip": "Floating-point precision used when loading and running the FlashVSR TC decoder"}
                ),
            }
        }

    RETURN_TYPES = ("WANVAE",)
    RETURN_NAMES = ("vae", )
    OUTPUT_TOOLTIPS = ("Loaded FlashVSR TCDecoder VAE model; connect to a WanVideo decode node's vae input.",)
    FUNCTION = "loadmodel"
    CATEGORY = "WanVideoWrapper"
    DESCRIPTION = "Loads Wan VAE model from 'ComfyUI/models/vae'"

    def loadmodel(self, model_name, precision="bf16"):
        from .TCDecoder import build_tcdecoder
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        model_path = folder_paths.get_full_path("vae", model_name)
        sd = load_torch_file(model_path, safe_load=True)

        TCDecoder = build_tcdecoder(new_channels=[512, 256, 128, 128], new_latent_channels=16+768, dtype=dtype)
        # L9.493: a wrong kind of file (Wan VAE, tiny VAE, diffusion model, ...) used to surface as a raw
        # load_state_dict RuntimeError listing hundreds of keys. Name the expected file instead.
        try:
            TCDecoder.load_state_dict(sd, strict=True)
        except (RuntimeError, KeyError) as e:
            raise ValueError(
                f"'{model_name}' is not a FlashVSR TCDecoder checkpoint ({type(e).__name__}: "
                f"{str(e).splitlines()[0][:200]}). WanVideo FlashVSR Decoder Loader expects the FlashVSR "
                "TCDecoder weights in models/vae (for example TCDecoder.safetensors / Wan2_1_FlashVSR_TCDecoder_fp32.safetensors), "
                "not a regular Wan VAE, tiny VAE or diffusion model.") from e
        TCDecoder.to(dtype)

        return (TCDecoder,)

NODE_CLASS_MAPPINGS = {
    "WanVideoAddFlashVSRInput": WanVideoAddFlashVSRInput,
    "WanVideoFlashVSRDecoderLoader": WanVideoFlashVSRDecoderLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanVideoAddFlashVSRInput": "WanVideo Add FlashVSR Input",
    "WanVideoFlashVSRDecoderLoader": "WanVideo FlashVSR Decoder Loader",
}
