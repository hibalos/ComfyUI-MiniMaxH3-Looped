import torch

from . import choices, resolve
from .adapter_core import LoopedH3Patcher, PiH3AlignedPatcher
from .audio_tail import KV_MODES, clean_audio_tail
from .math_utils import U_PIH3_4STEP, shift_sigma
from .postprocess import temporal_hf_grain_stabilize_chunked

CATEGORY = "MiniMax H3/Looped"
CHUNK = ("INT", {"default": 4096, "min": 32, "max": 65536, "step": 32})
PRECISION = (["auto", "w8a16"],)
SCALE = ("FLOAT", {"default": 1.0, "min": 0., "max": 4., "step": 0.05})


class MiniMaxH3LoopedSigmas:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("SIGMAS", "SIGMAS", "SIGMAS")
    RETURN_NAMES = ("full", "stage1", "stage2")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"shift_video": ("FLOAT", {"default": 12., "min": 0.1, "max": 100.})}}

    def execute(self, shift_video=12.):
        s = torch.tensor([shift_sigma(u, shift_video) for u in U_PIH3_4STEP], dtype=torch.float32)
        return s, s[:3].clone(), s[2:].clone()


class MiniMaxH3PiH3AlignedLoader:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "aligned": (choices("diffusion_pytorch_model.safetensors"),),
            "strength": SCALE, "lora_mode": (["residual_branch", "comfy_patch"],),
            "mlp_chunk_tokens": CHUNK, "precision_mode": PRECISION}}

    def execute(self, model, aligned, **kwargs):
        return (PiH3AlignedPatcher.apply(model, resolve(aligned), **kwargs),)


class MiniMaxH3LoopedApply:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "adapter": (choices("looped_h3_adapter.safetensors"),),
            "loops": ("INT", {"default": 3, "min": 1, "max": 4}),
            "lora_scale": SCALE, "alpha_mult": SCALE,
            "enable_gated_xsa": ("BOOLEAN", {"default": True}),
            "mlp_chunk_tokens": CHUNK, "prioritize_core_vram": ("BOOLEAN", {"default": True}),
            "ablation_mode": (["full", "fixed_gate_no_lora", "core_lora_only"],),
            "precision_mode": PRECISION}}

    def execute(self, model, adapter, **kwargs):
        return (LoopedH3Patcher.apply(model, resolve(adapter), **kwargs),)


class MiniMaxH3CleanAudioTail:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("audio_latent", "info")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",), "video_latent": ("LATENT",),
            "start_mode": (["carry_step1", "v2a_fresh"],),
            "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**64-1, "control_after_generate": False}),
            "kv_mode": (KV_MODES,), "solver": (["euler", "ab2_variable"],),
            "proxy_short_edge": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 32,
                                          "tooltip": "0 = auto"}),
            "mlp_chunk_tokens": CHUNK, "precision_mode": PRECISION},
            "optional": {"audio_latent_step1": ("LATENT",), "video_images": ("IMAGE",),
                         "video_vae": ("VAE",)}}

    def execute(self, **kwargs):
        return clean_audio_tail(**kwargs)


class MiniMaxH3GrainStabilize:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "strength": ("FLOAT", {"default": 0.85, "min": 0., "max": 1.}),
            "chunk_frames": ("INT", {"default": 48, "min": 1, "max": 256}),
            "radius": ("INT", {"default": 2, "min": 1, "max": 8}),
            "sigma_motion": ("FLOAT", {"default": 0.025, "min": 0.001, "max": 1., "step": 0.001}),
            "max_delta": ("FLOAT", {"default": 0.026, "min": 0., "max": 1., "step": 0.001})}}

    def execute(self, **kwargs):
        return (temporal_hf_grain_stabilize_chunked(**kwargs),)


NODES = {
    MiniMaxH3LoopedSigmas: "MiniMax H3 Looped 4-Step Sigmas",
    MiniMaxH3PiH3AlignedLoader: "MiniMax H3 pi-H3 Aligned Loader",
    MiniMaxH3LoopedApply: "MiniMax H3 Looped Core Apply",
    MiniMaxH3CleanAudioTail: "MiniMax H3 Clean Audio Tail",
    MiniMaxH3GrainStabilize: "MiniMax H3 Grain Stabilize",
}
NODE_CLASS_MAPPINGS = {node.__name__: node for node in NODES}
NODE_DISPLAY_NAME_MAPPINGS = {node.__name__: name for node, name in NODES.items()}
