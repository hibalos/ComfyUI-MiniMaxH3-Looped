"""ComfyUI adaptation of ModelsLab's Looped-H3 v2.1 block execution & pi-H3 loading.

Modified from ModelsLab/MiniMax-H3-Looped (Apache 2.0) to support ComfyUI native
MiniMaxH3Model hooks, DynamicVRAM prefetch, residual-branch LoRAs, and chunked SwiGLU.
Keep weights on CPU and per-forward state on the stack.
"""
import inspect
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import comfy.model_prefetch as prefetch
from comfy.ldm.minimax import model as h3
from comfy.patcher_extension import WrappersMP
from comfy.weight_adapter.lora import LoRAAdapter

from .math_utils import (apply_qk_norm_and_rope, apply_video_only_gated_xsa,
                         fp32_rms, full_precision_mm_context)

DEFAULTS = dict(num_blocks=50, core_start=22, core_end=38, d_model=5376,
                lora_rank=16, lora_alpha=16, recur_lora_rank=8, recur_lora_alpha=8,
                ram_rank=32, audio_ram_rank=16, ram_eta=0.5, max_loops=4,
                enable_gated_xsa=True)
PI_HEADS = {
    "audio_proj_out.weight": "final_layer.audio_out.weight",
    "audio_proj_out.bias": "final_layer.audio_out.bias",
    "proj_out.weight": "final_layer.video_out.weight",
    "proj_out.bias": "final_layer.video_out.bias",
    "norm_out.norm.weight": "final_layer.norm.weight",
    "norm_out.linear.weight": "final_layer.adaln_proj.linear.weight",
    "norm_out.linear.bias": "final_layer.adaln_proj.linear.bias",
}
PI_BRANCHES = {
    "attn.to_out.0": ("to_out", "attn.out_proj"),
    "ff.net.0.proj": ("ff_proj", "mlp.fc1"),
    "ff.net.2": ("ff_out", "mlp.fc2"),
}


def check_model(dm):
    if not isinstance(dm, h3.MiniMaxH3Model) or dm.final_layer.audio_out is None:
        raise ValueError("Expected a ComfyUI MiniMax H3 AV MODEL")
    return dm


def dimensions(dm):
    block = dm.blocks[0]
    d = dm.hidden_size
    inner = block.attn.heads * block.attn.head_dim
    f = block.mlp.fc2.in_features
    return dict(to_q=(d, inner), to_k=(d, inner), to_v=(d, inner),
                to_out=(inner, d), ff_proj=(d, 2*f), ff_out=(f, d))


class Reader:
    def __init__(self, state):
        self.state = dict(state)

    def take(self, name, shape):
        t = self.state.pop(name, None)
        if t is None or tuple(t.shape) != tuple(shape):
            got = None if t is None else tuple(t.shape)
            raise ValueError(f"Incompatible H3 weights: {name} expected {tuple(shape)}, got {got}")
        return t

    def pair(self, prefix, dims, rank, branch, upper=False):
        a, b = ("A", "B") if upper else ("a", "b")
        down = self.take(f"{prefix}.lora_{a}.weight", (rank, dims[0]))
        up = self.take(f"{prefix}.lora_{b}.weight", (dims[1], rank))
        if branch == "ff_proj":
            # Diffusers [up, gate] -> Comfy [gate, up].
            up = torch.cat(up.chunk(2, 0)[::-1], 0)
        return down, up

    def finish(self):
        if self.state:
            raise ValueError(f"Unexpected H3 keys: {sorted(self.state)[:10]}")


def read_pi(dm, state, rank=64):
    reader = Reader(state)
    heads = PI_HEADS.copy()
    if "norm_out.folded_bias" in state:
        heads["norm_out.folded_bias"] = heads.pop("norm_out.linear.bias")
    dims = dimensions(dm)
    pairs = {}
    for i in range(len(dm.blocks)):
        src = f"transformer_blocks.{i}."
        heads[src + "adaln_proj.linear.weight"] = f"blocks.{i}.adaln_proj.linear.weight"
        pairs[i] = {name: reader.pair(src + key, dims[name], rank, name, True)
                    for key, (name, _) in PI_BRANCHES.items()}
    replacements = {}
    for src, dst in heads.items():
        path, attr = dst.rsplit(".", 1)
        target = getattr(dm.get_submodule(path), attr)
        replacements["diffusion_model." + dst] = ("set", (reader.take(src, target.shape),))
    reader.finish()
    return replacements, pairs


def read_loop(dm, state, config):
    c = {**DEFAULTS, **config}
    start, end, n = c["core_start"], c["core_end"], c["max_loops"]
    d = dm.hidden_size
    if (len(dm.blocks) != c["num_blocks"] or d != c["d_model"]
            or not 0 <= start < end <= len(dm.blocks)):
        raise ValueError("Looped config incompatible with base DiT depth or width")
    reader = Reader(state)
    gates = {key: reader.take(key, shape).float() for key, shape in {
        "loop_out_alpha": (n, d), "audio_out_alpha": (n,), "xsa_gate_logits": (end-start,),
        "lora_pass_scale": (n,), "recur_pass_scale": (n,), "reentry_mix_logits": (n,)
    }.items()}
    dims = dimensions(dm)
    blocks = {}
    for i in range(start, end):
        block = {}
        for kind, prefix in (("core", ""), ("recur", "recur_")):
            rank = c[prefix + "lora_rank"]
            block[kind] = {name: reader.pair(f"{kind}_lora.branches.b{i}_{name}", dim, rank, name)
                           for name, dim in dims.items() if kind == "core" or name.startswith("to_")}
        for prefix in ("", "audio_"):
            rank = c[prefix + "ram_rank"]
            stem = f"{prefix}ram_blocks.{i}."
            block[prefix + "ram"] = (reader.take(stem+"down.weight", (rank, d)),
                                     reader.take(stem+"loop_bias", (n, rank)),
                                     reader.take(stem+"up.weight", (2*d, rank)))
        blocks[i] = block
    reader.finish()
    return c, gates, blocks


def stage(groups, h):
    # Copy only the current block. Reuse the two FF matrices across all chunks.
    weights = {}
    for branches, scale in groups:
        if scale:
            for name, (a, b) in branches.items():
                weights.setdefault(name, []).append((a.to(h), b.to(h), scale))
    return weights


def residual(y, x, weights, name):
    for down, up, scale in weights.get(name, ()):
        # Accumulate directly into the projected slice, including strided Q/K/V.
        y.addmm_(F.linear(x, down), up.t(), alpha=scale)
    return y


def bhsd(x):
    return x.transpose(0, 1).unsqueeze(0)


def attention(attn, x, rope, options, weights, xsa=None, kv=None):
    qkv = attn.qkv_proj(x)
    q, k, v = qkv.chunk(3, dim=-1)
    for y, name in zip((q, k, v), ("to_q", "to_k", "to_v")):
        residual(y, x, weights, name)
    shape = (x.shape[0], attn.heads, attn.head_dim)
    q, k = apply_qk_norm_and_rope(attn, q.view(shape), k.view(shape), rope, x.device)
    v = v.view(shape)
    key, value = bhsd(k), bhsd(v)
    if kv is not None:
        key, value = kv(key, value)
    inputs = [h3.AttentionTensorContainer(t) for t in (bhsd(q), key, value)]
    out = h3.optimized_attention(*inputs, attn.heads, preferred_attention=attn.comfy_attention,
                                 mask=None, skip_reshape=True, transformer_options=options)[0]
    if xsa is not None:
        out = apply_video_only_gated_xsa(out.view(shape), v, *xsa).flatten(1)
    return residual(attn.out_proj(out), out, weights, "to_out")


def mlp_chunk(mlp, x, weights):
    gate, up = residual(mlp.fc1(x), x, weights, "ff_proj").chunk(2, -1)
    act = F.silu(gate).mul_(up)
    return residual(mlp.fc2(act), act, weights, "ff_out")


def run_block(block, x, emb, segments, rope, options, chunk, groups=(), xsa=None, kv=None):
    weights = stage(groups, x)
    s1, m1, g1, s2, m2, g2 = block.adaln_proj(emb)
    norm = h3._mod_scale_shift(block.norm1(x), s1, m1, segments)
    att = attention(block.attn, norm, rope, options, weights, xsa, kv)
    x = h3._mod_gate(x, g1, att, segments)
    del att, norm
    h = h3._mod_scale_shift(block.norm2(x), s2, m2, segments)
    for part in h.split(chunk):
        part.copy_(mlp_chunk(block.mlp, part, weights))
    return h3._mod_gate(x, g2, h, segments)


def with_precision(model, mode):
    if mode == "w8a16":
        def force(executor, *args, **kwargs):
            with full_precision_mm_context(executor.class_obj, True):
                return executor(*args, **kwargs)
        model.add_wrapper(WrappersMP.DIFFUSION_MODEL, force)
    return model


class PiResidual:
    def __init__(self, block, pairs, strength, chunk):
        self.block, self.group, self.chunk = block, (pairs, strength), chunk

    def __call__(self, args, extra):
        return {"img": run_block(self.block, args["img"], args["t_emb"], args["mod_segments"],
                                 args["rope_freqs"], args["transformer_options"], self.chunk, [self.group])}


class PiH3AlignedPatcher:
    @staticmethod
    def apply(model, path, strength=1.0, lora_mode="residual_branch",
              mlp_chunk_tokens=4096, precision_mode="auto"):
        dm = check_model(model.model.diffusion_model)
        state = load_file(path, device="cpu") if not isinstance(path, dict) else path
        replacements, pairs = read_pi(dm, state)
        clone = model.clone()
        if len(clone.add_patches(replacements, 1.0)) != len(replacements):
            raise ValueError("MODEL did not accept all pi-H3 replacements")
        if lora_mode == "comfy_patch":
            patches = {}
            for i, group in pairs.items():
                for name, target in PI_BRANCHES.values():
                    a, b = group[name]
                    patches[f"diffusion_model.blocks.{i}.{target}.weight"] = LoRAAdapter(
                        set(), (b, a, a.shape[0], None, None, None))
            if len(clone.add_patches(patches, strength)) != len(patches):
                raise ValueError("MODEL did not accept all pi-H3 LoRA patches")
        elif lora_mode == "residual_branch":
            for i, group in pairs.items():
                clone.set_model_patch_replace(PiResidual(dm.blocks[i], group, strength, mlp_chunk_tokens),
                                              "dit", "double_block", i)
        else:
            raise ValueError(lora_mode)
        return with_precision(clone, precision_mode)


def ram(x, dn, params, r, eta, chunk):
    down, bias, up = (t.to(x) for t in params)
    for part, delta in zip(x.split(chunk), dn.split(chunk)):
        u = F.silu(F.linear(delta, down) + bias[r])
        gamma, beta = (eta * F.linear(u, up).tanh()).chunk(2, -1)
        part.mul_(1 + gamma).add_(beta)
    return x


class LoopExecution:
    """Immutable plan; the closure below owns one forward's recurrent state."""
    def __init__(self, dm, parsed, loops, lora_scale, alpha_mult, xsa, chunk, mode):
        self.dm = dm
        self.c, self.gates, self.weights = parsed
        self.scale, self.alpha, self.chunk = lora_scale, alpha_mult, chunk
        self.xsa = xsa and self.c["enable_gated_xsa"]
        self.fixed = mode == "fixed_gate_no_lora"
        if mode == "core_lora_only":
            loops = 1
        if not 1 <= loops <= self.c["max_loops"]:
            raise ValueError("Loop count outside adapter range")
        a, b = self.c["core_start"], self.c["core_end"]
        self.plan = ([(i, 0) for i in range(a)] +
                     [(i, r) for r in range(loops) for i in range(a, b)] +
                     [(i, 0) for i in range(b, len(dm.blocks))])

    def __call__(self, h, t_emb, mod_segments, layout, transformer_options):
        # Let ComfyUI build its normal RoPE/torus and prefetch queue using the
        # expanded list of real modules. Never register duplicate parameters.
        dm, c = self.dm, self.c
        view = SimpleNamespace(blocks=[dm.blocks[i] for i, _ in self.plan],
                               rope_freqs=dm.rope_freqs, patch_size=dm.patch_size)
        patches = transformer_options.get("patches_replace", {})
        original = patches.get("dit", {})
        start, end = c["core_start"], c["core_end"]
        aud, img = layout.audio_pos.to(h.device), layout.img_pos.to(h.device)
        g = self.gates
        entry = rms = prev = cur = anchor = dn = None

        def step(i, r, args, extra):
            nonlocal entry, rms, prev, cur, anchor, dn
            opts = args["transformer_options"]
            opts["block_index"] = i
            old = original.get(("double_block", i))
            if i < start or i >= end:
                return old(args, extra) if old else extra["original_block"](args)
            if old is not None and not isinstance(old, PiResidual):
                raise ValueError(f"Block {i} already has an incompatible attention/block patch")
            groups = [old.group] if old else []
            w = self.weights[i]
            x, xsa = args["img"], None
            with prefetch.pause_malloc_graph():
                if i == start:
                    if r == 0:
                        entry = x.clone()
                        rms = fp32_rms(entry)
                        x = entry.clone()
                    else:
                        # Keep the difference in FP32 on FP16-only devices.
                        delta = cur.float() - prev.float() if cur.dtype == torch.float16 else cur - prev
                        dn = (delta / fp32_rms(delta).to(delta.dtype)).to(cur.dtype)
                        del delta
                        mix = 0.5 if self.fixed else float(g["reentry_mix_logits"][r].sigmoid())
                        if entry.dtype == torch.float16:
                            blended = torch.lerp(entry.float(), cur.float(), mix)
                            anchor = (blended * (rms / fp32_rms(blended))).clamp_(-65504, 65504).half()
                            del blended
                        else:
                            anchor = entry + mix * (cur - entry)
                            anchor = anchor * (rms / fp32_rms(anchor)).to(entry.dtype)
                        x = anchor.clone()
                if not self.fixed:
                    groups.append((w["core"], float(g["lora_pass_scale"][r]) * self.scale
                                   * c["lora_alpha"] / c["lora_rank"]))
                    if r:
                        groups.append((w["recur"], float(g["recur_pass_scale"][r]) * self.scale
                                       * c["recur_lora_alpha"] / c["recur_lora_rank"]))
                        x = ram(x, dn, w["ram"], r, c["ram_eta"], self.chunk)
                        if aud.numel():
                            x[aud] = ram(x[aud], dn[aud], w["audio_ram"], r, c["ram_eta"], self.chunk)
                if r and self.xsa:
                    gate = torch.tensor(-2.0) if self.fixed else g["xsa_gate_logits"][i-start]
                    xsa = (gate.sigmoid(), img)
            x = run_block(dm.blocks[i], x, t_emb, mod_segments, args["rope_freqs"], opts,
                          self.chunk, groups, xsa)
            if i == end-1:
                with prefetch.pause_malloc_graph():
                    if not r:
                        prev, cur = entry, x
                    else:
                        delta_core = x.float() - anchor.float() if x.dtype == torch.float16 else x - anchor
                        av = 0.15 if self.fixed else (g["loop_out_alpha"][r].tanh() * self.alpha).view(1, -1).to(x)
                        aa = 0.15 if self.fixed else (g["audio_out_alpha"][r].tanh() * self.alpha).to(x)
                        nxt = cur + av * delta_core
                        if aud.numel():
                            nxt[aud] = cur[aud] + aa * delta_core[aud]
                        if x.dtype == torch.float16:
                            nxt = nxt.clamp_(-65504, 65504).half()
                        prev, cur, x = cur, nxt, nxt
                        dn = anchor = None
            return {"img": x}

        replacements = {("double_block", j): partial(step, i, r)
                        for j, (i, r) in enumerate(self.plan)}
        opts = {**transformer_options, "patches_replace": {**patches, "dit": replacements}}
        return h3.MiniMaxH3Model._run_blocks(view, h.clone(), t_emb, mod_segments, layout, opts)


class LoopedH3Patcher:
    @staticmethod
    def apply(model, path, loops=3, lora_scale=1.0, alpha_mult=1.0, enable_gated_xsa=True,
              mlp_chunk_tokens=4096, prioritize_core_vram=True, ablation_mode="full",
              precision_mode="auto", config=None):
        dm = check_model(model.model.diffusion_model)
        sig = inspect.signature(dm._run_blocks)
        if tuple(sig.parameters) != ("h", "t_emb", "mod_segments", "layout", "transformer_options"):
            raise RuntimeError(f"Unsupported MiniMaxH3Model._run_blocks{sig}. Update ComfyUI or this node.")
        if isinstance(path, dict):
            state = path
        else:
            file = Path(path).with_name("looped_h3_config.json")
            if file.exists():
                config = json.loads(file.read_text(encoding="utf-8"))
            state = load_file(path, device="cpu")
        parsed = read_loop(dm, state, config or {})
        execution = LoopExecution(dm, parsed, loops, lora_scale, alpha_mult, enable_gated_xsa,
                                  mlp_chunk_tokens, ablation_mode)
        clone = model.clone()
        clone.add_object_patch("diffusion_model._run_blocks", execution)
        if prioritize_core_vram:
            name = "get_dynamic_vram__units"
            try:
                old = model.get_model_object(name)
            except AttributeError:
                old = None
            c = parsed[0]
            core = list(dm.blocks)[c["core_start"]:c["core_end"]]

            def units():
                first, last = old() if callable(old) else (list(dm.blocks), [])
                return core + [m for m in first if m not in core], [m for m in last if m not in core]

            clone.add_object_patch(name, units)
        return with_precision(clone, precision_mode)
