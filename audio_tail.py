"""ComfyUI adaptation of ModelsLab's Looped-H3 v2.1 Clean Audio Tail integration.

Modified from ModelsLab/MiniMax-H3-Looped (Apache 2.0) to add Modality-Split int8/fp8
KV quantization, proxy/CPU KV modes, FP32 carry unscaling, and variable-step AB2.
"""
import logging
import time
from functools import partial

import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.model_management as mm
import comfy.model_prefetch as prefetch
from comfy.ldm.minimax import model as h3

from .adapter_core import check_model, run_block
from .math_utils import (GIB, dequantize_kv_tensor, detect_hardware_profile,
                         full_precision_mm_context, quantize_kv_tensor, shift_sigma,
                         unpack_stage1_audio_latent, variable_ab2_step)

KV_MODES = ["auto", "gpu_bf16", "gpu_int8", "gpu_fp8", "proxy_gpu_int8",
            "proxy_gpu_fp8", "cpu_int8", "cpu_fp8", "proxy_recompute", "full_recompute"]


def stream(latent, index):
    x = latent["samples"]
    return x.unbind()[index] if x.is_nested else x


def start_audio(video, latent, mode, seed, u_start):
    if mode == "carry_step1":
        if latent is None:
            raise ValueError("carry_step1 requires the first sampler's output at u=3/7")
        x = stream(latent, 1)
        if x.ndim != 4 or tuple(x.shape[:3]) != (1, 32, 2):
            raise ValueError("Expected H3 audio [1,32,2,T] or an AV latent")
        return unpack_stage1_audio_latent(x, u_start), u_start
    if mode != "v2a_fresh":
        raise ValueError(mode)
    n = round(sum(h3._video_t_spans(video.shape[2])))
    return torch.randn((1, 32, 2, n), generator=torch.Generator("cpu").manual_seed(seed),
                       device="cpu", dtype=torch.float32), 1.0


def proxy_shape(height, width, edge):
    ratio = min(1., edge / min(height, width))
    return tuple(max(32, round(s * ratio / 32) * 32) for s in (height, width))


def choose_mode(mode, profile, dm, layout, dtype, proxy_tokens=None):
    if mode not in KV_MODES:
        raise ValueError(mode)
    missing = mode.startswith("proxy_") and proxy_tokens is None
    if missing:
        logging.warning("H3 Tail: connect video_images and video_vae for proxy modes. Selecting full-resolution fallback.")
    elif mode != "auto":
        return mode
    attn = dm.blocks[0].attn
    row = 2 * len(dm.blocks) * attn.heads * attn.head_dim
    size = torch.empty((), dtype=dtype).element_size()
    video = sum(b-a for a, b, k in layout.segments if k == "video")
    protected = layout.seq_len - layout.audio_pos.numel() - video
    overhead = row * (protected * size + 4)
    gpu, ram = profile["free_vram"], profile["free_ram"]
    work = max(3 * GIB, layout.seq_len * dm.hidden_size * size * 16)
    if not missing and layout.seq_len * row * size + work <= gpu:
        return "gpu_bf16"
    if video * row + overhead + work <= gpu:
        return "gpu_int8"
    if proxy_tokens is not None and proxy_tokens * row + overhead <= min(gpu * 0.55, gpu - 3*GIB):
        return "proxy_gpu_int8"
    if ram >= max(35 * GIB, video * row + overhead + 4 * GIB):
        return "cpu_int8"
    return "full_recompute" if proxy_tokens is None else "proxy_recompute"


def make_proxy(images, vae, size, meta):
    frames = F.interpolate(images[..., :3].movedim(-1, 1).float(), size=size,
                           mode="bilinear", align_corners=False, antialias=True)
    video = vae.encode(frames.movedim(1, -1).contiguous())
    # Keyframes share the target grid. Independent reference grids stay intact.
    if meta.get("minimax_keyframes"):
        guides = []
        for key in meta["minimax_keyframes"]:
            item = key.copy()
            z = item.get("latent")
            if z is not None:
                item["latent"] = F.interpolate(z.float(), size=(z.shape[2], *video.shape[-2:]),
                                               mode="trilinear", align_corners=False).to(z.dtype)
            guides.append(item)
        meta["minimax_keyframes"] = guides
    return video


class StagePair:
    """Two reusable GPU slots. Fence host reuse and device reuse independently."""
    def __init__(self, device):
        self.device = device
        self.transfer = torch.cuda.Stream(device=device)
        self.slots = [None, None]

    def enqueue(self, index, source):
        slot = self.slots[index % 2]
        if slot is None:
            host = None
            if not mm.DISABLE_PINNED_MEMORY:
                try:
                    host = [torch.empty_like(x, pin_memory=True) for x in source]
                except RuntimeError:
                    logging.warning("H3 Tail: pinned staging unavailable, using pageable memory")
            with torch.cuda.stream(self.transfer):
                gpu = [torch.empty_like(x, device=self.device) for x in source]
            slot = (host, gpu, torch.cuda.Event(), torch.cuda.Event())
            self.slots[index % 2] = slot
        host, gpu, ready, used = slot
        if host is not None:
            ready.synchronize()
            for a, b in zip(host, source):
                a.copy_(b)
            source = host
        with torch.cuda.stream(self.transfer):
            self.transfer.wait_event(used)
            for a, b in zip(gpu, source):
                a.copy_(b, non_blocking=True)
            ready.record(self.transfer)

    def fetch(self, i):
        _, gpu, ready, _ = self.slots[i % 2]
        torch.cuda.current_stream(self.device).wait_event(ready)
        return gpu

    def release(self, i):
        self.slots[i % 2][3].record(torch.cuda.current_stream(self.device))

    def close(self):
        self.transfer.synchronize()
        torch.cuda.current_stream(self.device).synchronize()
        self.slots.clear()


class SplitKV:
    def __init__(self, layout, mode, device, fp8=False):
        self.layers = []
        self.quant = ("native" if mode == "gpu_bf16" else
                      "fp8" if mode.endswith("fp8") and fp8 else "int8")
        self.cpu = mode.startswith("cpu_")
        self.stager = StagePair(device) if self.cpu and device.type == "cuda" else None
        self.video = next(slice(a, b) for a, b, k in layout.segments if k == "video")
        self.keep = torch.cat([torch.arange(a, b) for a, b, k in layout.segments
                               if k in ("text", "cond", "ref_img")]).to(device)

    def save(self, k, v):
        layer = []
        for x in (k, v):
            protected = x.index_select(2, self.keep)
            video = x[:, :, self.video]
            if self.quant == "native":
                buf = torch.empty(x.shape, device=x.device, dtype=x.dtype)
                n = self.keep.numel()
                buf[:, :, :n].copy_(protected)
                buf[:, :, n:n+video.shape[2]].copy_(video)
                layer.append(buf)
            else:
                q, scale = quantize_kv_tensor(video, self.quant)
                if q.dtype == torch.int8:
                    self.quant = "int8"
                layer.extend((protected, q, scale))
        self.layers.append([x.cpu() for x in layer] if self.cpu else layer)
        return k, v

    def start(self):
        if self.stager:
            self.stager.enqueue(0, self.layers[0])

    def restore(self, i, k, v):
        layer = self.layers[i]
        if self.quant == "native":
            for buf, x in zip(layer, (k, v)):
                buf[:, :, -x.shape[2]:].copy_(x)
            return layer
        if self.stager:
            layer = self.stager.fetch(i)
            if i + 1 < len(self.layers):
                self.stager.enqueue(i+1, self.layers[i+1])
        result = []
        for j, x in zip((0, 3), (k, v)):
            keep, video, scale = layer[j:j+3]
            n = keep.shape[2]
            end = n + video.shape[2]
            buf = x.new_empty((1, x.shape[1], end+x.shape[2], x.shape[3]))
            buf[:, :, :n].copy_(keep)
            for src, dst in zip(video.split(2048, 2), buf[:, :, n:end].split(2048, 2)):
                dst.copy_(dequantize_kv_tensor(src, scale, x.dtype, x.device))
            buf[:, :, end:].copy_(x)
            result.append(buf)
        if self.stager:
            self.stager.release(i)
        return result

    def close(self):
        if self.stager:
            self.stager.close()
        self.layers.clear()


def mod_rows(layout, tags, audio_only):
    # Time embedding row 0 is clean (t=1), row 1 is target audio (t=1-sigma).
    rows, offset = [], 0
    for a, b, kind in layout.segments:
        tag = h3.SEG_TAG[kind]
        if audio_only and tag != 2:
            continue
        end = offset + b - a
        if kind == "text" and tags is not None:
            rows.extend(h3._tag_runs(offset, end, 0, tags))
        else:
            rows.append((offset, end, tag + (3 if kind == "audio" else 0)))
        if kind == "audio":
            target = (offset, end, 1)
        offset = end
    return rows, target


def predict(dm, video, audio, context, payload, sigma, sigma_next, options, rope, cache, audio_only, chunk):
    layout = payload["layout"]
    device = video.device
    if audio_only:
        rows = h3.pack_audio(audio.float())
        cond = dm._cond_audio_rows(payload, device)
        if cond is not None:
            rows = torch.cat((cond, rows))
        h = dm.audio_patch_proj(rows).to(context.dtype)
        cache.start()
    else:
        h = dm._embed_and_pack(video, audio, context, layout, payload, options)
    emb = dm._time_embedding([1., 1.-sigma], device, context.dtype)
    segments, target = mod_rows(layout, payload.get("text_token_tags"), audio_only)
    queue = prefetch.make_prefetch_queue(list(dm.blocks), device, options)
    try:
        for i, block in enumerate(dm.blocks):
            mm.throw_exception_if_processing_interrupted()
            prefetch.prefetch_queue_pop(queue, device, block, malloc_scope="block")
            options["block_index"] = i
            kv = None if cache is None else partial(cache.restore, i) if audio_only else cache.save
            h = run_block(block, h, emb, segments, rope, options, chunk, kv=kv)
    finally:
        if queue is not None:
            # On cancellation don't prefetch a block that won't execute.
            queue[1:] = [None]
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
    head = dm.final_layer
    shift, scale = head.adaln_proj(emb)
    out = head._modulate(h, shift, scale, target)
    if head.pdd_steps == 1:
        pred = head.audio_out(out)
    else:
        # H3 PDD heads share a base-time grid. Select intervals on the audio clock.
        n = head.pdd_steps
        grid = h3.pdd_grid(n, dm.sigma_shift_audio)
        first, last = [min(range(n+1), key=lambda j: abs(grid[j]-s)) for s in (sigma, sigma_next)]
        first = min(n-1, first)
        pred = h3._pdd_head(head.audio_out, out, grid, first, max(first+1, last))
    return h3.unpack_audio(pred).float()


def integrate(dm, video, audio, context, payload, options, sigmas, mode, solver,
              chunk, profile, mark, trace=None):
    device = video.device
    layout = payload["layout"]
    options = {**options, "minimax_h3_layout": layout}
    rope = h3.rope_rotation_table(dm.rope_freqs(layout.position_ids, device), context.dtype)
    audio_rope = rope.index_select(1, layout.audio_pos.to(device))
    cache = None if mode.endswith("recompute") else SplitKV(layout, mode, device, profile["fp8"])
    previous = dt_prev = None
    try:
        for i, (cur, nxt) in enumerate(zip(sigmas, sigmas[1:])):
            only = i > 0 and cache is not None
            velocity = predict(dm, video, audio, context, payload, cur, nxt, options,
                               audio_rope if only else rope, cache, only, chunk)
            dt = cur - nxt
            audio = variable_ab2_step(audio, velocity, previous, dt, dt_prev)
            if solver == "ab2_variable":
                previous, dt_prev = velocity, dt
            if trace is not None:
                trace.append(audio.clone())
            if i == 0:
                mark()
        return audio, cache.quant if cache else "none"
    finally:
        if cache is not None:
            cache.close()
            del cache


class Timer:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.stamps = []
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(device)
        self.mark()

    def mark(self):
        if self.cuda:
            stamp = torch.cuda.Event(enable_timing=True)
            stamp.record(torch.cuda.current_stream(self.device))
        else:
            stamp = time.perf_counter()
        self.stamps.append(stamp)

    def report(self):
        self.mark()
        if self.cuda:
            self.stamps[-1].synchronize()
        def seconds(a, b):
            x, y = self.stamps[a], self.stamps[b]
            return x.elapsed_time(y) / 1000 if self.cuda else y-x
        peak = torch.cuda.max_memory_allocated(self.device) / 2**20 if self.cuda else 0
        return (f"pass0_s={seconds(1, 2):.5f} audio_steps_s={seconds(2, 3):.5f} "
                f"total_s={seconds(0, 3):.5f} peak_vram_mb={peak:.2f}")


def estimate_kv_vram(mode, dm, layout, dtype, proxy_tokens=None):
    if mode.startswith("cpu_") or mode.endswith("_recompute"):
        return 0
    attn = dm.blocks[0].attn
    row = 2 * len(dm.blocks) * attn.heads * attn.head_dim
    size = torch.empty((), dtype=dtype).element_size()
    video = sum(b - a for a, b, k in layout.segments if k == "video")
    protected = layout.seq_len - layout.audio_pos.numel() - video
    if mode == "gpu_bf16":
        return layout.seq_len * row * size
    vid_toks = proxy_tokens if (mode.startswith("proxy_") and proxy_tokens is not None) else video
    return vid_toks * row + row * (protected * size + 4)


@torch.no_grad()
def clean_audio_tail(model, positive, video_latent, audio_latent_step1=None,
                     start_mode="carry_step1", steps=12, seed=0, kv_mode="auto",
                     solver="euler", proxy_short_edge=0, video_images=None,
                     video_vae=None, mlp_chunk_tokens=4096, u_start=3/7,
                     precision_mode="auto"):
    base = model.model
    dm = check_model(base.diffusion_model)
    if len(positive) != 1:
        raise ValueError("Connect one H3 positive conditioning entry")
    device = torch.device(model.load_device)
    timer = Timer(device)
    video = stream(video_latent, 0)
    if video.ndim != 5 or tuple(video.shape[:2]) != (1, 24):
        raise ValueError("Expected H3 video [1,24,T,H,W] or an AV latent")
    audio, u_start = start_audio(video, audio_latent_step1, start_mode, seed, u_start)
    sigmas = [shift_sigma(u_start * (steps-i) / steps, 3.) for i in range(steps+1)]
    cross, metadata = positive[0]
    meta = dict(metadata)
    nested = meta.get("minimax_h3")
    if isinstance(nested, dict):
        for key, value in nested.items():
            key = "token_tags" if key == "text_token_tags" else key
            meta.setdefault(key if key.startswith("minimax_") else "minimax_" + key, value)
    if "text_token_tags" in meta:
        meta.setdefault("minimax_token_tags", meta["text_token_tags"])
    video = comfy.ldm.common_dit.pad_to_patch_size(video, dm.patch_size)
    layout = h3.PackedLayout(cross.shape[1], *video.shape[2:], audio.shape[-1],
                             keyframes=meta.get("minimax_keyframes"), refs=meta.get("minimax_refs"))
    dtype_inf = base.get_dtype_inference()
    # PyTorch 2.14+ QuantizedTensor offload inside ComfyUI's unpatch_model fails if
    # inference_mode is active (Cannot set version_counter for inference tensor).
    with torch.inference_mode(False), torch.no_grad():
        if kv_mode == "auto":
            mm.load_models_gpu([model], memory_required=3 * GIB)
        profile = detect_hardware_profile(device)
        if device.type == "cuda":
            profile["free_vram"] = mm.get_free_memory(device)
        proxy_tokens = None
        if video_images is not None and video_vae is not None:
            edge = proxy_short_edge or profile["proxy_short_edge"]
            size = proxy_shape(*video_images.shape[1:3], edge)
            proxy_tokens = video.shape[2] * (size[0] // 32) * (size[1] // 32)
        mode = choose_mode(kv_mode, profile, dm, layout, dtype_inf, proxy_tokens)
        kv_need = estimate_kv_vram(mode, dm, layout, dtype_inf, proxy_tokens)
        mem_req = max(3 * GIB, kv_need + 2 * GIB)
        if mode.startswith("proxy_"):
            video = make_proxy(video_images, video_vae, size, meta)
        mm.load_models_gpu([model], memory_required=mem_req)
    video, audio = video.to(device), audio.to(device)
    options = dict(model.model_options.get("transformer_options", {}))
    options["prefetch_dynamic_vbars"] = model.is_dynamic()
    meta.update(cross_attn=cross, device=device, seed=seed, latent_shapes=[video.shape, audio.shape])
    with full_precision_mm_context(dm, precision_mode == "w8a16"):
        # Use the installed implementation for token refiner, tags, augmentation,
        # keyframes, reference modalities, and the precise packed position grid.
        conds = base.extra_conds(**meta)
        context = conds["c_crossattn"].cond
        payload = conds["minimax_payload"].cond
        timer.mark()
        out, quant = integrate(dm, video, audio, context, payload, options, sigmas,
                               mode, solver, mlp_chunk_tokens, profile, timer.mark)
    info = f"mode={mode} quant={quant} steps={steps} solver={solver} {timer.report()}"
    logging.info("H3 Tail: %s", info)
    return {"samples": out.to(mm.intermediate_device()), "type": "audio"}, info
