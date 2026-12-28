"""Portable arithmetic for H3. Keep reductions, schedules and integrators in FP32."""
import ctypes
import os
from contextlib import contextmanager

import torch

U_PIH3_4STEP = (1.0, 5.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0, 0.0)
GIB = 1 << 30


def shift_sigma(u: float, shift: float) -> float:
    u, s = torch.tensor((u, shift), dtype=torch.float32, device="cpu")
    return float((s * u) / (1.0 + (s - 1.0) * u))


def unpack_stage1_audio_latent(audio_latent, u_start=3.0 / 7.0, shift_a=3.0):
    return audio_latent.float() * (1.0 - shift_sigma(u_start, shift_a))


def variable_ab2_step(x, f_cur, f_prev, dt_cur, dt_prev):
    f = f_cur.float()
    if f_prev is not None:
        ratio = dt_cur / (2.0 * dt_prev)
        f = (1.0 + ratio) * f - ratio * f_prev.float()
    return x.float() + dt_cur * f


def fp32_rms(x, eps=1e-6):
    # Upcast before squaring, including for values above sqrt(65504).
    x = x.float()
    return x.square().sum(-1, keepdim=True).div_(x.shape[-1]).add_(eps).sqrt_()


def apply_video_only_gated_xsa(out_shd, v_shd, gate, img_pos):
    out = out_shd.clone()
    gate = torch.as_tensor(gate, device=out.device, dtype=torch.float32)
    for ix in img_pos.to(out.device).split(2048):
        o, v = out_shd[ix].float(), v_shd[ix].float()
        coeff = (o * v).sum(-1, True) / v.square().sum(-1, True).clamp_min_(1e-6)
        corrected = o - (coeff * gate) * v
        if out.dtype == torch.float16:
            corrected.clamp_(-65504, 65504)
        out[ix] = corrected.to(out.dtype)
    return out


def _fp8(device):
    return (device.type == "cuda" and hasattr(torch, "float8_e4m3fn")
            and torch.cuda.get_device_capability(device) >= (8, 9))


def quantize_kv_tensor(t_bhsd, quant="int8"):
    if quant == "native":
        return t_bhsd, None
    if quant not in ("int8", "fp8"):
        raise ValueError(f"Unknown KV format {quant}")
    fp8 = quant == "fp8" and _fp8(t_bhsd.device)
    limit = 448 if fp8 else 127
    peak = torch.maximum(t_bhsd.amax((0, 2), True), -t_bhsd.amin((0, 2), True))
    scale = peak.float().div_(limit).clamp_min_(1e-8)
    dtype = torch.float8_e4m3fn if fp8 else torch.int8
    # The scale covers the entire sequence. Only temporary FP32 work is tiled.
    q = torch.empty(t_bhsd.shape, dtype=dtype, device=t_bhsd.device)
    try:
        for src, dst in zip(t_bhsd.split(2048, 2), q.split(2048, 2)):
            values = (src.float() / scale).clamp_(-limit, limit)
            dst.copy_(values if fp8 else values.round_())
    except torch.OutOfMemoryError:
        raise
    except (RuntimeError, NotImplementedError):
        if not fp8:
            raise
        del q
        return quantize_kv_tensor(t_bhsd, "int8")
    return q, scale


def dequantize_kv_tensor(q_tensor, scale, out_dtype, device=None):
    if scale is None:
        return q_tensor.to(device=device, dtype=out_dtype)
    x = q_tensor.to(device=device, dtype=torch.float32, non_blocking=True)
    return x.mul_(scale.to(x.device, non_blocking=True)).to(out_dtype)


def _free_ram():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total", ctypes.c_uint64), ("avail", ctypes.c_uint64),
                        ("rest", ctypes.c_uint64 * 5)]
        status = Status()
        status.length = ctypes.sizeof(status)
        return status.avail if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else 0
    try:
        with open("/proc/meminfo", encoding="ascii") as info:
            free = next(int(line.split()[1]) * 1024 for line in info if line.startswith("MemAvailable:"))
        # Hosted notebooks can report the entire machine's memory.
        for root, limit, used in (("/sys/fs/cgroup/", "memory.max", "memory.current"),
                                  ("/sys/fs/cgroup/memory/", "memory.limit_in_bytes", "memory.usage_in_bytes")):
            try:
                with open(root + limit) as a, open(root + used) as b:
                    free = min(free, max(0, int(a.read()) - int(b.read())))
            except (OSError, ValueError):
                continue
        return free
    except (OSError, StopIteration):
        return 0


def detect_hardware_profile(device):
    device = torch.device(device)
    free = 0
    cc = (0, 0)
    if device.type == "cuda":
        free = torch.cuda.mem_get_info(device)[0]
        cc = torch.cuda.get_device_capability(device)
    return dict(free_vram=free, free_ram=_free_ram(), capability=cc,
                bf16=cc >= (8, 0), fp8=_fp8(device), quant="int8",
                proxy_short_edge=384 if free >= 18 * GIB else 256 if free >= 10 * GIB else 192)


@contextmanager
def full_precision_mm_context(module, enabled):
    previous = []
    try:
        if enabled:
            for layer in module.modules():
                if hasattr(layer, "_full_precision_mm"):
                    previous.append((layer, layer._full_precision_mm))
                    layer._full_precision_mm = True
        yield
    finally:
        for layer, value in previous:
            layer._full_precision_mm = value


def apply_qk_norm_and_rope(attn, q_shd, k_shd, rope_freqs, device):
    if torch.device(device).type == "cuda" and rope_freqs is not None:
        import comfy.quant_ops
        import comfy.model_management as mm
        kernel = getattr(getattr(comfy.quant_ops, "ck", None), "rms_rope_split_half_", None)
        if kernel is not None:
            kernel(q_shd[None], k_shd[None], rope_freqs,
                   mm.cast_to(attn.q_norm.weight, device=device),
                   mm.cast_to(attn.k_norm.weight, device=device),
                   epsilon=attn.q_norm.eps, rot_dim=2 * rope_freqs.shape[-3])
            return q_shd, k_shd

    def rotate(x):
        if rope_freqs is None:
            return x
        r = rope_freqs[0].float()
        d = r.shape[-3]
        a, b = x[..., :d].float(), x[..., d:2*d].float()
        return torch.cat((a*r[..., 0, 0] + b*r[..., 0, 1],
                          a*r[..., 1, 0] + b*r[..., 1, 1], x[..., 2*d:]), -1).to(x.dtype)

    return rotate(attn.q_norm(q_shd)), rotate(attn.k_norm(k_shd))
