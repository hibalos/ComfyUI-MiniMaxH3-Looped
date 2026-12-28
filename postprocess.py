"""THWC adaptation of ModelsLab's Looped-H3 v2.1 temporal HF stabilizer."""
import torch
import torch.nn.functional as F


def blur(x, radius):
    return F.avg_pool2d(F.pad(x, (radius,) * 4, mode="replicate"), 2 * radius + 1, stride=1)


def stabilize_window(rgb, indices, radius, sigma_motion, max_delta, strength):
    low = blur(blur(rgb, 1), 1)
    high = rgb - low
    guide = blur(low, 2)
    center = high[indices]
    base = guide[indices]
    total = center.clone()
    weight = torch.ones_like(center[:, :1])
    for shift in range(-radius, radius+1):
        if not shift:
            continue
        near = (indices + shift).clamp(0, len(rgb)-1)
        motion = (guide[near] - base).square().mean(1, keepdim=True)
        detail = high[near]
        err = (detail - center).abs().amax(1, keepdim=True)
        decay = 1.0 if abs(shift) == 1 else 0.7
        w = decay * torch.exp(motion * (-0.5 / sigma_motion**2))
        w.mul_(torch.exp(err.square() * (-0.5 / (2*max_delta)**2)))
        total.addcmul_(detail, w)
        weight.add_(w)
    change = (total / weight - center).clamp(-max_delta, max_delta)
    return (rgb[indices] + strength * change).clamp_(0, 1)


@torch.no_grad()
def temporal_hf_grain_stabilize_chunked(images, radius=2, sigma_motion=0.025,
                                        max_delta=0.026, strength=0.85, chunk_frames=48):
    if len(images) < 3 or min(radius, strength, max_delta) <= 0:
        return images
    # Limit each RGB working tensor to roughly 64 MiB at high resolution.
    per_frame = images.shape[1] * images.shape[2] * images.shape[3] * 4
    chunk_frames = max(1, min(chunk_frames, (64 << 20) // per_frame))
    result = torch.empty_like(images)
    for i in range(0, len(images), chunk_frames):
        end = min(len(images), i + chunk_frames)
        start = max(0, i - radius)
        rgb = images[start:end+radius].movedim(-1, 1).float()
        idx = torch.arange(i-start, end-start, device=images.device)
        result[i:end] = stabilize_window(rgb, idx, radius, sigma_motion, max_delta, strength).movedim(1, -1)
    return result
