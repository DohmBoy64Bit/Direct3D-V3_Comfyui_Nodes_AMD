"""Guidance rules for the x0-prediction sampler (Made by @MostAadTech, MIT).

Every rule works per row (one row = one 8^3 SDF patch), so the multiview sampler can apply it chunk by chunk.

cfg : x_u + w (x_c - x_u)                                          (classifier-free guidance, the original rule)
apg : Adaptive Projected Guidance (Sadat et al., ICLR 2025, arXiv 2410.02416), written from the paper's equations.
      The guidance difference is split into the part parallel to the conditional prediction (which mostly
      scales / saturates the SDF and pushes it into the [-1, 1] clamp) and the orthogonal part; the parallel part is
      weighted by apg_eta. Optional rescale of the per-patch difference norm to apg_norm_threshold.
fdg : Frequency-decoupled guidance (Sadat et al., arXiv 2506.19713), written from the paper's idea: the difference
      is split into a low-pass part (3x3x3 box filter inside each patch) and the high-frequency rest; the low part is
      guided with the normal scale and the high part with fdg_high_scale, so fine relief gets more guidance than
      the overall shape.
"""
import torch
import torch.nn.functional as F

MODES = ("cfg", "apg", "fdg")


def _lowpass(x, patch_size):
    p = patch_size
    if x.shape[1] != p ** 3:
        raise ValueError("fdg guidance expects one SDF channel per voxel.")
    v = x.float().view(-1, 1, p, p, p)
    low = F.avg_pool3d(v, 3, stride=1, padding=1, count_include_pad=False)
    return low.view(x.shape)


def combine(x_cond, x_uncond, scale, *, mode="cfg", patch_size=8, apg_eta=0.0, apg_norm_threshold=0.0,
            fdg_high_scale=6.0):
    """Guided x0 prediction. scale is the CFG weight for this step (1.0 = no guidance)."""
    if mode == "cfg" or scale == 1.0:
        return x_uncond + scale * (x_cond - x_uncond)
    out_dtype = x_cond.dtype
    c = x_cond.float()
    diff = c - x_uncond.float()
    if mode == "apg":
        if apg_norm_threshold > 0:
            norm = diff.norm(dim=1, keepdim=True)
            diff = diff * (apg_norm_threshold / norm.clamp_min(1e-8)).clamp(max=1.0)
        unit = c / c.norm(dim=1, keepdim=True).clamp_min(1e-8)
        parallel = (diff * unit).sum(1, keepdim=True) * unit
        update = (diff - parallel) + apg_eta * parallel
        return (c + (scale - 1.0) * update).to(out_dtype)
    if mode == "fdg":
        low = _lowpass(diff, patch_size)
        high = diff - low
        return (c + (scale - 1.0) * low + (fdg_high_scale - 1.0) * high).to(out_dtype)
    raise ValueError(f"Unknown guidance_mode {mode!r}; use one of {MODES}.")


def step_scale(t, steps_index, steps, guidance_scale, cfg_interval, cfg_skip_last_steps=0):
    """Python float CFG weight for this step: guidance_scale inside the interval, else 1.0 (uncond not needed)."""
    low, high = cfg_interval
    t = float(t)
    inside = (t < high) and (low == 0 or t > low)
    if cfg_skip_last_steps > 0 and steps_index >= steps - cfg_skip_last_steps:
        inside = False
    return float(guidance_scale) if inside else 1.0
