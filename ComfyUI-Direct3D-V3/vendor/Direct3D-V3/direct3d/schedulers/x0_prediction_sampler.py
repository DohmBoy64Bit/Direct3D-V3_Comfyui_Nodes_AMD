import os
import torch
from tqdm.auto import tqdm

from .guidance import combine, step_scale


@torch.inference_mode()
def sample_x0(
    model,
    latents_index,
    cond: torch.Tensor,
    generator,
    *,
    patch_size,
    steps,
    guidance_scale,
    cfg_interval,
    resolution: int | None = None,
    clamp_range: tuple[float, float] = (-1.0, 1.0),
    on_sampling_step=None,
    project_unconditional_bias=False,
    guidance_mode="cfg",
    apg_eta=0.0,
    apg_norm_threshold=0.0,
    fdg_high_scale=6.0,
    cfg_skip_last_steps=0,
):
    clamp_min, clamp_max = clamp_range
    if not clamp_min <= clamp_max:
        raise ValueError("clamp_range requires a lower bound less than or equal to its upper bound.")
    device = latents_index.device
    # The entry script passes a float32 image into sample() inside CUDA autocast.
    latents = torch.randn(
        (len(latents_index), patch_size**3 * model.out_channels),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    layout = [slice(0, len(latents_index))]
    uncond = torch.zeros_like(cond) if guidance_scale > 1 else None
    # Outside the CFG interval the guided output equals x_cond, so the unconditional forward is skipped
    # (Made by @MostAadTech). DIRECT3D_V3_LEGACY_UNCOND=1 restores the original always-run behaviour.
    legacy_uncond = os.environ.get("DIRECT3D_V3_LEGACY_UNCOND") == "1"
    guide = dict(mode=guidance_mode, patch_size=patch_size, apg_eta=apg_eta,
                 apg_norm_threshold=apg_norm_threshold, fdg_high_scale=fdg_high_scale)
    timesteps = torch.linspace(0.0, 1.0, steps + 1, device=device)
    times = timesteps.tolist()
    desc = "Diffusion sampling"
    if resolution is not None:
        desc += f" resolution={resolution}"
    for i in tqdm(range(steps), desc=f"{desc} shape={tuple(latents.shape)}"):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        timestep = t.reshape(1).to(latents.dtype)
        scale = step_scale(times[i], i, steps, guidance_scale, cfg_interval, cfg_skip_last_steps)
        x_cond = model(latents, latents_index, layout, timestep, cond)
        if uncond is not None and (scale != 1.0 or legacy_uncond):
            if project_unconditional_bias:
                x_uncond = model(latents, latents_index, layout, timestep, uncond, null_context=True)
            else:
                x_uncond = model(latents, latents_index, layout, timestep, uncond)
            output = combine(x_cond, x_uncond, scale, **guide)
            del x_uncond
        else:
            output = x_cond
        del x_cond
        output = output.clamp(clamp_min, clamp_max)
        if os.environ.get("DIRECT3D_V3_SAMPLER") == "euler":
            # Deterministic Euler / DDIM-style step (no fresh noise), kept in FP32. Experimental option.
            latents = latents.float()
            latents = latents + (t_next - t) * (output.float() - latents) / (1 - t).clamp_min(1e-5)
            del output
            if on_sampling_step is not None:
                on_sampling_step(resolution, i + 1, steps)
            continue
        noise = torch.randn(output.shape, device=device, dtype=output.dtype, generator=generator)
        latents = output * t_next + (1 - t_next) * noise
        del output, noise
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents
