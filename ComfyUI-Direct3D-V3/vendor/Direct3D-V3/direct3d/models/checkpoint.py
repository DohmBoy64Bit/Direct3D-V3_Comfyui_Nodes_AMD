import torch
from safetensors import safe_open

from .sparse_dit import SparseDiT
from .stream_weights import StreamedBlocks


W8G32 = "direct3d-v3-w8g32"


def dequantize_w8g32(q, s, dtype, device=None):
    """INT8 weights with one FP32 scale per 32 inputs (accel/compress_models.py, by @MostAadTech) -> dtype."""
    if device is not None:
        q, s = q.to(device), s.to(device)
    out_f, in_f = q.shape
    w = q.float().view(out_f, in_f // 32, 32) * s.float().view(out_f, in_f // 32, 1)
    return w.view(out_f, in_f).to(dtype)


def load_denoiser(path, config, dtype, *, allow_wrapped=False, device=None, stream_blocks=False):
    with torch.device("meta"):
        model = SparseDiT(**config)
    if stream_blocks and (device is None or torch.device(device).type != "cuda"):
        raise ValueError("Denoiser block streaming requires a CUDA target.")
    weights = StreamedBlocks(model.blocks, dtype, device) if stream_blocks else None
    keys = model.state_dict().keys()
    backend = {"backend": "pread"} if device is not None else {}
    with safe_open(path, framework="pt", device="cpu", **backend) as archive:
        compressed = (archive.metadata() or {}).get("format") == W8G32
        raw = set(archive.keys())
        names = {k[:-3] for k in raw if k.endswith(".q8")} | {k for k in raw if not k.endswith((".q8", ".s"))}             if compressed else raw
        prefix = ""
        if names != keys:
            prefixes = ("", "model.", "model.model.") if allow_wrapped else ()
            for candidate in prefixes:
                if all(candidate + key in names for key in keys):
                    prefix = candidate
                    break
            else:
                raise ValueError(f"Checkpoint {path} does not match the configured SparseDiT parameters.")
        tensors = {}
        for key in keys:
            if compressed and prefix + key + ".q8" in raw:
                tensor = dequantize_w8g32(archive.get_tensor(prefix + key + ".q8"),
                                          archive.get_tensor(prefix + key + ".s"), dtype, device)
            else:
                tensor = archive.get_tensor(prefix + key).to(dtype=dtype)
            if weights is not None and key.startswith("blocks."):
                _, layer, name = key.split(".", 2)
                tensors[key] = weights.store(int(layer), name, tensor)
            else:
                tensors[key] = tensor.to(device) if device is not None else tensor
            del tensor
    model.load_state_dict(tensors, assign=True, strict=True)
    model.streamed_blocks = weights
    return model.eval()
