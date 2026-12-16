"""Lossless CPU weight backing and one reusable CUDA staging buffer."""
from functools import partial

import torch
from torch.func import functional_call


class StreamedBlocks:
    def __init__(self, blocks, dtype, device):
        self.layouts = []
        self.host = []
        self.bound = []
        alignment = 256 // torch.empty((), dtype=dtype).element_size()
        for block in blocks:
            size = 0
            layout = {}
            if tuple(block.named_buffers()):
                raise ValueError("Block streaming requires a parameter-only block.")
            for name, param in block.named_parameters():
                start = (size + alignment - 1) // alignment * alignment
                size = start + param.numel()
                layout[name] = (slice(start, size), param.shape)
            self.layouts.append(layout)
            self.host.append(torch.empty(size, dtype=dtype, device="cpu"))
        self.staging = torch.empty(max(map(torch.numel, self.host)), dtype=dtype, device=device)
        self.host_bytes = sum(x.numel() * x.element_size() for x in self.host)
        for layout in self.layouts:
            self.bound.append({name: self.staging[part].view(shape) for name, (part, shape) in layout.items()})

    def store(self, layer, name, tensor):
        part, shape = self.layouts[layer][name]
        target = self.host[layer][part].view(shape)
        target.copy_(tensor)
        return target

    def bind(self, layer, block):
        if torch.is_grad_enabled() or block.training:
            raise RuntimeError("Streamed blocks support inference only.")
        host = self.host[layer]
        # The same stream consumes and overwrites the staging buffer in order.
        self.staging[:host.numel()].copy_(host)
        def run(*args, **kwargs):
            return functional_call(block, self.bound[layer], args, kwargs, strict=True)

        return run
