from itertools import product
import os

import torch

try:  # Upstream CUDA extension. Absent/unusable on ROCm; a pure-PyTorch path below replaces it.
    import cudavoxelize
except Exception:  # pragma: no cover - depends on the platform/build
    cudavoxelize = None

try:  # SM120-only CUDA extension used by the sparse backend.
    from . import _d3patch_sm120
except Exception:  # pragma: no cover - depends on the platform/build
    _d3patch_sm120 = None


def _cross_basis(e):
    """e x x, e x y, e x z for each edge vector e [K, 3] -> [K, 3, 3]."""
    z = torch.zeros_like(e[:, 0])
    return torch.stack(
        [
            torch.stack([z, e[:, 2], -e[:, 1]], -1),
            torch.stack([-e[:, 2], z, e[:, 0]], -1),
            torch.stack([e[:, 1], -e[:, 0], z], -1),
        ],
        dim=1,
    )


def _triangles_hit_patches(triangles, patch_coords, dim, patch):
    """SAT test (same 13 axes as the upstream CUDA kernel) between triangles [K,3,3] and
    patch boxes [K,3] (grid indices). Triangles are in the half-scaled [-0.5, 0.5] frame."""
    denom = float(dim - 1)
    # Patch box approximates the voxel set that mark_patches() marks for a cell (includes the +1 voxel band).
    half = (patch * 0.5 + 1.0) / denom
    center = ((patch_coords.float() + 0.5) * patch - 1.0) / denom - 0.5
    tv = triangles - center[:, None, :]
    v0, v1, v2 = tv[:, 0], tv[:, 1], tv[:, 2]
    e0, e1, e2 = v1 - v0, v2 - v1, v0 - v2
    normal = torch.cross(e0, e1, dim=-1)
    basis = torch.eye(3, device=triangles.device, dtype=triangles.dtype).expand(len(tv), 3, 3)
    axes = torch.cat(
        [basis, normal[:, None, :], _cross_basis(e0), _cross_basis(e1), _cross_basis(e2)], dim=1
    )  # [K, 13, 3]
    proj = torch.einsum("kvi,kai->kav", tv, axes)
    pmin = proj.amin(dim=-1)
    pmax = proj.amax(dim=-1)
    radius = half * axes.abs().sum(dim=-1)
    zero_axis = (axes == 0).all(dim=-1)
    overlap = zero_axis | ((pmax >= -radius) & (pmin <= radius))
    return overlap.all(dim=1)


def _occupied_patches_torch(vertices, faces, dim, patch, margin=0.0):
    """Pure-PyTorch replacement for the CUDA occupied-patch voxelizers.

    Returns a bool tensor [dim/patch]^3 on ``vertices.device``. Conservative superset of the
    upstream kernel: a patch is marked when its box (with the kernel's one-voxel dilation) touches
    any triangle.
    """
    grid = dim // patch
    device = vertices.device
    verts = vertices.to(torch.float32).contiguous()
    faces = faces.to(device=device, dtype=torch.long).contiguous()
    if len(faces) == 0:
        return torch.zeros((grid, grid, grid), dtype=torch.bool, device=device)
    tris = verts[faces]  # [T, 3, 3]
    occupied = torch.zeros(grid * grid * grid, dtype=torch.bool, device=device)
    pad = max(1, int(float(margin)) + 1)
    # Process triangles in chunks; split large chunks further if the candidate list would get big.
    chunk = 1024
    cap = 1_500_000
    start = 0
    while start < len(faces):
        tri_chunk = tris[start:start + chunk]
        # Map triangle bbox to patch index range (plus one patch of slack, filtered by the SAT test below).
        lo = torch.floor((tri_chunk.amin(dim=1) + 0.5) * (dim - 1) / patch).long() - 1
        hi = torch.floor((tri_chunk.amax(dim=1) + 0.5) * (dim - 1) / patch).long() + 1
        lo = lo.clamp_(0, grid - 1)
        hi = hi.clamp_(0, grid - 1)
        spans = (hi - lo + 1).clamp_min(0)
        counts = spans.prod(dim=1)
        total = int(counts.sum().item())
        if total == 0:
            start += chunk
            continue
        if total > cap and len(tri_chunk) > 1:
            # Process this chunk triangle by triangle to cap temporary memory.
            chunk = max(1, len(tri_chunk) // 2)
            continue
        idx = torch.repeat_interleave(torch.arange(len(tri_chunk), device=device), counts)
        starts = torch.cumsum(counts, 0) - counts
        local = torch.arange(total, device=device) - torch.repeat_interleave(starts, counts)
        nx = spans[idx, 0]
        ny = spans[idx, 1]
        nz = spans[idx, 2]
        plane = ny * nz
        px = lo[idx, 0] + local // plane
        rem = local % plane
        py = lo[idx, 1] + rem // nz
        pz = lo[idx, 2] + rem % nz
        patch_coords = torch.stack((px, py, pz), dim=1)
        hit = _triangles_hit_patches(tri_chunk[idx], patch_coords, dim, patch)
        if hit.any():
            flat = (px[hit] * grid + py[hit]) * grid + pz[hit]
            occupied[flat] = True
        start += len(tri_chunk)
        chunk = min(1024, chunk * 2)
    return occupied.view(grid, grid, grid)


def voxelize(vertices, faces, dim, patch_size, *, search_margin=8.0):
    vertices = vertices.to(torch.float32).contiguous() * 0.5
    faces = faces.to(device=vertices.device, dtype=torch.int32).contiguous()
    backend = os.environ.get("DIRECT3D_V3_VOXEL_BACKEND", "dense")
    if backend == "sparse":
        if _d3patch_sm120 is not None and vertices.is_cuda and torch.version.hip is None:
            occupied = _d3patch_sm120.occupied(vertices, faces, dim, patch_size, search_margin)
        else:
            occupied = _occupied_patches_torch(vertices, faces, dim, patch_size, search_margin)
        coords = occupied.nonzero()
        return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)
    if backend != "dense":
        raise ValueError(f"Unknown DIRECT3D_V3_VOXEL_BACKEND: {backend!r}; expected dense or sparse.")
    if cudavoxelize is None or torch.version.hip is not None or not vertices.is_cuda:
        occupied = _occupied_patches_torch(vertices, faces, dim, patch_size, search_margin)
        coords = occupied.nonzero()
        return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)
    voxel = torch.zeros(dim**3, device=vertices.device, dtype=torch.bool)
    cudavoxelize.voxelize(vertices, faces, voxel, len(faces), dim, search_margin)
    voxel = voxel.view(dim, dim, dim)
    grid = dim // patch_size
    occupied = torch.zeros(grid**3, device=vertices.device, dtype=torch.bool)
    # Dilate each occupied voxel by one positive neighbor along each axis.
    # Accumulate directly in patch space so the full dilated voxel set is never materialized.
    for start in range(0, dim, 128):
        points = voxel[start : start + 128].nonzero()
        points[:, 0] += start
        lo = points // patch_size
        hi = (points + 1).clamp_max_(dim - 1) // patch_size
        for x, y, z in product((lo, hi), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
    coords = occupied.reshape(grid, grid, grid).nonzero()
    return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)


def mesh_patches(vertices, faces, resolution, patch_size, max_tokens, *, on_accepted=None, search_margin=8.0, allow_shrink=True):
    low, high = vertices.amin(dim=0), vertices.amax(dim=0)
    extent = (high - low).max()
    if extent <= 0:
        raise ValueError("The coarse mesh has zero extent.")
    centered = (vertices - (low + high) / 2) * (1.9 / extent)
    scale = 1.0
    retries = 0
    while True:
        coords = voxelize(centered * scale, faces, dim=resolution, patch_size=patch_size, search_margin=search_margin)
        if retries == 0:
            initial = len(coords)
        if not len(coords):
            raise ValueError(f"No occupied patches at resolution {resolution}.")
        if len(coords) <= max_tokens:
            if on_accepted is not None:
                on_accepted(initial, len(coords), retries, scale)
            return coords
        if not allow_shrink:
            raise ValueError(f"Preserve scale requires {initial:,} tokens for this mesh at {resolution}, "
                             f"above the selected cap of {max_tokens:,}. Shrink to fit changes conditioning scale.")
        # Once the centered mesh fits inside the central voxel, further scaling cannot free patches.
        if scale < 1 / (resolution - 1):
            raise ValueError(f"At resolution {resolution} the mesh needs at least {len(coords)} tokens.")
        scale *= 0.99
        retries += 1
