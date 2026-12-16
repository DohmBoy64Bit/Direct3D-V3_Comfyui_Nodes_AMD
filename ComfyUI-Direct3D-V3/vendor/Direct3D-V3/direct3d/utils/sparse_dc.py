"""Sparse dual contouring for Direct3D-V3 SDF patches (Made by @MostAadTech, MIT).

Written from the published algorithm (Ju, Losasso, Schaefer, Warren, "Dual Contouring of Hermite Data",
SIGGRAPH 2002) with the SVD-truncated QEF solve around the mass point (Lindstrom 2000 / Schaefer & Warren 2002).
It works on the same sparse sample grid as sparse_mc.py and needs no compiled extension:

1. surface cells = cells whose 8 corner samples all exist and whose signs differ (identical to marching cubes);
2. on every sign-changing cell edge, the crossing point (linear interpolation) and the normal there (gradient of
   the cell's trilinear SDF interpolant);
3. one vertex per cell = minimiser of sum (n . (x - p))^2, solved with small eigenvalues truncated (flat and
   edge regions fall back to the mass point along the free directions), clamped into the cell;
4. one quad per sign-changing grid edge whose 4 surrounding cells all exist, split along the shorter diagonal.

Sharp edges and corners present in the SDF are kept instead of being cut off as marching cubes does.
"""
import torch

from .sparse_mc import _release, surface_cells

# Marching-cubes corner order used by surface_cells: offsets [0, 1, r+1, r, r^2, r^2+1, r^2+r+1, r^2+r] with
# key = x*r^2 + y*r + z, so corner i has local (x, y, z):
_CORNERS = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))
_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def _samples(latent_sdf, latent_index, voxel_size, patch_size, threshold):
    origins = latent_index.long() * patch_size
    i = torch.arange(patch_size**3, device=latent_sdf.device)
    offsets = (i // patch_size**2, i // patch_size % patch_size, i % patch_size)
    strides = (voxel_size**2, voxel_size, 1)
    base = sum(origins[:, axis] * stride for axis, stride in enumerate(strides))
    delta = sum(offset * stride for offset, stride in zip(offsets, strides))
    keys = base[:, None] + delta
    valid = torch.ones_like(keys, dtype=torch.bool)
    for axis, offset in enumerate(offsets):
        coord = origins[:, axis, None] + offset
        valid &= (coord >= 0) & (coord < voxel_size - 1)
    keys, order = keys[valid].sort()
    if not len(keys):
        raise ValueError("No SDF samples fall inside the voxel grid.")
    sdf = latent_sdf.reshape_as(valid)[valid][order] - threshold
    del valid, order
    _release()
    return keys, sdf


def _cell_qef(s):
    """s: [m, 8] corner SDF values of surface cells. Returns the cell's QEF in local coordinates (origin at the
    cell's corner 0): A^T A as 6 unique entries [m, 6], A^T b [m, 3], and the mass point [m, 3]."""
    device = s.device
    C = torch.tensor(_CORNERS, device=device, dtype=torch.float32)                  # [8, 3]
    ea = torch.tensor([e[0] for e in _EDGES], device=device)
    eb = torch.tensor([e[1] for e in _EDGES], device=device)
    sa, sb = s[:, ea], s[:, eb]                                                        # [m, 12]
    cross = (sa < 0) != (sb < 0)
    t = (sa / (sa - sb).where(cross, torch.ones_like(sa))).clamp(0, 1)
    p = C[ea] + t[..., None] * (C[eb] - C[ea])                                         # [m, 12, 3]
    # Gradient of the trilinear interpolant: d/dx sum_i s_i wx_i wy_i wz_i, w = x or 1 - x per corner bit.
    w = torch.where(C.bool()[None, None], p[:, :, None, :], 1 - p[:, :, None, :])     # [m, 12, 8, 3]
    sign = C * 2 - 1                                                                   # [8, 3]
    grad = torch.stack([
        (s[:, None, :] * sign[:, 0] * w[..., 1] * w[..., 2]).sum(-1),
        (s[:, None, :] * sign[:, 1] * w[..., 0] * w[..., 2]).sum(-1),
        (s[:, None, :] * sign[:, 2] * w[..., 0] * w[..., 1]).sum(-1),
    ], -1)                                                                             # [m, 12, 3]
    del w
    n = grad / grad.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    wgt = cross.float()[..., None]
    n = n * wgt
    mass = (p * wgt).sum(1) / wgt.sum(1).clamp_min(1)
    ata = n.transpose(1, 2) @ n                                                        # [m, 3, 3]
    atb = (n * (n * p).sum(-1, keepdim=True)).sum(1)                                   # [m, 3]
    nsum = n.sum(1)
    count = wgt.sum(1).clamp_min(1)
    agree = nsum.norm(dim=1) / count[:, 0]                        # 1 = all normals in the cell agree
    # Smooth-surface vertex: the mass point moved onto the zero level of the cell's trilinear SDF (one Newton step).
    wm = torch.where(C.bool()[None], mass[:, None, :], 1 - mass[:, None, :])         # [m, 8, 3]
    f = (s * wm.prod(-1)).sum(1)
    g = torch.stack([(s * sign[:, 0] * wm[..., 1] * wm[..., 2]).sum(1),
                     (s * sign[:, 1] * wm[..., 0] * wm[..., 2]).sum(1),
                     (s * sign[:, 2] * wm[..., 0] * wm[..., 1]).sum(1)], -1)
    smooth = (mass - (f / g.square().sum(1).clamp_min(1e-12))[:, None] * g).clamp(0, 1)
    return (ata[:, _I6, _J6], atb, mass, nsum / nsum.norm(dim=1, keepdim=True).clamp_min(1e-12), agree, smooth)


_I6 = (0, 1, 2, 0, 0, 1)
_J6 = (0, 1, 2, 1, 2, 2)


def _full(a6):
    a = a6[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]]
    return a.view(-1, 3, 3)


def _solve(ata6, atb, mass, svd_tol):
    """Iterated Tikhonov around the mass point: x <- x + (A^T A + mu I)^-1 (A^T b - A^T A x). Directions with
    eigenvalue >> mu (constrained by the normals) converge to the exact QEF minimiser; weakly constrained ones (flat
    faces, along an edge) stay at the mass point, like the truncated-SVD solve. Closed-form 3x3 inverse."""
    ata = _full(ata6)
    mu = svd_tol * ata6[:, :3].sum(-1).clamp_min(1e-12)
    inv = _inv3(ata + mu[:, None, None] * torch.eye(3, device=ata.device))
    x = mass
    for _ in range(3):
        x = x + (inv @ (atb - (ata @ x[..., None])[..., 0])[..., None])[..., 0]
    return x


def _inv3(a):
    c00 = a[:, 1, 1] * a[:, 2, 2] - a[:, 1, 2] * a[:, 2, 1]
    c01 = a[:, 1, 2] * a[:, 2, 0] - a[:, 1, 0] * a[:, 2, 2]
    c02 = a[:, 1, 0] * a[:, 2, 1] - a[:, 1, 1] * a[:, 2, 0]
    det = a[:, 0, 0] * c00 + a[:, 0, 1] * c01 + a[:, 0, 2] * c02
    adj = torch.stack([
        c00, a[:, 0, 2] * a[:, 2, 1] - a[:, 0, 1] * a[:, 2, 2], a[:, 0, 1] * a[:, 1, 2] - a[:, 0, 2] * a[:, 1, 1],
        c01, a[:, 0, 0] * a[:, 2, 2] - a[:, 0, 2] * a[:, 2, 0], a[:, 0, 2] * a[:, 1, 0] - a[:, 0, 0] * a[:, 1, 2],
        c02, a[:, 0, 1] * a[:, 2, 0] - a[:, 0, 0] * a[:, 2, 1], a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0],
    ], -1).view(-1, 3, 3)
    return adj / det[:, None, None]


def _split02(verts, q, normal, chunk=1 << 22):
    """Choose the quad diagonal. A sharp crease through the quad should become the diagonal (each triangle then
    lies on one face): when one split bends by more than ~25 degrees more than the other, take the bent one;
    otherwise take the shorter diagonal. A split whose triangles face against the surface normal (a fold-over) is
    never taken while the other split is clean."""
    out = torch.empty(len(q), dtype=torch.bool, device=q.device)
    for start in range(0, len(q), chunk):
        k = q[start:start + chunk]
        v0, v1, v2, v3 = (verts[k[:, i]] for i in range(4))

        def bend(a, b, c, d):            # triangles (a, b, c) and (a, c, d)
            n1 = torch.linalg.cross(b - a, c - a)
            n2 = torch.linalg.cross(c - a, d - a)
            return (n1 * n2).sum(1) / (n1.norm(dim=1) * n2.norm(dim=1)).clamp_min(1e-20)

        c02, c13 = bend(v0, v1, v2, v3), bend(v1, v2, v3, v0)
        shorter = (v0 - v2).square().sum(1) <= (v1 - v3).square().sum(1)
        crease = (c02 - c13).abs() > 0.1                       # cos difference ~ 25 degrees near flat
        pick = torch.where(crease, c02 < c13, shorter)
        n0, n1, n2, n3 = (normal[k[:, i]].float() for i in range(4))

        def facing(a, b, c, na, nb, nc):
            return ((torch.linalg.cross(b - a, c - a) * (na + nb + nc)).sum(1) > 0)

        ok02 = facing(v0, v1, v2, n0, n1, n2) & facing(v0, v2, v3, n0, n2, n3)
        ok13 = facing(v1, v2, v3, n1, n2, n3) & facing(v1, v3, v0, n1, n3, n0)
        pick = torch.where(ok02 & ~ok13, True, torch.where(ok13 & ~ok02, False, pick))
        out[start:start + chunk] = pick
    return out


def sparse_dc_infer(latent_sdf, latent_index, voxel_size, patch_size, threshold=0.0, *, svd_tol=0.05,
                    neighborhood=1, split="crease", feature_cos=0.82, chunk=1 << 19, log=None):
    if len(latent_index) == 0:
        raise ValueError("The sparse SDF is empty.")
    r = voxel_size
    keys, sdf = _samples(latent_sdf, latent_index, voxel_size, patch_size, threshold)
    cells, _ = surface_cells(keys, sdf, r)
    del _
    if not len(cells):
        raise ValueError("No surface crosses the requested dual contouring threshold.")
    m = len(cells)
    origin = keys[cells[:, 0].long()]
    if not bool((origin[1:] >= origin[:-1]).all()):
        origin, order = origin.sort()
        cells = cells[order]
        del order
    # Per-cell QEFs (local coordinates).
    dev = keys.device
    ata6 = torch.empty((m, 6), device=dev, dtype=torch.float32)
    atb = torch.empty((m, 3), device=dev, dtype=torch.float32)
    mass = torch.empty((m, 3), device=dev, dtype=torch.float32)
    normal = torch.empty((m, 3), device=dev, dtype=torch.float16)
    agree = torch.empty(m, device=dev, dtype=torch.float16)
    smooth = torch.empty((m, 3), device=dev, dtype=torch.float32)
    corner_sign = torch.empty((m, 4), device=dev, dtype=torch.bool)   # corners 0, 1 (+z), 3 (+y), 4 (+x)
    for start in range(0, m, chunk):
        rows = slice(start, min(start + chunk, m))
        s = sdf[cells[rows].long()].float()
        ata6[rows], atb[rows], mass[rows], normal[rows], agree[rows], smooth[rows] = _cell_qef(s)
        corner_sign[rows] = s[:, (0, 1, 3, 4)] < 0
        del s
    del cells, sdf, keys
    _release()
    # Vertices. With neighborhood=1 every cell also adds the planes of its 26 neighbouring surface cells (shifted
    # into its own frame: A^T b + A^T A * offset). Away from a feature each neighbour lies on one clean face, so the
    # planes meet exactly at the edge / corner even though normals inside the feature cell itself are blurred.
    verts = torch.empty((m, 3), device=dev, dtype=torch.float32)
    n_feature = 0
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if neighborhood and (dx, dy, dz) != (0, 0, 0)]
    for start in range(0, m, chunk):
        rows = slice(start, min(start + chunk, m))
        a_sum, b_sum = ata6[rows].clone(), atb[rows].clone()
        o = origin[rows]
        own_n = normal[rows].float()
        min_dot = agree[rows].float()                   # also lowered by neighbours facing other ways
        for dx, dy, dz in offs:
            want = o + (dx * r * r + dy * r + dz)
            idx = torch.searchsorted(origin, want).clamp_max_(m - 1)
            # Only neighbours facing roughly the same way (< ~110 degrees): keeps 90-degree corners, rejects the
            # opposite sheet of a thin wall, whose planes would pull the vertex between the two sheets.
            found = origin[idx] == want
            dot = (normal[idx].float() * own_n).sum(1)
            min_dot = torch.where(found, torch.minimum(min_dot, dot), min_dot)
            hit = (found & (dot > -0.35)).float()[:, None]
            na = ata6[idx] * hit
            shift = torch.tensor((dx, dy, dz), device=dev, dtype=torch.float32)
            a_sum += na
            b_sum += atb[idx] * hit + (_full(na) @ shift)
            del want, idx, hit, na, found, dot
        own = _solve(ata6[rows], atb[rows], mass[rows], svd_tol).clamp(0, 1)
        if offs:
            # The neighbourhood vertex is kept only where it falls inside this cell (the feature really passes
            # through here); cells beside a feature would otherwise be dragged off their own face.
            wide = _solve(a_sum, b_sum, mass[rows], svd_tol)
            inside = ((wide >= -0.02) & (wide <= 1.02)).all(1, keepdim=True)
            own = torch.where(inside, wide.clamp(0, 1), own)
            del wide, inside
        # Smooth cells (normals in the cell and its neighbourhood agree within ~35 degrees) take the exact surface
        # point; only feature cells use the QEF corner / edge solve.
        feature = (min_dot < feature_cos)[:, None]
        n_feature += int(feature.sum())
        own = torch.where(feature, own, smooth[rows])
        verts[rows] = own
        del own
        del a_sum, b_sum, o, own_n, min_dot, feature
    del ata6, atb, mass, agree, smooth
    _release()
    xyz = torch.stack((origin // r**2, origin // r % r, origin % r), 1).float()
    verts += xyz
    del xyz
    # Quads: the grid edge from each cell's corner 0 along +a is shared by the cells at offsets 0, -b, -b-c, -c
    # in the right-handed (a, b, c) frame, so all three axes use the same winding rule.
    strides = {"x": r * r, "y": r, "z": 1}
    frames = (("z", 1, "x", "y"), ("y", 2, "z", "x"), ("x", 3, "y", "z"))   # axis, corner_sign column, b, c
    faces = []
    for axis, col, b, c in frames:
        flip = corner_sign[:, 0] != corner_sign[:, col]
        src = flip.nonzero()[:, 0]
        inside = corner_sign[src, 0]
        del flip
        sb, sc = strides[b], strides[c]
        ring = [src]
        ok = torch.ones_like(src, dtype=torch.bool)
        for off in (sb, sb + sc, sc):
            want = origin[src] - off
            idx = torch.searchsorted(origin, want).clamp_max_(m - 1)
            ok &= origin[idx] == want
            ring.append(idx)
            del want
        q = torch.stack(ring, 1)[ok]                                          # [k, 4] cyclic
        inside = inside[ok]
        del ring, ok, src
        # Winding: matches sparse_mc's orientation (checked on analytic shapes in the self-test).
        q = torch.where(inside[:, None], q, q.flip(1))
        if split == "crease":
            use02 = _split02(verts, q, normal)[:, None]
        else:
            use02 = ((verts[q[:, 0]] - verts[q[:, 2]]).square().sum(1)
                     <= (verts[q[:, 1]] - verts[q[:, 3]]).square().sum(1))[:, None]
        t1 = torch.where(use02, q[:, [0, 1, 2]], q[:, [1, 2, 3]])
        t2 = torch.where(use02, q[:, [0, 2, 3]], q[:, [1, 3, 0]])
        faces += [t1, t2]
        del q, inside, use02
    del corner_sign, origin, normal
    faces = torch.cat(faces)
    # Drop cells that produced no face (open sparse boundary) and compact indices.
    used = torch.zeros(m, dtype=torch.bool, device=faces.device)
    used[faces.reshape(-1)] = True
    remap = torch.cumsum(used, 0) - 1
    faces = remap[faces].int()
    verts = verts[used]
    del used, remap
    _release()
    if log is not None:
        log(f"INFO Dual contouring: {m} surface cells ({100 * n_feature / m:.1f}% sharp-feature cells), "
            f"{len(verts)} vertices, {len(faces)} triangles")
    return verts / (voxel_size - 1) - 0.5, faces
