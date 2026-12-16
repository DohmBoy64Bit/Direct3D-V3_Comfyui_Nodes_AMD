try:  # Optional CUDA extension; absent on ROCm (pure-PyTorch loop fan fallback below).
    import fillhole_cpp
except Exception:
    fillhole_cpp = None
import torch


def _fill_holes_loops(boundary_edges, dtype, device):
    """Fan-triangulate closed boundary loops (boundary_edges are already reversed to hole winding)."""
    edges = boundary_edges.detach().to("cpu", torch.int64).tolist()
    nxt = {}
    for a, b in edges:
        nxt.setdefault(a, []).append(b)
    used = set()
    triangles = []
    for a, b in edges:
        if (a, b) in used:
            continue
        loop = [a]
        cur = b
        used.add((a, b))
        while cur != loop[0]:
            loop.append(cur)
            options = [x for x in nxt.get(cur, ()) if (cur, x) not in used]
            if not options:
                break
            used.add((cur, options[0]))
            cur = options[0]
        if cur == loop[0] and len(loop) >= 3:
            root = loop[0]
            for i in range(1, len(loop) - 1):
                triangles.append((root, loop[i], loop[i + 1]))
    if not triangles:
        return torch.empty((0, 3), dtype=dtype, device=device)
    return torch.tensor(triangles, dtype=dtype, device=device)


def _group_edges(faces, num_vertices):
    # Keep directed edges for the boundary winding, group their undirected keys.
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = edges.amin(1) * num_vertices + edges.amax(1)
    unique, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    first = torch.full_like(unique, len(edges))
    first.scatter_reduce_(0, inverse, torch.arange(len(edges), device=faces.device), reduce="amin")
    return edges, unique, counts, first


def fill_holes_torch(vertices, faces):
    num_vertices = len(vertices)
    edges, unique, counts, first = _group_edges(faces, num_vertices)
    face_ids = first[counts == 1] % len(faces)
    ids, number = torch.unique(face_ids, return_counts=True)
    keep = torch.ones(len(faces), device=faces.device, dtype=torch.bool)
    keep[ids[number == 2]] = False
    # Edges were concatenated by side, so the owning face is the index modulo face count.
    keep[first[counts > 2] % len(faces)] = False
    if not keep.all():
        faces = faces[keep]
        if not len(faces):
            return faces
        edges, unique, counts, first = _group_edges(faces, num_vertices)

    boundary = first[counts == 1]
    if not len(boundary):
        return faces
    _, inverse, counts = torch.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[counts[inverse] < 3]][:, [1, 0]]
    if not len(boundary_edges):
        return faces
    unique_edges = torch.stack((unique // num_vertices, unique % num_vertices), dim=1)
    if fillhole_cpp is not None:
        filled = fillhole_cpp.fill_hole_cuda1(
            vertices.cpu(), faces.int().cpu(), boundary_edges.int().cpu(), unique_edges.int().cpu().contiguous()
        )
        filled = filled.to(device=faces.device, dtype=faces.dtype)
    else:
        filled = _fill_holes_loops(boundary_edges, faces.dtype, faces.device)
    return torch.cat((faces, filled)) if filled.numel() else faces
