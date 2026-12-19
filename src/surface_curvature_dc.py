"""Fixed, surface-supported regularization rows for corner variable projection."""
import torch
from src.corner_schedule import GRAPH_PROBE_SEEDS, RAYS


def triplets(keys, normal, mass, color):
    """Only connect two real, consecutive, same-scale lattice edges.

    Edge normals are termination-weighted density normals. Opposite sides of
    a thin surface and edges crossing the surface do not form a stencil.
    """
    n = len(mass)
    result = []
    for axis, stride in enumerate((4, 2, 1)):
        lo = torch.arange(8, device=keys.device)
        lo = lo[(lo & stride) == 0]
        left = keys[:, lo].flatten()
        right = keys[:, lo + stride].flatten()
        neighbor = torch.full((n,), -1, device=keys.device, dtype=torch.long)
        neighbor[left] = right
        edge = normal.new_zeros(n, 3)
        edge.index_add_(0, left, normal.repeat_interleave(4, 0))
        edge = torch.nn.functional.normalize(edge, dim=1)
        a = torch.where((neighbor >= 0) & (neighbor[neighbor] >= 0))[0]
        b = neighbor[a]
        c = neighbor[b]
        ids = torch.stack([a, b, c], 1)
        na, nb = edge[a], edge[b]
        agreement = (na * nb).sum(1)
        crossing = torch.maximum(na[:, axis].abs(), nb[:, axis].abs())
        supported = (
            (mass[ids].amin(1) >= 0.25) & (agreement > 0.7071) & (crossing < 0.5)
        )
        contrast = (color[ids].diff(dim=1).square().mean(-1)).amax(1)
        weight = (
            agreement.square() * (1 - crossing.square()) / (1 + contrast / 0.06**2)
        )
        result.append((ids[supported], weight[supported]))
    return tuple(torch.cat(v) for v in zip(*result))


@torch.no_grad()
def surface_graph(field, meta, train, poses, k, images):
    from src.corner_sampling import sample

    n = getattr(field, "color_count", field.model._geo_grid_pts.numel())
    evidence = field.minimum.new_zeros((n, 4))
    support = field.minimum.new_zeros(len(field.keys))
    for step in GRAPH_PROBE_SEEDS:
        rays, _ = sample(field, meta, train, poses, RAYS, k, images, 9207 + step)
        for _, sl, _, _, r, leaf, a, _ in rays.batches(poses, leaf_ids=True):
            support.index_add_(0, leaf, a.sum(1))
            rgb = rays.target[sl][r]
            val = torch.cat([torch.ones_like(rgb[:, :1]), rgb], 1)
            evidence.index_add_(
                0,
                field.keys[leaf].flatten(),
                (a[:, :, None] * val[:, None]).reshape(-1, 4),
            )
    mask = (support >= 0.25) & (
        field.size.flatten() < 1.5 * field.extent / (1 << field.max_level)
    )
    bits = (
        torch.arange(8, device=mask.device)[:, None]
        >> torch.arange(2, -1, -1, device=mask.device)
        & 1
    )
    grad = field.density[mask] @ (2 * bits - 1).float()
    normal = torch.nn.functional.normalize(grad, dim=1) * support[mask, None]
    mass = evidence[:, 0]
    ids, w = triplets(
        field.keys[mask], normal, mass, evidence[:, 1:] / mass[:, None].clamp_min(1e-8)
    )
    if not len(w):
        raise ValueError("No supported stencils")
    print("stencils", len(w), "mean weight", float(w.mean()), flush=True)
    return ids, w


def constrain(photo, graph, strength):
    ids, w = graph
    coeff = (w * strength).sqrt()[:, None] * w.new_tensor([1.0, -2.0, 1.0])
    photo.regularizer = (ids, coeff)
    return photo
