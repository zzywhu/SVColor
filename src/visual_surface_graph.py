"""Time-independent SV surface observations for visual BA."""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.fixed_surface_corners import trace
from src.ray_multiview import SurfaceTracks


def intensity(image, ids, q, k, derivatives):
    z = q[:, 2:].clamp_min(0.1)
    uv = q[:, :2] / z * k.diag()[:2] + k[:2, 2]
    u, v = uv.floor().long().unbind(1)
    h, w = image.shape[1:3]
    inside = (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1) & (q[:, 2] > 1.0)
    u, v = u.clamp(0, w - 2), v.clamp(0, h - 2)
    a, b, c, d = (image[ids, y, x] for x, y in ((u, v), (u + 1, v), (u, v + 1), (u + 1, v + 1)))
    x, y = (uv[:, 0] - u)[:, None], (uv[:, 1] - v)[:, None]
    top, bottom = a + x * (b - a), c + x * (d - c)
    val = top + y * (bottom - top)
    if not derivatives:
        return val, inside, None
    du = (b - a) + y * ((d - c) - (b - a))
    dv = bottom - top
    grad = torch.stack((du * k[0, 0], dv * k[1, 1]), 2) / z[:, None]
    return val, inside, torch.cat((grad, -(grad * q[:, None, :2]).sum(2, keepdim=True) / z[:, None]), 2)


def overlap(views, n):
    valid = views >= 0
    i, j = np.nonzero(valid)
    A = csr_matrix((np.ones(len(i), dtype=np.int32), (i, views[i, j])), shape=(len(views), n))
    G = (A.T @ A).toarray()
    support = G.diagonal().copy()
    np.fill_diagonal(G, 0)
    counts = (G > 0).sum(1)
    components, labels = connected_components(csr_matrix(G), directed=False)
    return G, dict(
        points=len(views),
        observations=len(i),
        min_support=int(support.min()),
        pairs=int(counts.sum() // 2),
        min_degree=int(counts.min()),
        median_degree=float(np.median(counts)),
        components=components,
        component_sizes=sorted(np.bincount(labels).tolist(), reverse=True),
    )


def select_neighbors(G, centers, budget=6):
    """Balance support and parallax. Reserve one link for an inter-component edge."""
    from scipy.cluster.hierarchy import DisjointSet

    n = len(G)
    degree = G.sum(1).clip(1)
    score = G / np.sqrt(degree[:, None] * degree[None, :])
    score[G < 3] = 0
    groups = DisjointSet(range(n))
    # A maximum-weight spanning forest supplies useful cross-cluster candidates.
    a, b = np.nonzero(np.triu(score))
    tree = np.zeros_like(score, dtype=bool)
    for j in np.argsort(-score[a, b]):
        x, y = a[j], b[j]
        if groups.merge(x, y):
            tree[x, y] = tree[y, x] = True
    chosen = np.full((n, budget), -1, dtype=np.int64)
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    for i in range(n):
        top = np.argsort(-score[i])
        wide = np.argsort(-score[i] * np.minimum(distances[i], 6.0))
        choices = []
        for j in (*[u for u in top if tree[i, u]], *top[: budget // 2], *wide, *top):
            if j != i and score[i, j] > 0 and j not in choices:
                choices.append(j)
                if len(choices) == budget:
                    break
        chosen[i, : len(choices)] = choices
    return chosen


@torch.no_grad()
def build(geo, poses, k, size, xyz, normal, seed, cap=9, *, min_depth=1.25, proximity=1.0):
    """Frustum proposals from the entire sequence, then retrace from each observer."""
    device = geo.minimum.device
    P = torch.as_tensor(poses, device=device, dtype=torch.float32)
    K = P.new_tensor(k)
    centers = np.linalg.inv(poses)[:, :3, 3]
    rng = torch.Generator(device=device).manual_seed(seed)
    ids = []
    for start in range(0, len(xyz), 4096):
        s = slice(start, start + 4096)
        q = P.new_tensor(xyz[s]) @ P[:, :3, :3].transpose(1, 2) + P[:, :3, 3, None].transpose(1, 2)
        z = q[:, :, 2]
        uv = q[:, :, :2] * K.diag()[:2] / z.clamp_min(0.01)[:, :, None] + K[:2, 2]
        r = q.norm(dim=2)
        facing = (
            P.new_tensor(normal[s])[None]
            * (P.new_tensor(xyz[s])[None] - P.new_tensor(centers)[:, None])
        ).sum(2)
        ok = (
            (z > min_depth)
            & (r < 29.0)
            & (uv > 1).all(2)
            & (uv < P.new_tensor(size) - 2).all(2)
            & (facing.abs() > 0.2 * r)
        )
        # Prefer informative close observations but include multiple distances.
        cost = r.pow(proximity) * (1 + torch.rand(r.shape, generator=rng, device=device) * 0.8)
        value, view = torch.topk(
            cost.masked_fill(~ok, torch.inf).T, min(cap, len(poses)), largest=False
        )
        ids.append(view.masked_fill(~torch.isfinite(value), -1).cpu().numpy())
    views = np.concatenate(ids)
    views[(views >= 0).sum(1) < 2] = -1
    p, j = np.nonzero(views >= 0)
    camera = views[p, j]
    hit = trace(geo, centers[camera], xyz[p])
    distance = np.linalg.norm(centers[camera] - xyz[p], axis=1)
    visible = (hit[:, 4] > 0.8) & (abs(hit[:, 3]) < 0.15 + 0.02 * distance)
    views[p[~visible], j[~visible]] = -1
    keep = (views >= 0).sum(1) >= 2
    if keep.sum() < 1024:
        raise ValueError("Insufficient visible surface samples")
    return xyz[keep], normal[keep], views[keep]


class VisualTracks(SurfaceTracks):
    """Profile shared point RGB and transport gradients in the tangent plane."""

    def __init__(self, xyz, normals, views, band, k, n, *, device="cuda"):
        image = torch.as_tensor(band, device=device)
        super().__init__(
            image,
            torch.arange(n, device=device),
            band.shape[1:3][::-1],
            k,
            xyz,
            views,
            int((views >= 0).sum()),
            0.08,
        )
        self.normal = self.xyz.new_tensor(normals)[self.p]
        self.image = image.double()

    @torch.no_grad()
    def project(self, poses, grad=False):
        """Project fixed tracks and exclude grazing, out-of-frame and single-view observations."""
        P = self.xyz.new_tensor(poses)
        R = P[self.ids, :3, :3]
        q = (R @ self.xyz[:, :, None]).squeeze(2) + P[self.ids, :3, 3]
        rgb, inside, grad = intensity(self.image, self.ids, q, self.k, grad)
        normal = (R @ self.normal[:, :, None]).squeeze(2)
        dot = (normal * q).sum(1)
        use = inside & (dot.abs() > 0.18 * q.norm(dim=1))
        count = self.sum_points(use.double())[self.p]
        use &= count >= 2
        return rgb, use, q, R, normal, dot, count, grad

    @torch.no_grad()
    def system(self, poses, tangent=True):
        rgb, use, q, R, normal, dot, count, grad = self.project(poses, grad=True)
        mean = self.sum_points(rgb * use[:, None])[self.p] / count.clamp_min(1.0)[:, None]
        e = rgb - mean
        w = use.double() * torch.rsqrt(1.0 + e.square().mean(1) / self.delta**2)
        self.weights = w
        self.total = self.sum_points(w)[self.p].clamp_min(1.0e-10)
        e = rgb - self.sum_points(rgb * w[:, None])[self.p] / self.total[:, None]
        if tangent:
            world = grad @ R
            mean = (
                self.sum_points(world * use[:, None, None])[self.p]
                / count.clamp_min(1.0)[:, None, None]
            )
            local = mean @ R.transpose(1, 2)
            factor = (local * q[:, None]).sum(2) / torch.where(use, dot, 1.0)[:, None]
            grad = local - normal[:, None] * factor[:, :, None]
        J = torch.cat((torch.linalg.cross(q[:, None], grad), grad), 2)
        h, g = self.normals(J, e)
        return (
            h,
            g,
            dict(
                mean_abs=float(e[use].abs().mean()),
                valid=int(use.sum()),
                covered=int(torch.unique(self.ids[use]).numel()),
            ),
        )
