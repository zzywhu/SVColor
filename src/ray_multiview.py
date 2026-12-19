"""Profile a common RGB for each subsampled SV surface hit, once per BA iteration."""
import numpy as np
import torch
from scipy.sparse import coo_matrix

from src.camera_image_pyramid import native_centres
from src.corner_sampling import balanced_indices
from src.corner_sampling import audit_pixels
from src.fixed_surface_corners import trace


def lookup(images, ids, uv, native_size, frames):
    """Bilinear target RGB, spatial gradients, and exclusion of all four audit taps."""
    _, h, w, _ = images.shape
    x, y = uv.floor().long().unbind(1)
    valid = (x >= 0) & (x < w-1) & (y >= 0) & (y < h-1)
    x, y = x.clamp(0, w-2), y.clamp(0, h-2)
    # Same nearest-native-centre rule as corner_sampling, in integer arithmetic.
    def tiles(v, n, m):
        return ((2*v+1)*n) // (16*m)
    frame = frames[ids]
    for xx in (x, x+1):
        for yy in (y, y+1):
            valid &= (tiles(xx, native_size[0], w) + 3*tiles(yy, native_size[1], h) + frame) % 8 != 0
    a, b, c, d = (images[ids, v, u].to(uv.dtype) / 255.
                  for u, v in ((x,y), (x+1,y), (x,y+1), (x+1,y+1)))
    fx, fy = (uv[:, 0]-x)[:, None], (uv[:, 1]-y)[:, None]
    top, bottom = a + fx*(b-a), c + fx*(d-c)
    value = top + fy*(bottom-top)
    grad = torch.stack(((1-fy)*(b-a)+fy*(d-c), bottom-top), 2)
    return value, grad, valid


def draw_sources(photo, size, native, train, budget, seed):
    """Choose a stratified subset of the current rays, including the dense tail."""
    counts = np.bincount(photo.ids, minlength=len(train))
    starts = counts.cumsum() - counts
    if np.any(np.diff(photo.ids) < 0):
        raise ValueError("Expected per-camera batches")
    pixels = np.full((len(train), counts.max(), 2), 2, dtype=np.int64)
    pixels[photo.ids, np.arange(len(photo.ids)) - starts[photo.ids]] = photo.pixels
    valid = np.arange(counts.max())[None, :] < counts[:, None]
    # The source is also reprojected. Its bilinear derivative needs all four taps.
    for offset in ((0, 0), (1, 0), (0, 1), (1, 1)):
        valid &= ~audit_pixels(native_centres(pixels + offset, native, size), train)
    if valid.sum(1).min() < budget:
        raise ValueError("Insufficient training rays outside the audit tiles")
    ny = max(y for y in range(1, int(np.sqrt(budget)) + 1) if budget % y == 0)
    nx = budget // ny
    if size[0] < size[1]:
        nx, ny = ny, nx
    i, b = balanced_indices(np.random.default_rng(seed), pixels, valid, size, (nx, ny), budget)
    return i, pixels[i, b]


def candidate_views(source, supported, count, offsets, neighbors=None):
    """A sparse image graph can replace fixed frame offsets. -1 denotes an empty slot."""
    width = len(offsets) if neighbors is None else neighbors.shape[1]
    p, col = np.nonzero(np.broadcast_to(supported[:, None], (len(source), width)))
    j = source[p] + np.asarray(offsets)[col] if neighbors is None else neighbors[source[p], col]
    keep = (j >= 0) & (j < count) & (j != source[p])
    return p[keep], j[keep], col[keep], width


def surface_observations(geo, poses, k, source, pixels, offsets, size, native, train, neighbors=None):
    """Use the density median for depth and the L4 transmittance/range test for visibility."""
    from src.corner_ray_pose import camera_rays

    world = np.linalg.inv(poses)
    o, d = camera_rays(world[source], pixels[:, None], k)
    hit = trace(geo, o, o + geo.far * d)
    # Keep the original double-precision ray direction for exact source reprojection.
    xyz = o + d * np.linalg.norm(hit[:, :3] - o, axis=1, keepdims=True)
    z = np.einsum("ni,ni->n", poses[source, 2, :3], xyz - o)
    supported = (hit[:, 4] > 0.94) & (z > 1.25) & (z < 30.0)
    p, j, col, width = candidate_views(source, supported, len(poses), offsets, neighbors)
    q = np.einsum("nij,nj->ni", poses[j, :3, :3], xyz[p]) + poses[j, :3, 3]
    uv = q[:, :2] / q[:, 2:].clip(0.01) * np.diag(k)[:2] + k[:2, 2]
    inside = (q[:, 2] > 1.25) & (uv >= 0).all(1) & (uv < np.asarray(size) - 1).all(1)
    taps = np.floor(uv).astype(np.int64)[:, None] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    inside &= ~audit_pixels(native_centres(taps, native, size), train[j]).any(1)
    p, j, col = p[inside], j[inside], col[inside]
    check = trace(geo, world[j, :3, 3], xyz[p])
    ok = (check[:, 4] > 0.8) & (np.abs(check[:, 3]) < 0.15 + 0.02 * q[inside, 2])
    views = np.full((len(source), 1 + width), -1, dtype=np.int64)
    views[:, 0] = source
    views[p[ok], 1 + col[ok]] = j[ok]
    count = (views >= 0).sum(1)
    keep = count >= 2
    if not keep.any():
        raise ValueError("No visible multi-view surface observations")
    stats = dict(
        drawn=len(source),
        supported=int(supported.sum()),
        tested=len(p),
        points=int(keep.sum()),
        three_or_more=int((count >= 3).sum()),
        observations=int(count[keep].sum()),
        source_cameras=len(np.unique(source[keep])),
    )
    if neighbors is not None:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        graph = csr_matrix((np.ones(int(ok.sum())), (source[p[ok]], j[ok])), shape=(len(poses),) * 2)
        stats.update(
            directed_pairs=graph.nnz,
            components=int(connected_components(graph, directed=False, return_labels=False)),
        )
    return xyz[keep], views[keep], stats


class SurfaceTracks:
    """One fixed set of world points and observing cameras for all LM steps of a round."""

    pose_only = True

    def __init__(self, images, frames, native, k, xyz, views, scale2, delta):
        self.images, self.frames, self.native = images, frames, native
        device = images.device

        def tensor(x):
            return torch.as_tensor(x, device=device)

        self.k = tensor(np.asarray(k, dtype=np.float64))
        valid = views >= 0
        p = np.nonzero(valid)[0]
        ids = views[valid]
        self.p, self.ids = tensor(p), tensor(ids)
        self.xyz = tensor(xyz[p].astype(np.float64))
        self.npoints = len(views)
        self.scale2, self.delta = scale2 / len(p), delta
        # For the RGB Schur complement, only pairs in the same track interact.
        index = np.full_like(views, -1)
        index[valid] = np.arange(len(ids))
        l, r = np.triu_indices(views.shape[1], 1)
        a, b = index[:, l], index[:, r]
        keep = (a >= 0) & (b >= 0)
        a, b = a[keep], b[keep]
        n = len(frames)
        edges, group = np.unique(ids[a] * n + ids[b], return_inverse=True)
        self.a, self.b, self.group = tensor(a), tensor(b), tensor(group)
        self.edges = np.divmod(edges, n)
        self.linearizations = []

    def sum_points(self, x):
        return x.new_zeros((self.npoints, *x.shape[1:])).index_add_(0, self.p, x)

    def project(self, poses, derivatives):
        P = torch.as_tensor(poses, device=self.images.device, dtype=self.xyz.dtype)
        q = (P[self.ids, :3, :3] @ self.xyz[:, :, None]).squeeze(2) + P[self.ids, :3, 3]
        scale = self.k.diag()[:2] / q[:, 2:].clamp_min(0.02)
        offset = q[:, :2] * scale
        uv = offset + self.k[:2, 2]
        # At the seed pose the source is exactly on a pixel center.
        uv = torch.where((uv - uv.round()).abs() < 1.0e-9, uv.round(), uv)
        rgb, grad, valid = lookup(self.images, self.ids, uv, self.native, self.frames)
        valid &= (q[:, 2] > 0.02) & torch.isfinite(uv).all(1)
        jac = None
        if derivatives:
            D = torch.cat(
                (torch.diag_embed(scale), (-offset / q[:, 2:].clamp_min(0.02))[:, :, None]), 2
            )
            trans = grad @ D
            jac = torch.cat((torch.linalg.cross(q[:, None], trans), trans), 2)
        return rgb, valid, jac

    def normals(self, J, residual):
        # Eliminate RGB analytically. Both source and target poses contribute.
        n = len(self.frames)
        w = self.weights
        diag = J.new_zeros((n, 6, 6)).index_add_(
            0, self.ids, (w * (1 - w / self.total))[:, None, None] * (J.transpose(1, 2) @ J)
        )
        g = J.new_zeros((n, 6)).index_add_(0, self.ids, w[:, None] * (J * residual[:, :, None]).sum(1))
        a, b = self.a, self.b
        cross = -(w[a] * w[b] / self.total[a])[:, None, None] * (J[a].transpose(1, 2) @ J[b])
        left, right = self.edges
        blocks = J.new_zeros((len(left), 6, 6)).index_add_(0, self.group, cross)
        h = torch.cat((diag, blocks, blocks.transpose(1, 2))).cpu().numpy()
        i = np.r_[np.arange(n), left, right][:, None] * 6 + np.arange(6)
        j = np.r_[np.arange(n), right, left][:, None] * 6 + np.arange(6)
        row, col = np.broadcast_arrays(i[:, :, None], j[:, None, :])
        H = coo_matrix((h.ravel(), (row.ravel(), col.ravel())), shape=(6 * n, 6 * n)).tocsr()
        return self.scale2 * H, self.scale2 * g.cpu().numpy().ravel()

    @torch.no_grad()
    def reduced_equations(self, poses, derivatives):
        rgb, valid, J = self.project(poses, derivatives)
        active = (self.sum_points((~valid).long()) == 0)[self.p]
        if not self.linearizations:
            if not derivatives or not active.all():
                raise ValueError("Invalid initial surface track support")
            # One robust reweighting at construction. Retain this quadratic and
            # recompute its exact weighted color mean for every candidate pose.
            count = self.sum_points(torch.ones_like(rgb[:, :1]))
            deviation = rgb - (self.sum_points(rgb) / count)[self.p]
            self.weights = torch.rsqrt(1 + deviation.square().mean(1) / self.delta**2)
            self.total = self.sum_points(self.weights)[self.p]
            self.base = rgb
        if derivatives:
            self.active = active
            self.base = torch.where(active[:, None], rgb, self.base)
            J = torch.where(active[:, None, None], J, 0.0)
        # A trial cannot improve by losing a tap to the audit mask or image boundary.
        rgb = torch.where((active & self.active)[:, None], rgb, self.base)
        mean = self.sum_points(self.weights[:, None] * rgb)[self.p] / self.total[:, None]
        residual = rgb - mean
        cost = float(0.5 * self.scale2 * (self.weights[:, None] * residual.square()).sum())
        if not derivatives:
            return cost, None, None
        self.linearizations.append(
            dict(cost=cost, active=int(active.sum()), rmse=float(residual.square().mean().sqrt()))
        )
        return cost, *self.normals(J, residual)


class RayMultiview:
    def __init__(self, geo, images, train, native, *, rays, offsets=(), weight, delta, sample_fraction=False,
                 neighbors=None):
        if (
            rays < 1
            or (len(offsets) > 0) == (neighbors is not None)
            or 0 in offsets
            or len(set(offsets)) != len(offsets)
            or not 0 < weight < np.inf
            or not 0 < delta < np.inf
        ):
            raise ValueError("Invalid multi-view sampling or weighting")
        if neighbors is not None:
            neighbors = np.asarray(neighbors)
            n = len(train)
            if (
                neighbors.ndim != 2
                or neighbors.shape[0] != n
                or not neighbors.shape[1]
                or not np.issubdtype(neighbors.dtype, np.signedinteger)
                or np.any((neighbors < -1) | (neighbors >= n))
                or np.any(neighbors == np.arange(n)[:, None])
            ):
                raise ValueError("Invalid multi-view neighbor indices")
            ordered = np.sort(neighbors, axis=1)
            if np.any((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0)):
                raise ValueError("Repeated multi-view neighbor")
        self.geo, self.train, self.native = geo, np.asarray(train), native
        self.rays, self.offsets, self.weight, self.delta = rays, offsets, weight, delta
        self.neighbors = neighbors
        self.sample_fraction = sample_fraction
        self.size = images[0].shape[:2][::-1]
        self.images = torch.as_tensor(np.stack(images)[..., ::-1].copy(), device=geo.minimum.device)
        self.frames = torch.as_tensor(train, device=geo.minimum.device)

    def bind(self, photo, poses, step):
        source, pixels = draw_sources(photo, self.size, self.native, self.train, self.rays, 3721 + step)
        xyz, views, stats = surface_observations(
            self.geo, poses, photo.k, source, pixels, self.offsets, self.size, self.native, self.train,
            self.neighbors
        )
        budget = len(source) if self.sample_fraction else len(photo.ids)
        factor = SurfaceTracks(
            self.images,
            self.frames,
            self.native,
            photo.k,
            xyz,
            views,
            self.weight * photo.scale**2 * budget,
            self.delta,
        )
        factor.stats = dict(stats, per_camera=self.rays, lm=factor.linearizations,
                            relative_weight=self.weight * budget / len(photo.ids))
        return factor
