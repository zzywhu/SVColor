"""Experimental hierarchical SH0 basis. The LiDAR octree stays fixed."""
import torch
def select_texture(stats):
    # Independent camera halves must see the same signed local luminance slope.
    m, y, yy, x, xy = stats.split([1, 1, 1, 3, 3], -1)
    mean = y / m.clamp_min(1e-8)
    cov = (xy - x * mean) / m.clamp_min(1e-8)
    strength = (cov[0] * cov[1]).sum(-1)
    agree = strength > 0.5 * cov[0].norm(dim=-1) * cov[1].norm(dim=-1)
    spread = (yy / m.clamp_min(1e-8) - mean.square()).clamp_min(0)
    consistent = (mean[0] - mean[1]).square() < spread.sum(0)
    return (
        (m.amin(0).flatten() >= 2)
        & consistent.flatten()
        & agree
        & (strength > 0.005**2)
    )


class Detail:
    """Shared half-step tent functions, zero on original lattice vertices."""

    @torch.no_grad()
    def __init__(self, field, meta, train, poses, k, images):
        from src.corner_sampling import sample
        from src.corner_schedule import RAYS, GRAPH_PROBE_SEEDS

        dev = field.keys.device
        bits = (
            torch.arange(8, device=dev)[:, None] >> torch.arange(2, -1, -1, device=dev)
            & 1
        )
        self.bits = bits.float()
        n = len(field.keys)
        stats = field.minimum.new_zeros((2 * n, 9))
        for step in GRAPH_PROBE_SEEDS:
            rays, _ = sample(field, meta, train, poses, RAYS, k, images, 9207 + step)
            group = torch.as_tensor(rays.ids % 2, device=dev)
            for _, sl, _, _, r, leaf, a, _ in rays.batches(poses, leaf_ids=True):
                m = a.sum(1, keepdim=True)
                x = a @ self.bits
                y = rays.target[sl][r].mean(-1, keepdim=True)
                stats.index_add_(
                    0,
                    leaf + group[sl][r] * n,
                    torch.cat([m, m * y, m * y * y, x, x * y], 1),
                )
        h = field.extent / (1 << field.max_level)
        finest = field.size.flatten() < 1.5 * h
        active = select_texture(stats.view(2, n, 9)) & finest
        self._build(field, active)

    @classmethod
    def from_mask(cls, field, active):
        detail = cls.__new__(cls)
        detail._build(field, active)
        return detail

    @torch.no_grad()
    def _build(self, field, active):
        dev = field.keys.device
        n = len(field.keys)
        h = field.extent / (1 << field.max_level)
        finest = field.size.flatten() < 1.5 * h
        multiscale = bool((active & ~finest).any())
        bits = (torch.arange(8, device=dev)[:, None] >> torch.arange(2, -1, -1, device=dev)) & 1
        self.bits = bits.float()
        lo = torch.as_tensor(field.root_min, device=dev, dtype=torch.double).reshape(
            1, 3
        )
        origin = ((field.minimum.double() - lo) / h).round().long() * 2
        radix = (2 << field.max_level) + 1
        scale = torch.tensor([radix**2, radix, 1], device=dev)
        grid = torch.cartesian_prod(*[torch.arange(3, device=dev)] * 3)
        base = (origin * scale).sum(1)
        delta = (grid * scale).sum(1)
        # Express all octree levels on the same half-finest global lattice.
        # The local coordinate in lift() remains in [0, 2] for every leaf.
        stride = (field.size.flatten() / h).round().long()
        mid = (grid % 2).any(1)
        keys = torch.unique(base[active, None] + stride[active, None] * delta[mid])
        if multiscale:
            # A coarse face/edge midpoint can already be a native corner
            # of an adjacent finer leaf. Do not add a second color there.
            native = torch.unique(base[:, None] + stride[:, None] * delta[~mid])
            pos = torch.searchsorted(native, keys).clamp_max(len(native) - 1)
            keys = keys[native[pos] != keys]
        if not len(keys):
            raise ValueError("No supported detail")
        self.count = len(keys) + 1
        # Include incident cells so a shared edge or face has only one color.
        self.lookup = torch.zeros((n, 27), device=dev, dtype=torch.int32)
        cells = torch.arange(n, device=dev) if multiscale else torch.where(finest)[0]
        for ids in cells.split(65536):
            key = base[ids, None] + stride[ids, None] * delta
            idx = torch.searchsorted(keys, key).clamp_max(len(keys) - 1)
            self.lookup[ids] = torch.where(keys[idx] == key, idx + 1, 0).int()
        self.use = self.lookup.any(1)
        self.offset = (bits * torch.tensor([9, 3, 1], device=dev)).sum(1)
        print(
            "texture leaves",
            int(active.sum()),
            "incident",
            int(self.use.sum()),
            "detail vertices",
            len(keys),
            flush=True,
        )

    def lift(self, row, leaf, interp, w):
        from src.lidar_ray_loss import trilinear_weights

        use = self.use[leaf]
        xyz = 2 * (interp[use] @ self.bits)
        cell = (xyz >= 1).long()
        local = cell[..., 0] * 9 + cell[..., 1] * 3 + cell[..., 2]
        key = self.lookup[leaf[use, None, None], local[..., None] + self.offset].long()
        coeff = trilinear_weights(xyz - cell) * w[use, ..., None] * (key != 0) * 0.5
        r = row[use, None].expand_as(local)
        valid = key.any(-1)
        return r[valid], key[valid], coeff[valid]
