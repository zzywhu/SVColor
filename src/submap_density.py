"""World-space range samples and direct density fitting."""
from types import SimpleNamespace
import numpy as np
import torch


def world_rays(local, poses, ids, *, origin_in_body=None):
    origins, directions, ranges = [], [], []
    for i in ids:
        pts = local[i]
        origin = poses[i, :3, 3]
        if origin_in_body is not None:
            # Returns are already in body coordinates. Keep the endpoints fixed.
            pts = pts - origin_in_body
            origin = origin + poses[i, :3, :3] @ origin_in_body
        r = np.linalg.norm(pts, axis=1)
        origins.append(np.broadcast_to(origin, pts.shape))
        directions.append((pts / r[:, None]) @ poses[i, :3, :3].T)
        ranges.append(r)
    return SimpleNamespace(
        **dict(
            zip(
                ("origins", "directions", "ranges"),
                [np.concatenate(v).astype("f") for v in (origins, directions, ranges)],
            )
        )
    )


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def train_field(
    local,
    poses,
    ids,
    bounds,
    level,
    steps,
    seed,
    batch=3072,
    *,
    far=14.0,
    origin_in_body=None,
    preview=None,
    fit_local=None,
    half_band=None,
):
    """Allocate on local returns. Optionally sample a denser bank on the same scans."""
    from src.config import cfg
    from src.lidar_geometry import GeometryRayField
    from src.pure_geometry_worker import initialize
    from src.sparse_voxel_model import SparseVoxelModel

    rays = world_rays(local, poses, ids, origin_in_body=origin_in_body)
    model = SparseVoxelModel(cfg.model)
    model.n_samp_per_vox = 3
    initialize(model, rays, level, 2_000_000, bounds=bounds)
    if fit_local is not None:
        if len(fit_local) != len(local):
            raise ValueError("Initialization and fitting require the same scans")
        rays = world_rays(fit_local, poses, ids, origin_in_body=origin_in_body)
    field = GeometryRayField(model, far=far)
    o, d, r = map(tensor, (rays.origins, rays.directions, rays.ranges))
    generator = torch.Generator(device="cuda").manual_seed(seed)
    cell = bounds[1] / 2**level
    band = cell * 0.35 if half_band is None else half_band
    if not np.isfinite(band) or band <= 0:
        raise ValueError("Expected a positive return half-band")
    if preview is not None:
        preview(model, 0)

    optimizer = torch.optim.Adam([model._geo_grid_pts], lr=0.23)
    for i in range(steps):
        ids_batch = torch.randint(len(r), (batch,), generator=generator, device="cuda")
        package = field.integrate(o[ids_batch], d[ids_batch], r[ids_batch], band, surface=False)
        loss = package["nll"][package["hit_supported"]].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if preview is not None:
            preview(model, i + 1)
    return field
