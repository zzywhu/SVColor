"""Cross-view image patches lifted by concentrated returns of a frozen SVRaster field."""
import numpy as np
import torch
from functools import partial

from src.corner_ray_pose import camera_rays


@torch.no_grad()
def surface_hits(field, poses, ids, pixels, k):
    """Return world hits, range and validity for continuous image coordinates."""
    flat = pixels.reshape(-1, 2)
    ids = np.broadcast_to(ids, pixels.shape[:-1]).ravel()
    hits, ranges, valid = [], [], []
    device = field.keys.device
    for start in range(0, len(flat), 8192):
        batch = slice(start, start + 8192)
        o, d = camera_rays(poses[ids[batch]], flat[batch, None], k)
        intervals = field.trace(o, d)
        offsets, rows, _ = intervals
        origin, direction = (
            torch.as_tensor(a, device=device, dtype=field.density.dtype) for a in (o, d)
        )
        median = origin.new_zeros(len(o))
        ok = torch.zeros(len(o), dtype=torch.bool, device=device)
        if len(rows):
            weights, trans, distance = field.quadrature(
                origin, direction, intervals, return_distances=True
            )
            prefix = torch.cat(
                (weights.new_zeros(1).double(), weights.ravel().double().cumsum(0))
            )
            mass = 1 - trans
            ok = (mass > 0.85) & (offsets[1:] > offsets[:-1])
            lower = prefix[offsets[:-1] * weights.shape[1]]
            targets = lower[:, None] + mass[:, None] * weights.new_tensor(
                [0.15, 0.5, 0.85]
            )
            index = torch.searchsorted(prefix[1:], targets.ravel()).reshape(-1, 3)
            index = torch.minimum(
                index, (offsets[1:] * weights.shape[1] - 1)[:, None]
            ).clamp_min(0)
            near, median, far = distance.flatten()[index].unbind(1)
            ok &= (median > 0.5) & (median < 30) & (far - near < 0.12 + 0.015 * median)
        hits.append((origin + direction * median[:, None]).cpu().numpy())
        ranges.append(median.cpu().numpy())
        valid.append(ok.cpu().numpy())
    shape = pixels.shape[:-1]
    return (
        np.concatenate(hits).reshape(*shape, 3),
        np.concatenate(ranges).reshape(shape),
        np.concatenate(valid).reshape(shape),
    )


class SurfacePatchPhoto:
    def __init__(self, field, images, poses, k, rng, centers=192, per_pair=32, *,
                 surface_query=None, pairs=None,candidate_sampler=None,candidate_depths=None):
        query = partial(surface_hits, field) if surface_query is None else surface_query
        n, h, w = images.shape
        self.images = images
        self.k = images.new_tensor([k[0, 0], k[1, 1], k[0, 2], k[1, 2]])
        c2w = np.linalg.inv(poses)
        candidate_valid = None
        if candidate_depths is not None:
            if candidate_sampler is not None:
                raise ValueError('Choose rendered-depth or LiDAR candidate sampling, not both')
            from src.render_depth_sampling import sample_depth_pixels
            candidates,candidate_valid,self.candidate_pixel_counts = sample_depth_pixels(
                candidate_depths,rng,centers*8,border=10,
                offsets=((0,0),(-2,0),(2,0),(0,-2),(0,2)))
        else:
            candidates=(rng.integers((10,10),(w-10,h-10),size=(n,centers*8,2)) if candidate_sampler is None
                        else candidate_sampler.candidates(images,rng,centers))
        u, v = torch.as_tensor(candidates, device=images.device).unbind(2)
        cameras = torch.arange(n, device=images.device)[:, None]
        gx=images[cameras,v,u+2]-images[cameras,v,u-2]
        gy=images[cameras,v+2,u]-images[cameras,v-2,u]
        contrast=(gx.abs()+gy.abs()).cpu().numpy()
        # Draw from textured regions while preserving variation in gradient direction.
        if candidate_sampler is None:
            order = np.argsort((contrast > 0.025) + rng.random(contrast.shape), axis=1)[:, -centers:]
        else:
            gradient=torch.stack((gx,gy),dim=-1).cpu().numpy()
            order=candidate_sampler.select(c2w,candidates,contrast,gradient,k,rng,centers)
            selected_gradient=np.take_along_axis(gradient,order[...,None],axis=1)
        centers_uv = np.take_along_axis(candidates, order[..., None], axis=1)
        uv = centers_uv[:, :, None] + np.array(
            [[0, 0], [-2, 0], [2, 0], [0, -2], [0, 2]]
        )
        xyz, depth, ok = query(c2w, np.arange(n)[:, None, None], uv, k)
        usable = (
            ok.all(2)
            & (np.ptp(depth, axis=2) < 0.07 + 0.025 * depth[:, :, 0])
            & (np.take_along_axis(contrast, order, axis=1) > 0.025)
        )
        if candidate_valid is not None:
            usable &= np.take_along_axis(candidate_valid,order,axis=1)
        if candidate_sampler is not None:
            usable&=candidate_sampler.selected_valid
            source_probability=candidate_sampler.return_probability(c2w,np.arange(n)[:,None],centers_uv,k,usable)
            candidate_sampler.source_pixels=[centers_uv[i,usable[i]].copy() for i in range(n)]
            from src.lidar_ba_sampling import return_reliability
            candidate_sampler.source_weights=[return_reliability(source_probability[i,usable[i]]) for i in range(n)]
        source, target, patches, groups = [], [], [], []
        if pairs is None:
            pairs = ((i, i + stride) for stride in (1, 4, 12, 24) for i in range(n - stride))
        for i, j in pairs:
            pts = xyz[i, usable[i]]
            group = i*centers+np.flatnonzero(usable[i])
            q = pts @ poses[j, :3, :3].T + poses[j, :3, 3]
            pixel = (
                q[..., :2] / np.maximum(q[..., 2:], 0.01) * k.diagonal()[:2]
                + k[:2, 2]
            )
            inside = (
                (q[..., 2] > 0.5)
                & (pixel[..., 0] > 10)
                & (pixel[..., 0] < w - 10)
                & (pixel[..., 1] > 10)
                & (pixel[..., 1] < h - 10)
            ).all(1)
            pts = pts[inside];group=group[inside]
            if candidate_sampler is None:
                pts=pts[:2*per_pair];group=group[:2*per_pair]
            if len(pts):
                patches.append(pts)
                source.extend([i] * len(pts))
                target.extend([j] * len(pts))
                groups.extend(group.tolist())
        if not patches:
            raise ValueError("No mutually visible candidate patches")
        points = np.concatenate(patches)
        a, b = np.asarray(source), np.asarray(target)
        q = points @ poses[b, :3, :3].transpose(0, 2, 1) + poses[b, None, :3, 3]
        pixel = q[..., :2] / q[..., 2:] * k.diagonal()[:2] + k[:2, 2]
        _, distance, valid = query(c2w, b[:, None], pixel, k)
        target_range = np.linalg.norm(q, axis=2)
        visible=(valid & (abs(distance - target_range) < 0.08 + 0.01 * target_range)).all(1)
        if candidate_sampler is not None:
            target_probability=candidate_sampler.return_probability(c2w,b,pixel[:,0],k,visible)
        keep=np.flatnonzero(visible)
        # Equal upper budget per ordered camera pair.
        pair = a[keep] * n + b[keep]
        if candidate_sampler is None:
            _, starts, counts = np.unique(pair, return_index=True, return_counts=True)
            rank = np.arange(len(keep)) - np.repeat(starts[np.argsort(starts)], counts[np.argsort(starts)])
            keep = keep[rank < per_pair]
        else:
            from src.lidar_ba_sampling import stratified_indices
            chosen=[]
            for edge in np.unique(pair):
                ids=keep[pair==edge];source=a[ids[0]]
                group=np.asarray(groups)[ids]-source*centers
                selection=stratified_indices(centers_uv[source,group],depth[source,group,0],
                    selected_gradient[source,group],np.ones(len(ids),bool),rng,per_pair,(w,h))
                chosen.extend(ids[selection].tolist())
            keep=np.asarray(chosen,dtype=int)
        if not len(keep):
            raise ValueError("All patches failed the depth or visibility check")
        self.xyz = torch.as_tensor(points[keep].reshape(-1, 3), device=images.device)
        self.a, self.b = (
            torch.as_tensor(x[keep].repeat(points.shape[1]), device=images.device)
            for x in (a, b)
        )
        self.columns = np.column_stack(
            (
                np.repeat(a[keep], 5)[:, None] * 6 + np.arange(6),
                np.repeat(b[keep], 5)[:, None] * 6 + np.arange(6),
            )
        )
        self.patch_count = len(keep)
        self.target_patch_counts = np.bincount(b[keep], minlength=n)
        self.groups = np.asarray(groups,dtype=int)[keep]
        if candidate_sampler is not None:
            center_index=self.groups-a[keep]*centers
            q=np.sqrt(source_probability[a[keep],center_index]*target_probability[keep])
            self.patch_weights=return_reliability(q)
            self.normalization_scale=np.repeat(np.sqrt(self.patch_weights),5)

    def subset(self, mask):
        """Keep entire five-sample patches, including every camera-pair row."""
        from copy import copy
        result = copy(self)
        mask = np.asarray(mask,dtype=bool)
        if mask.shape != (self.patch_count,) or not mask.any():
            raise ValueError('Empty or invalid patch subset')
        rows = np.flatnonzero(np.repeat(mask,5))
        result.xyz, result.a, result.b = self.xyz[rows], self.a[rows], self.b[rows]
        result.columns = self.columns[rows]
        result.groups = self.groups[mask]
        if hasattr(self,'normalization_scale'):result.normalization_scale=self.normalization_scale[rows]
        if hasattr(self,'patch_weights'):result.patch_weights=self.patch_weights[mask]
        result.patch_count = int(mask.sum())
        result.target_patch_counts = np.bincount(result.b[::5].cpu().numpy(),minlength=len(self.images))
        return result

    def split_validation(self, rng, fraction=.2):
        """Separate source patches; repeated use across target views stays together."""
        if not 0 < fraction < 1:
            raise ValueError('Validation fraction must be between zero and one')
        groups = np.unique(self.groups)
        if len(groups) < 2:
            raise ValueError('Not enough independent patches for validation')
        count = min(len(groups)-1,max(1,int(round(len(groups)*fraction))))
        selected = rng.choice(groups,count,replace=False)
        valid = np.isin(self.groups,selected)
        return self.subset(~valid),self.subset(valid)

    def evaluate(self, poses, jacobian):
        p = torch.as_tensor(poses, dtype=self.xyz.dtype, device=self.xyz.device)

        def sample(ids):
            q = (p[ids, :3, :3] @ self.xyz.unsqueeze(2)).squeeze(2) + p[ids, :3, 3]
            z = q[:, 2:3].clamp_min(0.01)
            xy = q[:, :2] / z
            uv = xy * self.k[:2] + self.k[2:]
            h, w = self.images.shape[1:]
            valid = (
                (q[:, 2] > 0.1)
                & (uv >= 0).all(1)
                & (uv < uv.new_tensor([w - 1, h - 1])).all(1)
            )
            u, v = uv.unbind(1)
            u, v = u.clamp(0, w - 1.01), v.clamp(0, h - 1.01)
            x, y = u.long(), v.long()
            du, dv = u - x, v - y
            im = self.images
            tl, tr, bl, br = (
                im[ids, y, x],
                im[ids, y, x + 1],
                im[ids, y + 1, x],
                im[ids, y + 1, x + 1],
            )
            top, bottom = tl + (tr - tl) * du, bl + (br - bl) * du
            value = top + (bottom - top) * dv
            if not jacobian:
                return value, None, valid
            gxy = (
                torch.stack(
                    ((tr - tl) * (1 - dv) + (br - bl) * dv, bottom - top), dim=1
                )
                * self.k[:2]
                / z
            )
            g = torch.cat((gxy, -(gxy * xy).sum(1, keepdim=True)), dim=1)
            return value, torch.cat((torch.linalg.cross(q, g), g), dim=1), valid

        a, ja, va = sample(self.a)
        b, jb, vb = sample(self.b)
        residual = ((a - b) / 0.06).masked_fill(~(va & vb), float("inf")).cpu().numpy()
        jac = torch.cat((ja, -jb), dim=1).div(0.06).cpu().numpy() if jacobian else None
        return residual, jac, self.columns
