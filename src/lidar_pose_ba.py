"""LiDAR keyframe corrections against the frozen shared SVRaster surface."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, eye, vstack
from scipy.sparse.linalg import lsmr
from scipy.spatial.transform import Rotation, Slerp
import torch
import yaml

from src.corner_scene import ray_intervals
from src.dataloader.reader_easycolor import read_trajectory


def normal_at(field, leaves, positions):
    vox = ((positions - field.minimum[leaves]) / field.size[leaves]).clamp(0, 1)
    basis = torch.stack((1 - vox, vox), dim=-1)
    corners = field.density[leaves]
    gradients = []
    for axis in range(3):
        factors = [basis[:, i] for i in range(3)]
        factors[axis] = basis.new_tensor([-1., 1.]).expand(len(basis), 2)
        x, y, z = factors
        weights = (x[:, :, None, None] * y[:, None, :, None] * z[:, None, None, :]).flatten(1)
        gradients.append((corners * weights).sum(1))
    gradient = torch.stack(gradients, dim=1) / field.size[leaves]
    strength = gradient.norm(dim=1)
    return gradient / strength[:, None].clamp_min(1e-8), strength


@torch.no_grad()
def ray_surfaces(field, origins, directions):
    """Return concentrated median range and density-gradient normal for each LiDAR beam."""
    offsets, rows, leaves = ray_intervals(field, origins, directions)
    o, d = [torch.as_tensor(v, dtype=field.density.dtype, device=field.keys.device)
            for v in (origins, directions)]
    if not len(leaves):
        return np.zeros(len(o)), np.zeros_like(origins), np.zeros(len(o), bool)
    samples = 4
    weights, trans, distances = field.quadrature(o, d, (offsets, rows, leaves),
                                                 return_distances=True, samples=samples)
    prefix = torch.cat((weights.new_zeros(1).double(), weights.ravel().double().cumsum(0)))
    mass = 1 - trans
    base = prefix[offsets[:-1] * samples]
    goals = base[:, None] + mass[:, None] * mass.new_tensor([.15, .5, .85])
    idxs = torch.searchsorted(prefix[1:], goals.flatten()).reshape(-1, 3)
    idxs = torch.minimum(idxs, (offsets[1:] * samples - 1)[:, None]).clamp_min(0)
    low, _, high = distances.flatten()[idxs].unbind(1)
    median = idxs[:, 1]
    seg = median // samples
    fraction = ((goals[:, 1] - prefix[median]) / weights.flatten()[median].clamp_min(1e-8)).float().clamp(0, 1)
    dt = distances[seg, 1] - distances[seg, 0]
    depth = distances.flatten()[median] + (fraction - .5) * dt
    normal, strength = normal_at(field, leaves[seg], o + depth[:, None] * d)
    valid = (offsets.diff() > 0) & (mass > .8) & (depth > .5) & (high - low < .16 + .025 * depth)
    valid &= (normal.mul(d).sum(1).abs() > .25) & (strength > .05)
    return depth.cpu().numpy(), normal.cpu().numpy(), valid.cpu().numpy()


def bounded_vectors(values, limit):
    return values / np.maximum(1., np.linalg.norm(values, axis=1)[:, None] / limit)


class LidarKeyframes:
    """Independent bounded SE(3) corrections, with a fixed first key and odometry priors."""

    def __init__(self, rays, stride=8):
        if rays.scan_times is None or rays.ray_scan_ids is None or len(rays.scan_times) < 2:
            raise ValueError('LiDAR keyframe optimization needs timestamped per-scan rays')
        self.rays = rays
        scan_ids = np.unique(np.r_[np.arange(0, len(rays.scan_times), stride), len(rays.scan_times) - 1])
        self.times = rays.scan_times[scan_ids]
        self.corrections = np.zeros((len(scan_ids), 6))
        lookup = np.full(len(rays.scan_times), -1, dtype=int)
        lookup[scan_ids] = np.arange(len(scan_ids))
        keys_for_rays = lookup[rays.ray_scan_ids]
        self.sample_ids = np.flatnonzero(keys_for_rays >= 0)
        self.sample_keys = keys_for_rays[self.sample_ids]
        k = len(scan_ids)
        index = np.arange(6 * (k - 1))
        edge = coo_matrix((np.tile([-1., 1.], len(index)),
                           (np.repeat(index, 2), np.column_stack((index, index + 6)).ravel())),
                          shape=(len(index), 6*k))
        odom = np.tile(1/np.repeat([.018, .055], 3), k - 1)
        initial = np.tile(1/np.repeat([.035, .13], 3), k)
        self.prior = vstack((eye(6*k).multiply(initial[:, None]), edge.multiply(odom[:, None]))).tocsr()

    def transforms(self, timestamps):
        times = np.asarray(timestamps) - self.times[0]
        keys = self.times - self.times[0]
        query = times.clip(0, keys[-1])
        rot = Slerp(keys, Rotation.from_rotvec(self.corrections[:, :3]))(query).as_matrix()
        delta = np.column_stack([np.interp(query, keys, axis) for axis in self.corrections[:, 3:].T])
        return rot, delta

    def correct_rays(self, rays):
        rot, delta = self.transforms(rays.scan_times)
        ids = rays.ray_scan_ids
        return replace(rays, origins=np.ascontiguousarray(rays.origins + delta[ids], dtype=np.float32),
                       directions=np.ascontiguousarray(np.einsum('nij,nj->ni', rot[ids], rays.directions), dtype=np.float32))

    def update(self, field):
        rays = self.correct_rays(self.rays)
        ids = self.sample_ids
        o, d, measured = rays.origins[ids], rays.directions[ids], rays.ranges[ids]
        predicted, normal, valid = ray_surfaces(field, o, d)
        accepted = valid & (np.abs(predicted - measured) < .16 + .015 * measured)
        keys = self.sample_keys[accepted]
        if not len(keys):
            return dict(matches=0, supported_keys=0, accepted=False)
        normals = normal[accepted]
        directions = d[accepted]
        old_vectors = directions * measured[accepted, None]
        reference_vectors = directions * predicted[accepted, None]
        sigma = .045
        error = np.sum((old_vectors - reference_vectors) * normals, axis=1) / sigma
        j = np.column_stack((np.cross(old_vectors, normals), normals)) / sigma
        weight = (1. + (error / 2.)**2) ** -.25
        row = np.repeat(np.arange(len(keys)), 6)
        col = (keys[:, None] * 6 + np.arange(6)).ravel()
        n = len(self.corrections)
        data = coo_matrix(((j * weight[:, None]).ravel(), (row, col)), shape=(len(keys), 6*n))
        residual = np.r_[error * weight, self.prior @ self.corrections.ravel()]
        matrix = vstack((data, self.prior)).tocsr()[:, 6:]
        step = np.vstack((np.zeros((1, 6)), lsmr(matrix, -residual, damp=.02, maxiter=100)[0].reshape(-1, 6)))
        step[:, :3] = bounded_vectors(step[:, :3], np.deg2rad(.25))
        step[:, 3:] = bounded_vectors(step[:, 3:], .025)
        old = self.corrections.copy()
        old_rotation = Rotation.from_rotvec(old[:, :3])

        def objective(e, p):
            prior = self.prior @ p.ravel()
            return float((8*(np.sqrt(1+(e/2)**2)-1)).sum() + prior @ prior)

        old_cost = objective(error, old)
        applied = False
        new_cost = old_cost
        for fraction in (1., .5, .25):
            trial = old.copy()
            trial[:, :3] = bounded_vectors((Rotation.from_rotvec(step[:, :3]*fraction) * old_rotation).as_rotvec(), np.deg2rad(1.5))
            trial[:, 3:] = bounded_vectors(old[:, 3:] + step[:, 3:]*fraction, .15)
            relative = Rotation.from_rotvec(trial[:, :3]) * old_rotation.inv()
            moved = relative[keys].apply(old_vectors) + (trial[:, 3:] - old[:, 3:])[keys]
            new_error = np.sum((moved - reference_vectors) * normals, axis=1) / sigma
            cost = objective(new_error, trial)
            if cost < old_cost:
                self.corrections = trial
                new_cost = cost
                applied = True
                break
        return dict(matches=len(keys), supported_keys=len(np.unique(keys)), accepted=applied,
                    cost_before=old_cost, cost_after=new_cost,
                    median_centre_update_m=float(np.median(np.linalg.norm(self.corrections[:,3:] - old[:,3:],axis=1))),
                    max_centre_correction_m=float(np.linalg.norm(self.corrections[:,3:],axis=1).max()))

    def save(self, folder, meta):
        folder = Path(folder)
        np.savez(folder / 'lidar_keyframes.npz', times=self.times, corrections=self.corrections)
        times, body = read_trajectory(Path(meta['source']) / 'lidar_poses.txt')
        rot, delta = self.transforms(times)
        extrinsics = yaml.safe_load(Path(meta['calibration_source']).read_text())['extrin_calib']
        offset = np.asarray(extrinsics.get('extrinsic_T', [0., 0., 0.]))
        old_offset = body[:, :3, :3] @ offset
        new_rot = rot @ body[:, :3, :3]
        translation = body[:, :3, 3] + delta + old_offset - new_rot @ offset
        trajectory = np.column_stack((times, translation, Rotation.from_matrix(new_rot).as_quat()))
        np.savetxt(folder / 'lidar_poses.txt', trajectory, fmt=['%.6f'] + ['%.10f'] * 7,
                   header='timestamp tx ty tz qx qy qz qw')


def load_corrected_rays(rays, keyframes_path):
    if not keyframes_path.is_file():
        return rays
    keys = LidarKeyframes.__new__(LidarKeyframes)
    with np.load(keyframes_path, allow_pickle=False) as saved:
        keys.times, keys.corrections = saved['times'], saved['corrections']
    return keys.correct_rays(rays)
