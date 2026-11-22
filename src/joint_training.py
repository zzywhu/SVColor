"""Alternating camera and radiance-field refinement under persistent LiDAR supervision."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from svraster_cuda.meta import MAX_NUM_LEVELS
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.corner_scene import CornerScene, camera_directions, near_foreground
from src.corner_ray_pose import SH0RayField
from src.crossfit_corner_ba import CrossFitPhoto, fit_corners
from src.dataloader.lidar_rays import load_lidar_rays
from src.dataloader.pose_inputs import CameraImages
from src.lidar_field import LidarRayField
from src.pose_solver import solve_pose_system
from src.surface_patch_pose import SurfacePatchPhoto


@dataclass
class JointSettings:
    steps: int = 20000
    pose_every: int = 313
    pose_steps: int = 4
    rgb_rays: int = 4096
    full_image: bool = False
    full_image_backend: str = "octree"
    full_image_chunk_rays: int = 600000
    far_voxels: bool = False
    balance_rgb_regions: bool = False
    lidar_batch: int = 4096
    lidar_weight: float = 0.1
    thickness_weight: float = 0.01
    adapt_every: int = 1000
    adapt_until: int = 15000
    split_fraction: float = 0.01
    max_voxels: int = 1500000
    split_priority: str = "uniform"
    sh_every: int = 4000
    test_every: int = 0
    seed: int = 3721


def scene_optimizer(scene):
    density, color, high, background = scene.parameters()
    for parameter in scene.parameters():
        parameter.requires_grad_(True)
    return torch.optim.Adam(
        [
            dict(params=[density], lr=0.001),
            dict(params=[color], lr=0.01),
            dict(params=[high], lr=0.001),
            dict(params=[background], lr=0.005),
        ]
    )


@torch.no_grad()
def subdivide(scene, optimizer, mask):
    """Use upstream trilinear subdivision for parameters and Adam moment buffers."""
    model = scene.model
    if not mask.any():
        return optimizer
    extras = []
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            # Background angular SH is independent of octree topology.
            if parameter is model._background_sh:
                continue
            name = next(
                name
                for name in ("_geo_grid_pts", "_corner_sh0", "_shs")
                if getattr(model, name) is parameter
            )
            layout = (
                model.grid_pts_param_lst
                if name in model.grid_pts_param_lst
                else model.per_voxel_param_lst
            )
            state = optimizer.state.get(parameter, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    attribute = name + "_" + key
                    setattr(model, attribute, state[key])
                    layout.append(attribute)
                    extras.append((name, key, attribute, layout))
    old_background = model._background_sh
    background_state = optimizer.state.get(old_background)
    step = max(
        (
            state.get("step", torch.tensor(0.0)).item()
            for state in optimizer.state.values()
        ),
        default=0,
    )
    model.subdividing(mask)
    for _, _, attribute, layout in extras:
        layout.remove(attribute)
    scene.rebuild()
    updated = scene_optimizer(scene)
    for name, key, attribute, _ in extras:
        parameter = getattr(model, name)
        updated.state[parameter][key] = getattr(model, attribute).detach()
        updated.state[parameter]["step"] = torch.tensor(step)
        delattr(model, attribute)
    if background_state:
        updated.state[old_background] = background_state
    return updated


def pose_round(scene, images, poses, initial, index):
    """Recompute correspondences and cross-fit colors from the LiDAR field only."""
    field = SH0RayField(scene.model)
    sigma = 1.3 if index < 16 else 0.8
    gray = (
        torch.as_tensor(
            np.stack(
                [
                    cv2.GaussianBlur(
                        cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), sigma
                    )
                    for im in images.images
                ]
            ),
            device=field.keys.device,
            dtype=torch.float32,
        )
        / 255
    )
    patch = SurfacePatchPhoto(
        field, gray, poses, images.k, np.random.default_rng(3721 + index)
    )
    ids = np.arange(len(poses))
    colors = [
        fit_corners(
            field,
            images,
            poses,
            ids[ids % 2 != fold],
            1536,
            3,
            3721 + index * 11 + fold,
        )
        for fold in range(2)
    ]
    photo = CrossFitPhoto(field, images, poses, colors, 128, 3721 + 100 + index)
    return patch, photo


def save_scene(path, scene, meta, poses, settings, step, degree):
    model = scene.model
    names = (
        "scene_center",
        "inside_extent",
        "scene_extent",
        "octpath",
        "octlevel",
        "_geo_grid_pts",
        "_sh0",
        "_shs",
        "_corner_sh0",
        "_background_sh",
    )
    state = {name: getattr(model, name).detach().cpu() for name in names}
    state.update(
        active_sh_degree=0,
        quantized=False,
        corner_scene_version=1,
        n_samp_per_vox=model.n_samp_per_vox,
        settings=asdict(settings),
        step=step,
        degree=degree,
        intrinsics=meta["intrinsics"],
        image_size=meta["image_size"],
        frames=[dict(frame, w2c=p.tolist()) for frame, p in zip(meta["frames"], poses)],
    )
    if scene.far is not None:
        state["far_voxels"] = scene.far.state_dict()
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_scene(path):
    from src.sparse_voxel_model import SparseVoxelModel

    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("corner_scene_version") != 1:
        raise ValueError("Expected an SVColor corner scene checkpoint")
    model = SparseVoxelModel(n_samp_per_vox=state["n_samp_per_vox"])
    model.load(str(path))
    scene = CornerScene.__new__(CornerScene)
    scene.model = model
    scene.far = None
    if "far_voxels" in state:
        from src.far_voxels import FarVoxels

        scene.far = FarVoxels.from_state_dict(state["far_voxels"])
    model._corner_sh0 = state["_corner_sh0"].cuda().requires_grad_()
    model._background_sh = state["_background_sh"].cuda().requires_grad_()
    model.grid_pts_param_lst.append("_corner_sh0")
    scene.rebuild()
    return scene, state


@torch.no_grad()
def render_view(scene, pose, k, width, height, degree, chunk=None, *, backend="cpu"):
    c2w = np.linalg.inv(pose)
    outputs = []
    if backend != "cpu":
        size = 262144 if chunk is None else chunk
        rays = camera_directions(k, width, height, scene.field.keys.device)
        tiles = scene.camera_tiles(c2w, k, width, height) if backend == "tile" else None
        for start in range(0, len(rays), size):
            package, _ = scene.render_camera(c2w, rays[start:start + size], degree,
                                             tiles=tiles, first_pixel=start)
            outputs.append(package.cpu().numpy())
        z_factor = rays[:, 2].cpu().numpy()
    else:
        size = 8192 if chunk is None else chunk
        pixel = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1).reshape(-1, 2)
        for start in range(0, len(pixel), size):
            package, _ = scene.render(c2w[None], pixel[None, start:start + size], k, degree)
            outputs.append(package.cpu().numpy())
        ray = np.column_stack(
            ((pixel - k[:2, 2]) / k.diagonal()[:2], np.ones(len(pixel)))
        )
        z_factor = 1 / np.linalg.norm(ray, axis=1)
    output = np.concatenate(outputs)
    # Stored moments are metric ranges along unit rays. Visual depth uses camera z.
    rgb = np.clip(output[:, :3].reshape(height, width, 3), 0, 1)
    alpha = output[:, 5].reshape(height, width)
    depth = (output[:, 6] * z_factor).reshape(height, width)
    return rgb, depth, alpha


def region_mean(value, near):
    """Give each populated image region equal weight regardless of its pixel count."""
    present = torch.stack((near.sum(), (~near).sum()))
    totals = torch.stack(((value * near).sum(), (value * ~near).sum()))
    return (totals / present.clamp_min(1)).sum() / (present > 0).sum().clamp_min(1)


def photometric_loss(rgb, target, near, image_shape, balance_rgb):
    squared_error = (rgb - target).square().mean(1)
    mse = region_mean(squared_error, near) if balance_rgb else squared_error.mean()
    if min(image_shape[1:]) < 3:
        return mse, mse.new_ones(())
    predicted = rgb.reshape(*image_shape, 3).permute(0, 3, 1, 2)
    observed = target.reshape(*image_shape, 3).permute(0, 3, 1, 2)
    mu_p, mu_o = [F.avg_pool2d(value, 3, 1) for value in (predicted, observed)]
    var_p = F.avg_pool2d(predicted.square(), 3, 1) - mu_p.square()
    var_o = F.avg_pool2d(observed.square(), 3, 1) - mu_o.square()
    cov = F.avg_pool2d(predicted * observed, 3, 1) - mu_p * mu_o
    ssim = (
        (2 * mu_p * mu_o + 0.01**2) * (2 * cov + 0.03**2)
        / ((mu_p.square() + mu_o.square() + 0.01**2) * (var_p + var_o + 0.03**2))
    ).mean(1)
    if balance_rgb:
        return mse, region_mean(ssim, near.reshape(image_shape)[:, 1:-1, 1:-1])
    return mse, ssim.mean()


def render_full_image(scene, c2w, rays, degree, chunk, balance_rgb,
                      track_adaptation=False, contribution_priority=False, *, tiles=None):
    def render(batch, first):
        package, segments = scene.render_camera(
            c2w, batch, degree, collect_segment_stats=contribution_priority,
            separate_rgb_gradients=balance_rgb, tiles=tiles, first_pixel=first,
        )
        return package, segments if track_adaptation else None

    if len(rays) <= chunk:
        package, segments = render(rays, 0)
        return package, [(slice(None), segments)] if track_adaptation else []

    outputs, batches = [], []
    # Keep the whole image for SSIM, but recompute ray buffers per batch in backward.
    for start in range(0, len(rays), chunk):
        span = slice(start, start + chunk)
        package, segments = checkpoint(render, rays[span], start, use_reentrant=False,
                                       preserve_rng_state=False)
        outputs.append(package)
        if track_adaptation:
            batches.append((span, segments))
    return torch.cat(outputs, dim=0), batches


def write_preview(out, scene, images, poses, degree, step, *, backend="cpu"):
    w, h = images.width, images.height
    panels = []
    for i in np.unique(np.linspace(0, len(poses) - 1, 4, dtype=int)):
        rgb, depth, alpha = render_view(scene, poses[i], images.k, w, h, degree, backend=backend)
        valid = (alpha > 0.85) & (depth > 0)
        d8 = np.clip(depth / 20 * 255, 0, 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
        depth_color[~valid] = 0
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        xyz = np.stack(
            (
                (u - images.k[0, 2]) * depth / images.k[0, 0],
                (v - images.k[1, 2]) * depth / images.k[1, 1],
                depth,
            ),
            axis=-1,
        )
        normal = np.cross(
            xyz[1:-1, 2:] - xyz[1:-1, :-2], xyz[2:, 1:-1] - xyz[:-2, 1:-1]
        )
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
        normals = np.zeros((h, w, 3), np.uint8)
        normals[1:-1, 1:-1] = np.clip((normal + 1) * 127.5, 0, 255).astype(np.uint8)[
            ..., ::-1
        ]
        normals[~valid] = 0
        panels.append(
            np.concatenate(
                (
                    images.images[i][..., ::-1],
                    (rgb[..., ::-1] * 255).astype(np.uint8),
                    depth_color,
                    normals,
                ),
                axis=1,
            )
        )
    target = out / "mid"
    target.mkdir(exist_ok=True)
    if not cv2.imwrite(str(target / f"{step:06d}.jpg"), np.concatenate(panels)):
        raise OSError("Could not save scene preview")


def train_joint(meta, initial, model, out, settings, *, train_ids, test_ids):
    started = perf_counter()
    images = CameraImages(meta, model._geo_grid_pts.device)
    pose_images = CameraImages.__new__(CameraImages)
    pose_images.k, pose_images.width, pose_images.height = (
        images.k,
        images.width,
        images.height,
    )
    pose_images.images, pose_images.device = images.images[train_ids], images.device
    poses = initial.copy()
    scene = CornerScene(model)
    far_optimizer = None
    if settings.far_voxels:
        from src.far_voxels import FarVoxels

        scene.far = FarVoxels(model)
        far_optimizer = scene.far.optimizer()
    balance_rgb = settings.balance_rgb_regions or settings.far_voxels
    render_backend = settings.full_image_backend if settings.full_image else "cpu"
    rays = load_lidar_rays(meta, 2048, seed=settings.seed)
    lidar = LidarRayField(model, rays, 0.10)
    covered = lidar.covered.nonzero(as_tuple=True)[0]
    optimizer = scene_optimizer(scene)
    contribution_priority = settings.split_priority == "contribution"
    focal = images.k.diagonal()[:2]
    last_adapt = (
        (min(settings.adapt_until, settings.steps) - 1) // settings.adapt_every
        * settings.adapt_every if settings.adapt_every else 0
    )
    if settings.full_image:
        native_rays = camera_directions(images.k, images.width, images.height, images.device)
    else:
        side = 8
        count = max(1, settings.rgb_rays // (side * side))
        offsets = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)
    rng = np.random.default_rng(settings.seed)
    torch_rng = torch.Generator(device="cuda").manual_seed(settings.seed)
    records = []
    priority = torch.zeros(model.num_voxels, device="cuda")
    visits = torch.zeros_like(priority)
    pose_count = 0
    adaptations = []
    last_view = torch.full((model.num_voxels,), -1, device="cuda", dtype=torch.long)
    view_count = torch.zeros(model.num_voxels, device="cuda", dtype=torch.long)
    degree = 0
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "training.jsonl").open("w")
    try:
        order = rng.permutation(train_ids)
        for step in range(1, settings.steps + 1):
            if (step - 1) % len(order) == 0:
                order = rng.permutation(train_ids)
            camera = int(order[(step - 1) % len(order)])
            degree = min(3, step // settings.sh_every)
            c2w = np.linalg.inv(poses[camera])
            track_adaptation = step <= last_adapt
            collect_stats = track_adaptation and contribution_priority
            if settings.full_image:
                image_shape = (1, images.height, images.width)
                observed = images.images[camera].reshape(-1, 3)
                tiles = None
                if render_backend == "tile":
                    tiles = scene.camera_tiles(c2w, images.k, images.width, images.height)
                package, batches = render_full_image(
                    scene, c2w, native_rays, degree, settings.full_image_chunk_rays,
                    balance_rgb, track_adaptation, collect_stats, tiles=tiles,
                )
            else:
                image_shape = (count, side, side)
                centers = rng.integers(
                    (0, 0), (images.width - side + 1, images.height - side + 1), (count, 2)
                )
                pixels = (centers[:, None] + offsets).reshape(-1, 2)
                observed = images.images[camera, pixels[:, 1], pixels[:, 0]]
                package, segments = scene.render(
                    c2w[None], pixels[None], images.k, degree,
                    collect_segment_stats=collect_stats, separate_rgb_gradients=balance_rgb,
                )
                batches = [(slice(None), segments)] if track_adaptation else []
            target = torch.as_tensor(observed, device=images.device).float() / 255
            rgb = package[:, :3]
            near = near_foreground(package)
            mse, ssim = photometric_loss(rgb, target, near, image_shape, balance_rgb)
            sample = torch.randint(
                len(covered),
                (settings.lidar_batch,),
                generator=torch_rng,
                device="cuda",
            )
            lidar_loss = lidar.loss(covered[sample])
            mass = package[:, 5].clamp_min(1e-4)
            variance = (
                package[:, 4] / mass - (package[:, 3] / mass).square()
            ).clamp_min(0)
            support = (package[:, 5].detach() > 0.85).float()
            thickness = (variance * support).sum() / support.sum().clamp_min(1)
            loss = (
                mse
                + 0.02 * (1 - ssim)
                + settings.lidar_weight * lidar_loss
                + settings.thickness_weight * thickness
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite joint loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            if far_optimizer is not None:
                far_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if far_optimizer is not None:
                far_optimizer.step()
            if batches:
                with torch.no_grad():
                    ray_error = (rgb - target).square().mean(1)
                    for span, segments in batches:
                        ray_offsets, leaves = segments[:2]
                        leaf_tensor = torch.as_tensor(leaves, device=images.device, dtype=torch.long)
                        segment_counts = torch.as_tensor(ray_offsets, device=images.device).diff()
                        weights = ray_error[span].repeat_interleave(segment_counts, output_size=len(leaves))
                        if contribution_priority:
                            mass, range_m = segments[2].unbind(1)
                            if settings.full_image:
                                z_factor = native_rays[span, 2].to(mass.dtype)
                            else:
                                image_xy = (pixels - images.k[:2, 2]) / focal
                                z_factor = torch.as_tensor(
                                    1 / np.sqrt(1 + np.sum(image_xy**2, axis=1)),
                                    device=mass.device, dtype=mass.dtype,
                                )
                            z_factor = z_factor.repeat_interleave(segment_counts, output_size=len(leaves))
                            camera_z = (range_m * z_factor).clamp_min(0.05)
                            span_px = float(focal.mean()) * model.vox_size.flatten()[leaf_tensor] / camera_z
                            weights *= mass * torch.log1p(span_px / 2)
                        priority.index_add_(0, leaf_tensor, weights)
                        visits.index_add_(0, leaf_tensor, torch.ones_like(weights))
                        unique = leaf_tensor.unique()
                        distinct = last_view[unique] != camera
                        view_count[unique] = (view_count[unique] + distinct).clamp_max(2)
                        last_view[unique] = camera
            if step % settings.pose_every == 0 or step == settings.steps:
                density_version = model._geo_grid_pts._version
                patch, photo = pose_round(
                    scene, pose_images, poses[train_ids], initial[train_ids], pose_count
                )
                updated, history = solve_pose_system(
                    poses[train_ids],
                    initial[train_ids],
                    patch,
                    photo,
                    settings.pose_steps,
                )
                poses[train_ids] = updated
                if density_version != model._geo_grid_pts._version:
                    raise RuntimeError("Density changed within the camera block")
                records.append(
                    dict(step=step, history=history, patches=patch.patch_count)
                )
                pose_count += 1
                # Persist current camera state throughout the alternating loop.
                from src.dataloader.pose_inputs import write_camera_table

                write_camera_table(
                    out / "pose_final.txt",
                    [dict(f, w2c=p) for f, p in zip(meta["frames"], poses)],
                )
            split = 0
            if (
                settings.adapt_every
                and step % settings.adapt_every == 0
                and step < min(settings.adapt_until, settings.steps)
            ):
                supported = torch.zeros(
                    model.num_voxels, device="cuda", dtype=torch.bool
                )
                supported[lidar.leaves[lidar.in_band].long()] = True
                eligible = (
                    supported
                    & (visits > 0)
                    & (view_count >= 2)
                    & (model.octlevel.flatten() < MAX_NUM_LEVELS)
                )
                candidates = eligible.nonzero(as_tuple=True)[0]
                split = min(
                    int(model.num_voxels * settings.split_fraction),
                    len(candidates),
                    max(0, (settings.max_voxels - model.num_voxels) // 7),
                )
                if split:
                    score = (priority / visits.clamp_min(1))[candidates]
                    mask = torch.zeros(
                        model.num_voxels, device="cuda", dtype=torch.bool
                    )
                    mask[candidates[score.topk(split).indices]] = True
                    old_voxels = model.num_voxels
                    optimizer = subdivide(scene, optimizer, mask)
                    adaptations.append(
                        dict(
                            step=step,
                            split_parents=split,
                            before=old_voxels,
                            after=model.num_voxels,
                        )
                    )
                    lidar = LidarRayField(model, rays, 0.10)
                    covered = lidar.covered.nonzero(as_tuple=True)[0]
                priority = torch.zeros(model.num_voxels, device="cuda")
                visits = torch.zeros_like(priority)
                last_view = torch.full(
                    (model.num_voxels,), -1, device="cuda", dtype=torch.long
                )
                view_count = torch.zeros(
                    model.num_voxels, device="cuda", dtype=torch.long
                )
            if step % 100 == 0 or step == settings.steps:
                record = dict(
                    step=step,
                    loss=float(loss),
                    rgb_mse=float(mse),
                    rgb_pixels=len(target),
                    lidar_nll=float(lidar_loss),
                    thickness=float(thickness),
                    degree=degree,
                    voxels=model.num_voxels,
                    pose_updates=pose_count,
                    split_parents=split,
                    seconds=perf_counter() - started,
                )
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(record, flush=True)
            if step % 1000 == 0 or step == settings.steps:
                save_scene(out / "scene.pt", scene, meta, poses, settings, step, degree)
                write_preview(out, scene, images, poses, degree, step, backend=render_backend)
        heldout = []
        if len(test_ids):
            target_dir = out / "test"
            target_dir.mkdir()
            for i in test_ids:
                rgb, _, _ = render_view(
                    scene, poses[i], images.k, images.width, images.height, degree,
                    backend=render_backend,
                )
                target = images.images[i].astype(float) / 255
                mse = float(np.mean((rgb - target) ** 2))
                heldout.append(
                    dict(frame=int(i), psnr_db=float(-10 * np.log10(max(mse, 1e-10))))
                )
                cv2.imwrite(
                    str(target_dir / f"{i:06d}.png"),
                    (rgb[..., ::-1] * 255).astype(np.uint8),
                )
        # LiDAR validation uses scans outside the training split.
        independent = load_lidar_rays(
            meta, 512, split="test", max_scans=32, seed=settings.seed
        )
        geometry_metrics = LidarRayField(model, independent, 0.10).measure()
        report = dict(
            settings=asdict(settings),
            pose_updates=records,
            adaptations=adaptations,
            far_voxel_count=scene.far.model.num_voxels if scene.far is not None else 0,
            train_frames=train_ids.tolist(),
            test_frames=test_ids.tolist(),
            heldout=heldout,
            independent_lidar=geometry_metrics,
            seconds=perf_counter() - started,
        )
        (out / "joint.json").write_text(json.dumps(report, indent=2) + "\n")
        return poses, report
    finally:
        log.close()


@torch.no_grad()
def export_mesh(scene, meta, poses, train_ids, degree, destination, voxel_size=0.03):
    """Fuse confident median depths into a metric colored TSDF surface."""
    import open3d as o3d

    k = np.asarray(meta["intrinsics"])
    w, h = meta["image_size"]
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    )
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=voxel_size * 5,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    # Full-resolution rendering is chunked so memory stays independent of image area.
    for i in train_ids[::8]:
        rgb, depth, alpha = render_view(scene, poses[i], k, w, h, degree)
        depth = np.where(
            (alpha > 0.85) & (depth > 0.1) & (depth < 30), depth, 0
        ).astype(np.float32)
        image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(
                np.ascontiguousarray(np.clip(rgb * 255, 0, 255).astype(np.uint8))
            ),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=30.0,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(image, intrinsic, poses[i])
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    if not len(mesh.triangles):
        raise ValueError("The learned field did not yield a surface for TSDF fusion")
    if not o3d.io.write_triangle_mesh(str(destination), mesh):
        raise OSError(f"Could not save {destination}")
    return dict(
        vertices=len(mesh.vertices),
        triangles=len(mesh.triangles),
        voxel_size_m=voxel_size,
        method="median_depth_tsdf",
        integrated_views=len(train_ids[::8]),
    )
