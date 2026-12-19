"""Native PNG diagnostics for frozen-density BA and measured returns."""
import cv2
import numpy as np
import torch
from src.field_coloring import MIN_TRANSMITTANCE, MIN_TERMINATION_MASS
from src.rig_results import tile
from src.normal_visualization import range_bgr


def write(path, array):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(path), array):
        raise IOError(path)


class Sight:
    """One point per populated pixel, ranked by range for visualization only."""

    def __init__(self, w, h):
        self.dist = np.full((h, w), np.inf)
        self.v = np.zeros((h, w, 2), np.float32)
        self.hidden = np.zeros((h, w), bool)

    def __call__(self, pix, r, vh):
        y, x = [t.cpu().numpy() for t in pix]
        d, a = r.cpu().numpy(), vh.cpu().numpy()
        np.minimum.at(self.dist, (y, x), d)
        hit = d == self.dist[y, x]
        self.v[y[hit], x[hit]] = a[hit]
        occult = a[:, 0] <= MIN_TRANSMITTANCE
        self.hidden[y[occult], x[occult]] = True

    def panel(self, gt):
        ok = np.isfinite(self.dist)
        t, m = self.v.transpose(2, 0, 1)

        def heat(x):
            image = cv2.applyColorMap(
                np.uint8(255 * x.clip(0, 1)), cv2.COLORMAP_VIRIDIS
            )
            image[~ok] = 0
            return image

        gate = np.zeros_like(gt)
        gate[ok] = (96, 135, 239)
        gate[ok & (t > MIN_TRANSMITTANCE)] = (57, 199, 241)
        gate[ok & (t > MIN_TRANSMITTANCE) & (m > MIN_TERMINATION_MASS)] = (130, 173, 26)
        hidden = gt.copy()
        hidden[self.hidden] = (
            0.25 * gt[self.hidden] + 0.75 * np.array([143, 56, 219])
        ).astype("uint8")
        return [gt, heat(t), heat(m), gate, hidden]


@torch.no_grad()
def render_view(field, pose, grid, shape, k, dc, detail=None, geo=None):
    """Render the current corner fit with the same support mask as the PNG previews."""
    from src.corner_ray_pose import camera_rays
    from src.corner_scene import ray_intervals

    h, w = shape
    world = np.linalg.inv(pose[None])
    colors = []
    ranges = []
    normals = []
    for a in range(0, len(grid), 8192):
        o, d = camera_rays(world, grid[None, a : a + 8192], k)
        intervals = ray_intervals(field, o, d)
        o, d = [
            torch.as_tensor(x, device=dc.device, dtype=dc.dtype) for x in (o, d)
        ]
        interp, weights, tr = field.quadrature(o, d, intervals)
        _, idx, leaf = intervals
        c = interp @ dc[field.keys[leaf]]
        rgb = torch.full_like(o, 0.5).index_add_(
            0, idx, (weights[..., None] * c).sum(1)
        )
        if detail is not None:
            r, keys, coef = detail.lift(idx, leaf, interp, weights)
            offset = field.model._geo_grid_pts.numel()
            rgb.index_add_(0, r, (coef[..., None] * dc[keys + offset]).sum(1))
        rgb[tr >= 0.06] = 0
        colors.append((rgb.clamp(0, 1) * 255).round().byte().cpu().numpy())
        if geo is not None:
            z = torch.zeros_like(tr)
            n = torch.zeros_like(o)
            if len(leaf):
                pkg = geo.integrate(o, d)
                z, n = pkg["depth"], pkg["normal"]
                n = torch.where((n * d).sum(1, keepdim=True) > 0, -n, n)
            valid = (tr < 0.06) & (z > 0.5) & (z <= 30)
            ranges.append(torch.where(valid, z, 0.0).cpu())
            normals.append(torch.where(valid[:, None], n * 0.5 + 0.5, 0.0).cpu())
    bgr = np.concatenate(colors).reshape(h, w, 3)[:, :, ::-1].copy()
    if geo is None:
        return bgr, None, None
    z = torch.cat(ranges).reshape(h, w)
    normal = (
        (torch.cat(normals).reshape(h, w, 3).clamp(0, 1) * 255)
        .byte()
        .numpy()[:, :, ::-1]
    )
    return bgr, z, normal


@torch.no_grad()
def preview(out, step, views, train, images, poses, k, field, geo, dc, *, final_step=None,
            detail=None, display_size=None):
    """One row per view, with the same-scale target left and the SH0 refit right."""

    rows = []
    geometry = []
    h, w = images[np.searchsorted(train, views[0])].shape[:2]
    grid = np.indices((h, w))[::-1].reshape(2, -1).T.copy()
    for frame in views:
        j = np.searchsorted(train, frame)
        gt = np.clip(np.rint(images[j]), 0, 255).astype(np.uint8)
        bgr, z, normal = render_view(field, poses[j], grid, (h, w), k, dc, detail,
                                     geo if step == final_step else None)
        if display_size is not None and tuple(display_size) != (w, h):
            # Resize independently so interpolation never mixes GT and prediction.
            gt = cv2.resize(gt, tuple(display_size), interpolation=cv2.INTER_LINEAR)
            bgr = cv2.resize(bgr, tuple(display_size), interpolation=cv2.INTER_LINEAR)
        rows.append(np.hstack((gt, bgr)))
        if step == final_step:
            geometry.append(
                np.hstack(
                    [
                        tile(gt, f"Train {frame:03d}"),
                        tile(range_bgr(z, z > 0), "Median range  /  0.5 to 30 m"),
                        tile(normal, "Density normal  /  world"),
                        tile(bgr, "Corner SH0  /  refit"),
                    ]
                )
            )
    write(out / f"{step:03d}.png", np.vstack(rows))
    if geometry:
        write(out / "geometry.png", np.vstack(geometry))


def visibility(out, diagnostics, images, train):
    panels = []
    for i, d in diagnostics.items():
        tiles = d.panel(images[np.searchsorted(train, i)])
        labels = [
            f"Train {i:03d}",
            "Transmittance",
            "Termination mass",
            "Pass / weak / blocked",
            "Occluded returns",
        ]
        panels.append(np.hstack([tile(im, label) for im, label in zip(tiles, labels)]))
    write(out / "visibility.png", np.vstack(panels))


def progress(out, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    second = ("tie", "Rig consistency cost") if "tie" in records[0] else (
        "photo_cost", "Appearance cost"
    )
    for ax, key, label in zip(
        axes,
        ["audit_db", second[0]],
        ["Training-view audit pixels (dB)", second[1]],
    ):
        ax.plot(
            [r["round"] for r in records], [r.get(key, np.nan) for r in records], color="#087c77"
        )
        if records[-1]["phase"] in ("detail", "joint"):
            first = next(r for r in records if r["phase"] in ("detail", "joint"))
            name = "SH0 refinement" if first["phase"] == "detail" else "Joint refinement"
            ax.axvline(first["round"]-1, ls="--", lw=1, color="#cc591d", label=name)
            ax.legend(frameon=False)
        ax.set(xlabel="BA round", title=label)
        ax.grid(alpha=0.2)
    fig.savefig(out / "convergence.png", dpi=180)
    plt.close(fig)


def comparison_plots(root, *, joint=True, refined=False):
    """Read the exact per-view score rows and the final two rig snapshots."""
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    with np.load(root / "corner_ba/rig.npz") as initial, np.load(
        root / "rig.npz"
    ) as final:
        ids = final["train_ids"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3), layout="constrained")
        start = initial["poses"] if joint or refined else np.load(root / "original/poses.npy")
        p, q = np.linalg.inv(start[ids]), np.linalg.inv(final["poses"][ids])
        displacement = 100 * np.linalg.norm((p - q)[:, :3, 3], axis=1)
        angle = np.rad2deg(Rotation.from_matrix(
            q[:, :3, :3] @ p[:, :3, :3].transpose(0, 2, 1)
        ).magnitude())
        for ax, y, unit in zip(axes, [displacement, angle], ["Translation (cm)", "Rotation (deg)"]):
            ax.plot(ids, y, lw=1, color="#087c77")
            ax.set(xlabel="Camera frame", ylabel=unit)
            ax.grid(alpha=0.2)
        phase = "SH0 refinement" if refined else "joint refinement" if joint else "corner BA"
        fig.suptitle(f"Camera pose updates during {phase}")
        fig.savefig(root / "mid/pose_updates.png", dpi=180)
        plt.close(fig)
    with (root / "results/reprojection_per_frame.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(12, 5), layout="constrained", sharex=True)
    for j, (before, after, label) in enumerate(
        [
            ("corner_ba", "lidar", "Refined vs. coarse BA") if refined
            else ("corner_ba", "lidar", "Joint refinement vs. Corner BA") if joint
            else ("original", "lidar", "Corner BA vs. input"),
            ("lidar", "field", "Density guidance vs. Z-buffer"),
        ]
    ):
        for ax, key, unit in zip(
            axes[:, j], ["psnr_common_db", "ssim_common"], ["Δ PSNR (dB)", "Δ SSIM"]
        ):
            x, y = [], []
            for row in rows:
                a, b = row[before + "_" + key], row[after + "_" + key]
                if a and b:
                    x.append(int(row["frame"]))
                    y.append(float(b) - float(a))
            ax.bar(x, y, color=["#087c77" if v >= 0 else "#cc591d" for v in y], width=5)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_ylabel(unit)
        axes[0, j].set_title(label)
        axes[1, j].set_xlabel("Held-out frame")
    fig.savefig(root / "results/per_view.png", dpi=180)
    plt.close(fig)


class ReprojectionPanels:
    """Collect native crops and a common-mask RGB MAE map from the scored frames."""

    def __init__(self, sequence, *, joint=True, refined=False):
        self.sequence = sequence
        self.joint = joint
        self.refined = refined
        self.crops = []
        self.errors = []

    def __call__(self, frame, gt, names, views, masks):
        h, w = gt.shape[:2]
        titles = {
            "original": "Input",
            "corner_ba": "Coarse BA" if self.refined else "Corner BA",
            "lidar": "Refined BA" if self.refined else "Joint BA" if self.joint else "Corner BA",
            "field": "Density color",
        }
        shared = np.logical_and.reduce(masks)
        errors = [tile(gt, f"Frame {frame:03d}")]
        for name, im in zip(names, views):
            mae = cv2.absdiff(gt, im).mean(axis=2)
            heat = cv2.applyColorMap(
                (mae.clip(0, 60) * (255 / 60)).astype(np.uint8), cv2.COLORMAP_INFERNO
            )
            heat[~shared] = 0
            errors.append(tile(heat, titles[name] + "  /  MAE 0-60"))
        self.errors.append(np.hstack(errors))
        boxes = [(w // 4, h // 4, w // 2, h // 2)]
        if self.sequence == "Campus_obj" and (w, h) == (750, 750):
            boxes = {
                0: [(210, 192, 330, 270), (210, 473, 330, 270)],
                136: [(326, 317, 330, 270)],
            }.get(frame, [])
        for x, y, width, height in boxes:
            self.crops.append(
                np.hstack(
                    [
                        tile(im[y : y + height, x : x + width], label)
                        for im, label in zip(
                            [gt, *views],
                            [f"Frame {frame:03d}", *[titles[n] for n in names]],
                        )
                    ]
                )
            )

    def save(self, folder):
        write(folder / "reprojection_error.png", np.vstack(self.errors))
        if self.crops:
            write(folder / "detail.png", np.vstack(self.crops))
