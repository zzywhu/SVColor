"""Color and reproject dense LiDAR clouds using native EasyColor frames."""
import ctypes
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from src.dataloader.reader_easycolor import associate, read_trajectory, read_xyz, timestamp_files


POINT = np.dtype([("xyz", "<f4", 3), ("rgb", "<u4"), ("source", "<i4")])


def header(n):
    return (
        f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb source_frame\nSIZE 4 4 4 4 4\n"
        f"TYPE F F F U I\nCOUNT 1 1 1 1 1\nWIDTH {n:10d}\nHEIGHT 1\n"
        f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n:10d}\nDATA binary\n"
    ).encode()


def read_cloud(path):
    with path.open("rb") as f:
        while True:
            s = f.readline()
            if not s:
                raise ValueError(path)
            if s.startswith(b"DATA binary"):
                break
        return np.memmap(path, mode="r", dtype=POINT, offset=f.tell())


def read_image(meta, index):
    if meta.get("image_domain") == "rectified_pinhole":
        from src.dataloader.reader_easycolor import manifest_image
        return manifest_image(meta,index)
    src = Path(meta["source"])
    image_path = Path(meta["frames"][index]["image"])
    rectified = src / "all_image_undist" / image_path.name
    image = cv2.imread(str(rectified if rectified.is_file() else image_path))
    if image is None or list(image.shape[1::-1]) != meta["image_size"]:
        raise ValueError(image_path)
    return image


@njit(cache=True)
def project_source(xyz, pose, k, h, w):
    zbuf = np.full(h * w, np.inf, np.float32)
    index = np.full(h * w, -1, np.int32)
    for i in range(len(xyz)):
        x, y, z = xyz[i]
        qz = pose[2, 0] * x + pose[2, 1] * y + pose[2, 2] * z + pose[2, 3]
        if qz <= 1e-6:
            continue
        qx = pose[0, 0] * x + pose[0, 1] * y + pose[0, 2] * z + pose[0, 3]
        qy = pose[1, 0] * x + pose[1, 1] * y + pose[1, 2] * z + pose[1, 3]
        u = int(np.floor(k[0, 0] * qx / qz + k[0, 2] + 0.5))
        v = int(np.floor(k[1, 1] * qy / qz + k[1, 2] + 0.5))
        if 0 <= u < w and 0 <= v < h:
            j = v * w + u
            if qz + 1e-6 < zbuf[j]:
                index[j], zbuf[j] = i, qz
    pix = np.flatnonzero(index >= 0)
    return pix, index[pix]


def load_world_scans(meta, trajectory_paths, *, full_capture=False):
    """Load the fixed, SOR-filtered map once; retain scan timestamps for legacy users."""
    src = Path(meta["source"])
    cameras = meta["frames"]
    ts = np.array([f["timestamp"] for f in cameras])
    scans = timestamp_files(src / "all_pcd_body", {".pcd", ".ply", ".npy", ".npz"})
    times = np.array([t for t, _ in scans])
    ids = (np.arange(len(scans)) if full_capture else
           np.flatnonzero((times >= ts[0] - 0.5) & (times <= ts[-1] + 0.5)))
    if not len(ids):
        raise ValueError("No LiDAR scans overlap the camera sequence")
    tolerance = meta.get("preparation", {}).get("tolerance", .15)
    transforms = {}
    for path in dict.fromkeys(Path(p) for p in trajectory_paths):
        timestamps, body = read_trajectory(path)
        matched, _, _ = associate(times[ids], timestamps, tolerance)
        transforms[path] = body[matched]

    def world_scan(index):
        path = scans[ids[index]][1]
        b = read_xyz(path)
        if not len(b) and path.suffix.lower() in {'.pcd','.ply'}:
            # Open3D can return an empty array after transient drive read errors.
            import time
            for delay in (.25, 1., 3.):
                time.sleep(delay)
                b = read_xyz(path)
                if len(b):
                    break
            if not len(b):
                raise OSError(f'Empty or unreadable scan during coloring: {path}')
        # EasyColor DatasetIO applies per-scan statistical outlier removal.
        if len(b) >= 21:
            dist = cKDTree(b).query(b, k=21)[0][:, 1:].mean(1)
            b = b[dist <= dist.mean() + dist.std(ddof=1)]
        return tuple((b @ body[index, :3, :3].T + body[index, :3, 3]).astype(np.float32)
                     for body in transforms.values())

    with ThreadPoolExecutor(max_workers=8) as pool:
        clouds = dict(zip(transforms, zip(*pool.map(world_scan, range(len(ids))))))
    print("geometry ready", len(ids), sum(map(len, next(iter(clouds.values())))), flush=True)
    return times[ids],clouds


def build_clouds(directory, meta, poses, train_ids, *, lidar_trajectories=None):
    """Legacy EasyColor raw-point coloring; formal RGB-D evaluation uses depth maps."""
    from contextlib import ExitStack
    src=Path(meta['source']);cameras=meta['frames']
    ts=np.asarray([f['timestamp'] for f in cameras]);k=np.asarray(meta['intrinsics'])
    if np.any(meta['distortion']):raise ValueError('Expected rectified images and zero distortion')
    w,h=meta['image_size'];lidar_trajectories=lidar_trajectories or {}
    trajectory_paths={name:Path(lidar_trajectories.get(name,src/'lidar_poses.txt')) for name in poses}
    times,clouds=load_world_scans(meta,trajectory_paths.values())
    counts = {name: 0 for name in poses}
    with ExitStack() as stack:
        files = {
            name: stack.enter_context((directory / f"{name}.pcd").open("xb"))
            for name in poses
        }
        for f in files.values():
            f.write(header(0))
        for i in train_ids:
            selected = np.flatnonzero(abs(times - ts[i]) <= 0.5)
            if not len(selected):
                continue
            local = {path: np.concatenate([world[j] for j in selected]) for path, world in clouds.items()}
            image = read_image(meta, i).reshape(-1, 3)
            for name, p in poses.items():
                xyz = local[trajectory_paths[name]]
                pix, point = project_source(xyz, p[i], k, h, w)
                data = np.empty(len(point), POINT)
                data["xyz"] = xyz[point]
                b, g, r = image[pix].astype(np.uint32).T
                data["rgb"] = (255 << 24) | (r << 16) | (g << 8) | b
                data["source"] = i
                data.tofile(files[name])
                counts[name] += len(data)
        for name, f in files.items():
            f.seek(0)
            f.write(header(counts[name]))
    print("colored samples", counts, flush=True)
    return counts


@njit(cache=True)
def densify(indices, colors, h, w):
    valid = indices != np.uint32(4294967295)
    pixels = np.zeros((h * w, 3), np.uint8)
    for j in range(len(indices)):
        if valid[j]:
            col = colors[indices[j]]
            for c in range(3):
                pixels[j, c] = (col >> (8 * c)) & 255
    pixels = pixels.reshape(h, w, 3)
    mask = valid.reshape(h, w)
    for _ in range(2):
        prev = mask.copy()
        for v in range(1, h - 1):
            for u in range(1, w - 1):
                if prev[v, u]:
                    continue
                n = b = g = r = 0
                for y in range(v - 1, v + 2):
                    for x in range(u - 1, u + 2):
                        if prev[y, x]:
                            n += 1
                            b += int(pixels[y, x, 0])
                            g += int(pixels[y, x, 1])
                            r += int(pixels[y, x, 2])
                if n:
                    pixels[v, u, 0] = b // n
                    pixels[v, u, 1] = g // n
                    pixels[v, u, 2] = r // n
                    mask[v, u] = True
    return pixels, mask


@njit(cache=True)
def masked_psnr(gt, pred, mask, n):
    sse = 0.0
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if not mask[y, x]:
                continue
            a = gt[y, x]
            b = pred[y, x]
            for c in range(3):
                delta = float(a[c]) - float(b[c])
                sse += delta * delta
    return 10 * np.log10(255.0**2 / max(1.0e-8, sse / (3 * n)))


class PointProjector:
    """One packed depth/index buffer for source visibility and query rendering."""
    def __init__(self, w, h):
        import shutil
        import subprocess
        import tempfile
        import torch

        self.torch = torch
        self.w, self.h = w, h
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        major, minor = torch.cuda.get_device_capability()
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp, "project.so")
            subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    f"-arch=sm_{major}{minor}",
                    str(
                        Path(__file__).resolve().parents[1]
                        / "cuda/src/colored_point_eval.cu"
                    ),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            self.lib = ctypes.CDLL(str(lib))
        self.launch = self.lib.project_colored
        ptr, num = ctypes.c_void_p, ctypes.c_int
        self.launch.argtypes = [ptr, ptr, num, ptr, num, num, num, num, ptr, ptr]
        self.buffer = torch.empty((w * h,), dtype=torch.int64, device="cuda")

    def project(self, xyz, matrix, sources=None, first=0, last=0):
        torch = self.torch
        p = torch.tensor(matrix, device="cuda", dtype=torch.float64)
        self.buffer.fill_(-1)
        err = self.launch(
            xyz.data_ptr(),
            sources.data_ptr() if sources is not None else None,
            len(xyz),
            p.data_ptr(),
            self.w,
            self.h,
            first,
            last,
            self.buffer.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"Projection kernel error {err}")
        indices = self.buffer.to(torch.int32).cpu().numpy().view(np.uint32)
        return indices


class CloudRenderer(PointProjector):
    def __init__(self, out, methods, w, h):
        super().__init__(w, h)
        torch = self.torch
        self.clouds = {}
        for name in methods:
            cloud = read_cloud(out / f"{name}.pcd")
            self.clouds[name] = (
                torch.tensor(cloud["xyz"].copy(), device="cuda"),
                torch.tensor(cloud["source"].copy(), device="cuda"),
                cloud["rgb"].copy(),
            )

    def render(self, name, matrix, first, last):
        xyz, sources, colors = self.clouds[name]
        indices = self.project(xyz, matrix, sources, first, last)
        return densify(indices, colors, self.h, self.w)


def evaluate_pose_pair(directory, meta, initial, final, *, train_ids, test_ids):
    """Color from training views and score both clouds on the same held-out cameras."""
    import csv
    import json
    from tempfile import TemporaryDirectory

    poses = {"initial": initial, "final": final} if len(test_ids) else {"final": final}
    times = np.array([frame["timestamp"] for frame in meta["frames"]])
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Frame timestamps must be strictly increasing")
    if not np.array_equal(
        np.sort(np.concatenate((train_ids, test_ids))), np.arange(len(times))
    ):
        raise ValueError("Training and held-out frames must be a disjoint partition")
    w, h = meta["image_size"]
    k = np.asarray(meta["intrinsics"])
    eval_dir = directory / "eval"
    eval_dir.mkdir()
    selected = set()
    if len(test_ids):
        # Nearest held-out frame to the temporal midpoint of each quarter.
        test_times = times[test_ids]
        samples = (
            test_times[0] + (test_times[-1] - test_times[0]) * (np.arange(4) + 0.5) / 4
        )
        selected = set(
            test_ids[np.abs(test_times[:, None] - samples).argmin(axis=0)].tolist()
        )
    panels, rows = [], []
    with TemporaryDirectory(dir=directory) as work:
        work = Path(work)
        build_clouds(work, meta, poses, train_ids)
        if len(test_ids):
            renderer = CloudRenderer(work, poses, w, h)
        for i in test_ids:
            gt = read_image(meta, i)
            camera = np.r_[initial[i, :3].ravel(), k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
            views, masks = [], []
            for name in poses:
                im, mask = renderer.render(name, camera, int(i), int(i) + 1)
                views.append(im)
                masks.append(mask)
            mask = masks[0] & masks[1]
            n = int(mask.sum())
            scores = (
                [masked_psnr(gt, im, mask, n) for im in views]
                if n > 100
                else [None, None]
            )
            delta = scores[1] - scores[0] if n > 100 else None
            rows.append(
                dict(
                    frame=i,
                    timestamp=times[i],
                    common_pixels=n,
                    common_coverage=n / (w * h),
                    initial_psnr_db=scores[0],
                    final_psnr_db=scores[1],
                    gain_db=delta,
                )
            )
            if i in selected:
                panel = np.zeros((h + 40, 3 * w, 3), np.uint8)
                panel[40:] = np.concatenate([gt, *views], axis=1)
                for column, label in enumerate(("Original", "Initial", "Final")):
                    label = f"Frame {i} | {label}"
                    if column:
                        value = scores[column - 1]
                        label += f" | {value:.2f} dB" if value is not None else " | N/A"
                    cv2.putText(
                        panel,
                        label,
                        (column * w + 8, 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                panels.append(panel)
        (work / "final.pcd").rename(directory / "colored_cloud.pcd")
    if rows:
        with (eval_dir / "per_frame.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if panels and not cv2.imwrite(
        str(eval_dir / "reprojection.jpg"),
        np.concatenate(panels),
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    ):
        raise OSError("Could not save reprojection montage")
    valid = [row for row in rows if row["gain_db"] is not None]
    summary = dict(
        status="scored" if rows else "no_heldout_frames",
        source_frames=len(train_ids),
        source_frame_indices=list(map(int, train_ids)),
        evaluated_frame_indices=list(map(int, test_ids)),
        frames=len(rows),
        valid_frames=len(valid),
        source_exclusion_seconds=0,
        minimum_common_pixels=101,
        preview_frames=sorted(selected),
        mean_common_coverage=float(np.mean([r["common_coverage"] for r in rows]))
        if rows
        else None,
    )
    for key in ("initial_psnr_db", "final_psnr_db", "gain_db"):
        summary[key] = float(np.mean([row[key] for row in valid])) if valid else None
    (eval_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
