"""Compact RGB replay, one row per view, streamed directly to a GIF."""
import ctypes
from pathlib import Path

import cv2
import numpy as np
import torch
from numba import njit
from numba.typed import List
from PIL import GifImagePlugin, Image

from src.colored_cloud import PointProjector, densify, load_world_scans
from src.lidar_coloring import scan_windows


GIF_TILE_EDGE = 320


def replay_size(width, height):
    scale = min(1.0, GIF_TILE_EDGE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def replay_views(test, previews, images=None):
    """Snap the three preview rows to distinct coloring holdouts in time order."""
    ids = np.unique(test)
    if not len(ids):
        raise ValueError("BA replay needs coloring holdouts")
    if len(ids) <= 3:
        return ids.tolist()
    rows = []
    for i, view in enumerate(previews):
        # Reserve enough distinct holdouts for the remaining rows.
        options = ids[: len(ids) - (len(previews) - i - 1)]
        index = np.argmin(np.abs(options - view))
        rows.append(int(options[index]))
        ids = ids[index + 1 :]
    if images is not None and len(rows) == 3:
        # A return trip can put the last preview back at the first storefront.
        # Compare it to a view halfway along the return leg, for display only.
        a, b, c = rows
        other = [int(v) for v in test if b < v < c]
        if other:
            alt = min(other, key=lambda v: abs(2 * v - b - c))

            def thumbnail(i):
                return cv2.resize(images[i], (48, 32), interpolation=cv2.INTER_AREA)

            anchors = [thumbnail(a), thumbnail(b)]

            def novelty(i):
                candidate = thumbnail(i)
                return min(cv2.norm(candidate, ref, cv2.NORM_L1) for ref in anchors)

            rows[-1] = max((c, alt), key=novelty)
    return rows


class GifStream:
    """Refresh all three columns on a reference change, otherwise stream only two."""

    def __init__(self, path, reference, frame, previous=None):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.views = [int(v) for v in np.atleast_1d(frame)]
        self.shape = reference.shape
        height, width = self.shape[:2]
        if height % len(self.views):
            raise ValueError("Expected equal-height BA replay rows")
        self.size = replay_size(width, height // len(self.views))
        self.offset = 0
        self.step = 0
        if previous:
            if previous.get("gif_views", [previous.get("gif_view")]) != self.views:
                raise ValueError("BA replay view changed across restart")
            self.step = previous["round"]
            self.offset = previous["gif_bytes"]
            if self.path.stat().st_size < self.offset:
                raise ValueError("Truncated BA replay checkpoint")
            with Image.open(self.path) as first:
                if first.size == (3 * width, height):
                    # Older runs wrote native-size frames. Keep their canvas.
                    self.size = (width, height // len(self.views))
                if first.size != (3 * self.size[0], len(self.views) * self.size[1]):
                    raise ValueError("BA replay size changed across restart")
                self.palette = Image.new("P", (1, 1))
                self.palette.putpalette(first.getpalette())
        self.reference = self._column(reference)
        self.refresh = not self.offset

    def set_reference(self, reference):
        """Schedule one full-canvas frame at a pyramid boundary."""
        self.reference = self._column(reference)
        self.refresh = True

    def _column(self, column):
        if column.shape != self.shape:
            raise ValueError("Expected equal-size BA replay columns")
        if column.shape[1] == self.size[0] and column.shape[0] == self.size[1] * len(
            self.views
        ):
            return column
        return np.vstack(
            [
                cv2.resize(tile, self.size, interpolation=cv2.INTER_AREA)
                for tile in np.vsplit(column, len(self.views))
            ]
        )

    def append(self, step, render, projection):
        if step != self.step + 1:
            raise ValueError("Nonconsecutive BA replay frames")
        cols = [self._column(render), self._column(projection)]
        if self.refresh:
            cols.insert(0, self.reference)
        image = Image.fromarray(np.hstack(cols)[:, :, ::-1].copy())
        if not self.offset:
            # One palette avoids color flicker. Only the palette fit uses a subsample.
            sample = image.copy()
            sample.thumbnail((1024, 512))
            self.palette = sample.quantize(colors=256)
        indexed = image.quantize(palette=self.palette, dither=Image.Dither.NONE)
        with self.path.open("r+b" if self.offset else "wb") as stream:
            if not self.offset:
                header, _ = GifImagePlugin.getheader(indexed, info={"loop": 0})
                stream.writelines(header)
            else:
                stream.seek(self.offset)
            offset = (0 if self.refresh else self.size[0], 0)
            stream.writelines(
                GifImagePlugin.getdata(indexed, offset=offset, duration=100, disposal=1)
            )
            self.offset = stream.tell()
            stream.write(b";")
            stream.truncate()
        self.step = step
        self.refresh = False
        if len(self.views) == 1:
            return dict(gif_view=self.views[0], gif_bytes=self.offset)
        return dict(gif_views=self.views, gif_bytes=self.offset)


@njit(cache=True)
def _source_rgb(images, selections):
    colors = np.zeros(len(selections), np.uint32)
    for j in range(len(selections)):
        frame, pixel = selections[j]
        b, g, r = images[frame][pixel]
        colors[j] = (r << 16) | (g << 8) | b
    return colors


class LiveProjection(PointProjector):
    """Same per-exposure z-buffer, nearest visible view and fill as direct coloring."""

    def __init__(self, meta, trajectory, images, sources):
        super().__init__(*meta["image_size"])
        times, scans = load_world_scans(meta, [trajectory], full_capture=True)
        parts = scans[trajectory]
        ends = np.cumsum([0] + [len(part) for part in parts])
        self.xyz = torch.as_tensor(
            np.concatenate(parts), device="cuda", dtype=torch.float32
        )
        if not len(self.xyz) or len(self.xyz) >= 2**31:
            raise ValueError("Invalid point count for BA replay")
        windows = scan_windows(times, meta["frames"])
        self.ranges = np.ascontiguousarray(
            np.column_stack((sources, ends[windows[sources]])), dtype=np.int32
        )
        self.images = List()
        for image in images:
            self.images.append(np.ascontiguousarray(image).reshape(-1, 3))
        k = np.asarray(meta["intrinsics"])
        self.intrinsic = k[[0, 1, 0, 1], [0, 1, 2, 2]]
        self.reproject = self.lib.reproject_ba
        ptr, num = ctypes.c_void_p, ctypes.c_int
        self.reproject.argtypes = [
            ptr,
            num,
            ptr,
            ptr,
            num,
            num,
            num,
            num,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
        ]

    def render(self, poses, target, *, with_mask=False):
        return self.render_many(poses, [target], with_mask=with_mask)[0]

    @torch.no_grad()
    def render_many(self, poses, targets, *, with_mask=False):
        if len(poses) != len(self.images) or any(
            not 0 <= target < len(poses) for target in targets
        ):
            raise ValueError("Invalid replay camera table")
        params = np.empty((len(poses), 16), np.float64)
        params[:, :12] = poses[:, :3, :].reshape(-1, 12)
        params[:, 12:] = self.intrinsic
        table = torch.as_tensor(params, device="cuda")
        best = torch.full(
            (len(self.xyz),), torch.inf, device="cuda", dtype=torch.float64
        )
        source = torch.full((len(self.xyz),), -1, device="cuda", dtype=torch.int32)
        sample = torch.empty_like(source)
        views = []
        for row, target in enumerate(targets):
            # The CUDA source pass is independent of the target. Reuse its
            # winning source pixels, clearing only the target z-buffer.
            code = self.reproject(
                self.xyz.data_ptr(),
                len(self.xyz),
                table.data_ptr(),
                self.ranges.ctypes.data,
                len(self.ranges) if row == 0 else 0,
                target,
                self.w,
                self.h,
                self.buffer.data_ptr(),
                best.data_ptr(),
                source.data_ptr(),
                sample.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )
            if code:
                raise RuntimeError(f"LiDAR replay kernel failed ({code})")
            views.append(self._read_view(source, sample, with_mask))
        return views

    def _read_view(self, source, sample, with_mask):
        points = self.buffer.int()
        valid = points >= 0
        idx = points[valid].long()
        selected = torch.stack((source[idx], sample[idx]), dim=1).cpu().numpy()
        rgb = _source_rgb(self.images, selected)
        dense = np.full(self.h * self.w, 0xFFFFFFFF, np.uint32)
        dense[valid.cpu().numpy()] = np.arange(len(rgb), dtype=np.uint32)
        view, mask = densify(dense, rgb, self.h, self.w)
        return (view, mask) if with_mask else view


class BAReplay:
    def __init__(self, root, train, test, images, views, records):
        from src.rig_reprojection import training_scan_meta

        meta = training_scan_meta(root)
        np.testing.assert_array_equal(train, np.arange(len(meta["frames"])))
        self.views = replay_views(test, views, images)
        # A pre-upgrade checkpoint has only one row of historical images.
        if records and "gif_view" in records[-1]:
            self.views = [int(test[np.argmin(np.abs(test - views[len(views) // 2]))])]
        elif records and "gif_views" in records[-1]:
            self.views = records[-1]["gif_views"]
            if not set(self.views).issubset(test):
                raise ValueError("BA replay views must remain coloring holdouts")
        sources = np.setdiff1d(train, test)
        self.k = np.asarray(meta["intrinsics"])
        self.shape = images[self.views[0]].shape[:2]
        self.grid = np.indices(self.shape)[::-1].reshape(2, -1).T.copy()
        self.gif = GifStream(
            root / "results/ba_progress.gif",
            np.vstack([images[v] for v in self.views]),
            self.views,
            records[-1] if records else None,
        )
        self.lidar = LiveProjection(
            meta, root / "original/lidar_poses.txt", images, sources
        )
        print("[SVBA] RGB replay", self.gif.path, "views", self.views, flush=True)

    def set_reference(self, targets):
        """Match the PNG preview: stretch each BGR target before compacting the grid."""
        tiles = []
        for image in targets:
            tile = np.clip(np.rint(image), 0, 255).astype(np.uint8)
            if tile.shape[:2] != self.shape:
                tile = cv2.resize(tile, self.shape[::-1], interpolation=cv2.INTER_LINEAR)
            tiles.append(tile)
        self.gif.set_reference(np.vstack(tiles))

    def append(self, step, field, poses, dc, detail, *, render_size=None):
        from src.corner_panels import render_view

        shape, grid, k = self.shape, self.grid, self.k
        if render_size is not None and tuple(render_size) != self.shape[::-1]:
            from src.camera_image_pyramid import scale_intrinsics
            shape = tuple(render_size)[::-1]
            grid = np.indices(shape)[::-1].reshape(2, -1).T.copy()
            k = scale_intrinsics(self.k, self.shape[::-1], render_size)
        renders = [
            render_view(field, poses[v], grid, shape, k, dc, detail)[0]
            for v in self.views
        ]
        if shape != self.shape:
            renders = [cv2.resize(im, self.shape[::-1]) for im in renders]
        projections = self.lidar.render_many(poses, self.views)
        return self.gif.append(step, np.vstack(renders), np.vstack(projections))
