"""Select the first SH0 spacing once, before any camera increments."""
import hashlib
import json
from time import monotonic

import numpy as np

from src.coarse_color_grid import CoarseColorGrid
from src.corner_schedule import SURFACE_CURVATURE
from src.corner_variable_projection import CornerPhoto
from src.surface_curvature_dc import constrain, surface_graph


def cross_view_fold(field, meta, train, poses, k, images, rays, audit, fold):
    """Fit with one parity only, including its own curvature graph."""
    fit = rays.ids % 2 == fold
    check = audit.ids % 2 != fold
    if not fit.any() or not check.any():
        raise ValueError("Both camera groups need density-supported RGB samples")
    a = CornerPhoto(
        field, k, rays.ids[fit], rays.pixels[fit], rays.target[fit], rays.scale
    )
    b = CornerPhoto(
        field,
        k,
        audit.ids[check],
        audit.pixels[check],
        audit.target[check],
        audit.scale,
    )
    # Ray IDs index the local pose array, not the original image table.
    sub = np.arange(fold, len(train), 2)
    graph = surface_graph(
        field, meta, train[sub], poses[sub], k, [images[i] for i in sub]
    )
    constrain(a, graph, SURFACE_CURVATURE)
    coef = a.fit(poses)[0]
    return b, coef, b.predict(poses, coef)[0] - b.target


def score_level(field, meta, train, poses, k, images, rays, audit):
    return [
        float(
            cross_view_fold(field, meta, train, poses, k, images, rays, audit, fold)[2]
            .square()
            .mean()
        )
        for fold in (0, 1)
    ]


def winning_level(rows):
    valid = [r for r in rows if "mse" in r and np.isfinite(r["mse"])]
    if not valid:
        raise ValueError("No SH0 level passed the cross-view prediction check")
    return min(valid, key=lambda r: (r["mse"], r["level"]))["level"]


def select_level(root, geometry, meta, train, poses, k, images, rays, audit, plan):
    path = root / "color_level.json"
    digest = hashlib.sha256()
    for array in (
        train,
        poses,
        k,
        rays.pixels,
        audit.pixels,
        rays.target.cpu().numpy(),
        audit.target.cpu().numpy(),
    ):
        digest.update(np.ascontiguousarray(array))
    identity = dict(
        plan=plan,
        cameras=len(train),
        finest_m=geometry.extent / (1 << geometry.max_level),
        sample_sha256=digest.hexdigest(),
    )
    if path.is_file():
        saved = json.loads(path.read_text())
        if (
            saved["input"] != identity
            or winning_level(saved["scores"]) != saved["level"]
        ):
            raise ValueError("Incompatible saved SH0 selection")
        return saved["level"]

    start = monotonic()
    rows = []
    # An ancestor of the coarsest occupied leaf must still fit inside the root.
    limit = int(round(np.log2(geometry.extent / float(geometry.size.max()))))
    for level in plan["levels"]:
        if level > limit or (level and level >= geometry.max_level):
            continue
        row = dict(level=level, finest_m=identity["finest_m"] * (1 << level))
        field = CoarseColorGrid(geometry, level) if level else geometry
        try:
            folds = score_level(field, meta, train, poses, k, images, rays, audit)
            mse = float(np.mean(folds))
            if not np.isfinite(mse):
                raise ArithmeticError("Non-finite prediction error")
            row.update(
                fold_mse=folds, mse=mse, psnr_db=-10 * np.log10(max(mse, 1.0e-12))
            )
        except (ValueError, ArithmeticError) as error:
            # A very coarse grid may not support a curvature triplet or a stable fit.
            if isinstance(error, ValueError) and str(error) != "No supported stencils":
                raise
            row["skipped"] = str(error)
        del field
        rows.append(row)
        print("[SVBA] SH0 candidate", json.dumps(row), flush=True)
    selected = winning_level(rows)
    result = dict(
        input=identity, scores=rows, level=selected, elapsed_s=monotonic() - start
    )
    tmp = path.with_suffix(".pending.json")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(path)
    return selected
