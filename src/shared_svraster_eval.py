"""Held-out rendering and EasyColor point-cloud reprojection for SVRaster BA."""
import csv
import cv2
import numpy as np
import torch
from src.colored_cloud import read_image


def bgr8(image):
    return image[[2, 1, 0]].permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy()


def write_image(target, image):
    if not cv2.imwrite(str(target), image):
        raise OSError(f"Cannot write {target}")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_reprojection_rows(rows):
    from src.reprojection_metrics import MASKED_IMAGE_PROTOCOL

    metrics = {}
    for key in rows[0]:
        if key == "frame":
            continue
        valid = [row[key] for row in rows if row[key] is not None]
        metrics[key] = float(np.mean(valid)) if valid else None
    psnr_key = next(key for key in rows[0] if key.endswith("_psnr_common_db"))
    ssim_key = next(key for key in rows[0] if key.endswith("_ssim_common"))
    return dict(
        frames=len(rows),
        metrics=metrics,
        metric_protocol=MASKED_IMAGE_PROTOCOL,
        common_valid_frames=sum(row[psnr_key] is not None for row in rows),
        ssim_common_valid_frames=sum(row[ssim_key] is not None for row in rows),
        coloring_frames="Training photos only,independent geometry and RGB per arm",
        common_valid_mask="Intersection of separate z-buffer supports after identical two-pass fill",
        metric_scope="RGB PSNR on shared valid pixels;RGB SSIM on complete shared-valid11x11windows",
        fill_rule="Two iterations of the EasyColor reprojection fill",
        source_exclusion_seconds=0,
    )


def format_score(value, digits=4):
    return "N/A" if value is None else f"{value:.{digits}f}"


def native_reprojection_panel(frame, truth, names, views, labels, row):
    """Lossless montage;each cell retains the original image dimensions."""
    height, width = truth.shape[:2]
    cells = []
    for name, image in zip([None, *names], [truth, *views]):
        if image.shape != truth.shape:
            raise ValueError("Reprojection preview must retain native dimensions")
        cell = cv2.copyMakeBorder(image, 62, 4, 0, 4, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        label = "Ground truth" if name is None else labels.get(name, name).replace(" coloring", "")
        subtitle = (
            f"Held-out GT | {width} x {height}"
            if name is None
            else (
                f'Mask PSNR {format_score(row[name+"_psnr_common_db"])} dB | SSIM {format_score(row[name+"_ssim_common"])}'
            )
        )
        cv2.putText(
            cell,
            f"{frame:03d} | {label}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            cell, subtitle, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (245, 245, 245), 1, cv2.LINE_AA
        )
        cells.append(cell)
    return np.hstack(cells)


def score_clouds(
    renderer,
    out,
    meta,
    poses,
    test_ids,
    *,
    stem,
    labels=None,
    compute_ssim=False,
    preview_extra=None,
    preview_callback=None,
):
    """Score shared-mask PSNR and complete-window RGB SSIM;compute_ssim retained for old callers."""
    from src.reprojection_metrics import masked_reprojection_row

    names = list(poses)
    k = np.asarray(meta["intrinsics"])
    intrinsic = [k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
    selected = set(np.linspace(0, len(test_ids) - 1, min(4, len(test_ids)), dtype=int))
    rows = []
    previews = []
    for i, frame in enumerate(test_ids):
        gt = read_image(meta, frame)

        def project(name, table):
            return renderer.render(
                name, np.r_[table[frame, :3].ravel(), intrinsic], int(frame), int(frame) + 1
            )

        views, masks = zip(*(project(name, poses[name]) for name in names))
        row = masked_reprojection_row(frame, gt, names, views, masks)
        rows.append(row)
        if i in selected:
            if preview_callback is not None:
                preview_callback(int(frame), gt, names, views, masks)
            panel_names = names
            if preview_extra:
                extra_views, extra_masks = zip(
                    *(project(name, table) for name, table in preview_extra.items())
                )
                panel_names = [*names, *preview_extra]
                views = (*views, *extra_views)
                row = masked_reprojection_row(frame, gt, panel_names, views, (*masks, *extra_masks))
            previews.append(
                native_reprojection_panel(int(frame), gt, panel_names, views, labels or {}, row)
            )
    write_rows(out / f"{stem}_per_frame.csv", rows)
    montage = np.vstack(previews)
    write_image(out / f"{stem}.png", montage)
    result = summarize_reprojection_rows(rows)
    result["reprojection_png"] = str(out / f"{stem}.png")
    result["png_protocol"] = "Lossless PNG,native-sized view cells,selected uniformly heldout frames"
    result["panel_arms"] = [*names, *(preview_extra or {})]
    result["panel_mask"] = "Intersection of valid pixels from all displayed reprojections"
    return result
