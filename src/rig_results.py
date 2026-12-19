"""Camera trajectory diagnostics and preview frame selection."""
import numpy as np
import cv2


def tile(image, label):
    result = cv2.copyMakeBorder(image, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 32, 27))
    cv2.putText(
        result, label, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA
    )
    return result


def trajectory(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation

    with np.load(out / "stage1/rig.npz") as initial, np.load(out / "rig.npz") as result:
        ids = result["train_ids"]
        t = result["camera_times"][ids]
        t = t - t[0]
        before = np.linalg.inv(np.load(out / "original/poses.npy")[ids])
        after = np.linalg.inv(result["poses"][ids])
        first_scan_delta = float(np.linalg.norm(result["lidar"][0] - initial["seed"][0]))
        stats = dict(first_scan_displacement_m=first_scan_delta)
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1, 1]}
    )
    ax, ax1, ax2 = axes
    for p, col, name in [(before, "#b0b6bd", "Initial"), (after, "#075879", "Optimized")]:
        ax.plot(p[:, 0, 3], p[:, 1, 3], color=col, label=name, lw=1.2, alpha=0.85)
    ax.set(aspect="equal", xlabel="World X (m)", ylabel="World Y (m)", title="Camera trajectory")
    ax.legend(fontsize=8, frameon=False)
    delta = np.linalg.norm(after[:, :3, 3] - before[:, :3, 3], axis=1) * 100
    angle = np.rad2deg(
        Rotation.from_matrix(after[:, :3, :3] @ before[:, :3, :3].transpose(0, 2, 1)).magnitude()
    )
    for panel, y, units, title in (
        (ax1, delta, "cm", "Translation"),
        (ax2, angle, "degrees", "Rotation"),
    ):
        panel.plot(t, y, color="#075879", lw=0.8, alpha=0.85)
        panel.set(xlabel="Image time (s)", ylabel=f"Change ({units})", title=f"{title} update")
    for a in axes:
        a.grid(alpha=0.13)
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "trajectory.png", dpi=160, facecolor="white")
    plt.close(fig)
    return stats


def preview_views(indices, sequence, preferred):
    candidates = np.sort(indices)
    if sequence == "Campus_obj" and all(i in candidates for i in preferred):
        return list(preferred)
    return candidates[np.linspace(0, len(candidates) - 1, min(3, len(candidates)), dtype=int)].tolist()
