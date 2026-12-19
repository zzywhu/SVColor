"""Single source of truth for the production SVBA schedule."""
import json

DEFAULT_CAMERA_SCALE = 1.0
GEOMETRY_STEPS = 10_000
STABLE_GEOMETRY_DATASETS = frozenset({"EasyColor", "OxfordSpires", "Replica", "fastlivo2"})
MEAN_ROUNDS = 32
RAYS = 1024
LM = 4
ESTIMATOR = "fine_stage_se3_mean"
FIELD_COLORING_PROTOCOL = "measured-returns-surface-multiview-recovery-v7"
SURFACE_CURVATURE = 0.03
MID_INTERVAL = 8
# Keep the four original curvature and texture probes independent of the BA iteration count.
GRAPH_PROBE_SEEDS = range(61, 65)


def direct_geometry_steps(replica):
    return 650 if replica else 1000


def direct_preview_steps(steps):
    return [*range(0, steps, 100), steps]


def verify_visual_geometry(run, *, direct_all_scans=False):
    """Keep the same fixed-trajectory checks for resume, batch and paper reuse."""
    stage = run / "stage1"
    spec = json.loads((stage / "protocol.json").read_text())
    expected = dict(
        solver="fixed trajectory",
        scale=0,
        lidar_scale=0,
        lidar_ba_rounds=0,
        lidar_ba_protocol="fixed",
        local_mapping_steps=0,
        levels=[],
        global_density="stable",
        final_mapping_steps=GEOMETRY_STEPS,
    )
    if direct_all_scans:
        from src.dataloader.lidar_rays import lidar_origin_in_body
        import numpy as np

        meta = json.loads((run / "input/easycolor_manifest.json").read_text())
        replica = json.loads((run / "hook.json").read_text())["dataset"] == "Replica"
        expected.update(
            global_density="direct",
            scan_scope="full_capture",
            final_mapping_steps=direct_geometry_steps(replica),
            rays_per_scan=1536 if replica else 384,
            origin_in_body=lidar_origin_in_body(meta["calibration_source"]).tolist(),
        )
        with np.load(run / "density_source/beams.npz") as bank:
            expected["scans"] = len(bank["times"])
            if len(bank["held"]) or not np.array_equal(bank["train"], np.arange(expected["scans"])):
                raise ValueError("Direct geometry requires every LiDAR scan")
    if (
        any(spec.get(k) != value for k, value in expected.items())
        or json.loads((stage / "pose_updates.json").read_text()) != []
    ):
        raise ValueError(
            f"{run} requires fixed, unperturbed LiDAR and {expected['final_mapping_steps']} geometry steps"
        )
    if direct_all_scans:
        if not (stage / "checkpoints/density.pt").is_file():
            raise ValueError(f"Missing direct density checkpoint in {run}")
        geometry = run / "geometry"
        record = json.loads((geometry / "run.json").read_text())
        steps = expected["final_mapping_steps"]
        if (
            record.get("geometry_profile") != "direct"
            or record.get("status") != "complete"
            or record.get("steps") != steps
            or record.get("optimizer_updates") != steps
            or record.get("lidar_pose_optimization") is not False
            or record.get("preview_steps") != direct_preview_steps(steps)
            or not all(
                (geometry / "mid" / f"{n:06d}.png").is_file() for n in direct_preview_steps(steps)
            )
        ):
            raise ValueError(f"Incomplete direct geometry previews in {run}")
        return
    record = json.loads((run / "geometry/run.json").read_text())
    if (
        record.get("status") != "complete"
        or record.get("geometry_profile") != "stable"
        or record.get("lidar_pose_optimization") is not False
        or record.get("steps") != GEOMETRY_STEPS
        or record.get("optimizer_updates") != GEOMETRY_STEPS
    ):
        raise ValueError(f"Incomplete or incompatible geometry in {run}")


def surface_pyramid():
    """Free poses at every scale, with a common MLP and independent increments."""
    return dict(
        levels=[4, 3, 2, 1, 0],
        stride=6,
        neural=True,
        depth_m=10.0,
        freedom=[[4e-5, 2e-5], [5e-4, 2e-5], [0.0015, 5e-5], [0.004, 0.0002], [0.016, 0.001]],
        tangent=[False, True, True, True, True],
        gain=0.002,
        width=32,
        max_steps=48,
        variation=0.025,
        guarded_surface=True,
    )


def surface_validation():
    return dict(
        levels=[3, 2, 1, 0],
        brightness="fit once at L3",
        retained_min=0.95,
        candidates=["tangent", "combined", "rgb"],
        combined_weight=0.5,
        render_ba="unchanged",
        evaluation="uncorrected RGB",
    )


def _corner_settings(fixed_lidar, coarse_color_parent_levels):
    plan = dict(
        pipeline="corner_ba",
        density_ba=not fixed_lidar,
        coarse_color_parent_levels=coarse_color_parent_levels,
        joint_ba_rounds=0,
        lm_steps_per_round=LM,
        rays_per_camera=RAYS,
        sv_steps=0,
        final_estimate=ESTIMATOR,
        dense_rays_per_camera=2 * RAYS,
        schur_precision_retry=True,
        ray_replay=False,
        joint_range_ray_budget=0,
        joint_density_prior=0.0,
        corner_curvature_weight=SURFACE_CURVATURE,
        fixed_density=True,
        subdivision=True,
        subdivision_target="SH0",
        subdivision_mode="resolved",
        support_budget_fraction=0.05,
        fixed_lidar_during_camera_ba=True,
        ba_replay_gif=fixed_lidar,
        mid_format="png",
        heldout_localization="all camera poses optimized directly; coloring-only holdout",
        field_coloring_protocol=FIELD_COLORING_PROTOCOL,
        coloring="density visibility + multiview RGB recovery using non-evaluation views, no SH0 weighting",
        stages=[
            "fixed-trajectory density fitting" if fixed_lidar else "two-sided density BA",
            "corner appearance BA",
            "refined corner appearance BA",
            "density-guided coloring",
        ],
    )
    if fixed_lidar and coarse_color_parent_levels:
        plan["color_selection"] = dict(method="cross-view-mse-v1", levels=list(range(7)))
        plan["progressive_color"] = True
    return plan


def schedule():
    """The only production BA schedule, independent of the input perturbation."""
    plan = _corner_settings(True, 1)
    pyramid = surface_pyramid()
    plan.update(
        camera_only_ba=True,
        surface_pyramid=pyramid,
        surface_validation=surface_validation(),
        visual_surface_start=dict(
            surfaces="surfaces.npz", stride=pyramid["stride"], proximity=0.65, neighbors=6
        ),
        photometric_schedule=dict(
            block=4, tolerance=0.002, consecutive=2, patience=4, average_window=MEAN_ROUNDS
        ),
        trial_start_level=1,
        max_image_level=3,
        gaussian_image_pyramid=True,
        native_blur=True,
        blur_multiplier=2.0,
        camera_sampling="stratified",
        ray_multiview=dict(rays=128, weight=1.0, delta=0.06, sample_fraction=True),
        uncapped_camera_steps=True,
        save_mid_poses=True,
        camera_only_dense_tail=True,
        stages=[
            "fixed LiDAR geometry",
            "camera-only multi-view SV surface optimization",
            "free camera SH0 BA and SV ray tracks",
            "dense camera-only SE(3) averaging",
            "density-guided coloring",
        ],
    )
    return plan


def verify_schedule(saved):
    """Reject previous objectives before resuming a run or publishing its metrics."""
    incompatible = {
        "rig_trajectory",
        "tie_initial_weights",
        "mount_initialization",
        "trajectory_tie",
        "trajectory_association",
        "time_correction_sigma_s",
        "fixed_surface_corners",
        "dof_pyramid",
        "voxel_covisibility",
        "voxel_contours",
        "surface_motion_pyramid",
        "direct_interframe",
        "matched_voxel_ba",
        "corner_ba_rounds",
        "detail_ba_rounds",
        "average_rounds",
        "min_intermediate_rounds",
        "delayed_rig",
        "motion_tie",
        "fixed_color",
        "body_damping_ratio",
        "relative_motion",
    }
    changed = {k for k, v in schedule().items() if saved.get(k) != v} | (incompatible & saved.keys())
    if changed:
        raise ValueError(
            "Existing run uses a different BA schedule. Choose a fresh output directory. "
            + ", ".join(sorted(changed))
        )
