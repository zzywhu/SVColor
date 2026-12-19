import json
import sys
from scripts import train_density_rig


def test_default_pipeline(tmp_path, monkeypatch, capsys):
    out = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["train", "--out", str(out), "--dry-run"])
    train_density_rig.main()
    spec = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert spec["pipeline"] == "corner_ba"
    assert (spec["joint_ba_rounds"], spec["lm_steps_per_round"]) == (0, 4)
    assert not {"corner_ba_rounds", "detail_ba_rounds", "average_rounds", "mid_rounds",
                "density_frozen_through_round", "dense_rays_from"}.intersection(spec)
    assert spec["surface_pyramid"]["levels"] == [4,3,2,1,0]
    assert spec["surface_pyramid"]["guarded_surface"]
    assert spec["surface_validation"]["retained_min"] == .95
    assert spec["ray_multiview"]["rays"] == 128
    assert spec["visual_surface_start"]["surfaces"] == "surfaces.npz"
    assert "matched_voxel_ba" not in spec and "direct_interframe" not in spec
    assert spec["photometric_schedule"] == dict(block=4, tolerance=.002, consecutive=2,
                                              patience=4, average_window=32)
    assert spec["trial_start_level"] == 1 and spec["max_image_level"] == 3
    assert spec["native_blur"] and spec["blur_multiplier"] == 2 and spec["gaussian_image_pyramid"]
    assert spec["uncapped_camera_steps"] and spec["camera_sampling"] == "stratified"
    assert spec["camera_only_dense_tail"]
    assert "dof_pyramid" not in spec
    assert spec["sv_steps"] == 0 and spec["subdivision"]
    assert spec["subdivision_target"] == "SH0"
    assert spec["subdivision_mode"] == "resolved" and spec["support_budget_fraction"] == 0.05
    assert not spec["density_ba"] and spec["fixed_lidar_during_camera_ba"]
    assert spec["lidar_ba_protocol"] == "fixed" and spec["lidar_ba_rounds"] == 0
    assert "ba_cells_m" not in spec
    assert spec["final_estimate"] == "fine_stage_se3_mean"
    assert spec["ray_replay"] is False and spec["fixed_density"]
    assert spec["stages"][-1] == "density-guided coloring"
    assert spec["joint_range_ray_budget"] == 0 and spec["joint_density_prior"] == 0.
    assert spec["mid_format"] == "png" and spec["save_mid_poses"]
    assert "no SH0" in spec["coloring"]
    assert (spec["rays_per_camera"],spec["dense_rays_per_camera"]) == (1024,2048)
    assert spec["schur_precision_retry"] and spec["camera_only_ba"]
    assert not {"mount_initialization", "tie_initial_weights", "rig_trajectory"} & spec.keys()


def test_old_training_modes_are_removed(monkeypatch):
    import pytest
    for flag in ("--post-refine-only", "--full-scene", "--refine-exposure-time", "--replica-corner-only",
                 "--replica-fixed-joint", "--voxel-covisibility", "--camera-only-ba", "soft-rig", "legacy"):
        monkeypatch.setattr(sys, "argv", ["train", flag, "--dry-run"])
        with pytest.raises(SystemExit, match="2"):
            train_density_rig.main()


def test_formal_geometry_schedule(monkeypatch, capsys):
    for dataset in ("EasyColor", "OxfordSpires", "Replica", "fastlivo2"):
        monkeypatch.setattr(sys, "argv", ["train", "--dataset", dataset, "--dry-run"])
        train_density_rig.main()
        plan = json.loads(capsys.readouterr().out)
        assert plan["global_density"] == "stable" and plan["geometry_steps"] == 10000
        assert plan["coarse_color_parent_levels"] == 1
        assert not plan["density_ba"] and plan["lidar_scale"] == plan["lidar_ba_rounds"] == 0
        monkeypatch.setattr(sys, "argv", ["train", "--dataset", dataset, "--dry-run", "--direct-all-scans"])
        train_density_rig.main()
        old = json.loads(capsys.readouterr().out)
        assert old["global_density"] == "direct" and old["coarse_color_parent_levels"] == 1
        assert old["surface_pyramid"] == plan["surface_pyramid"]
        assert old["geometry_steps"] == (650 if dataset == "Replica" else 1000)


def test_replica_fixed_trajectory_and_visual_ba(monkeypatch, capsys):
    def dry_run(*args):
        monkeypatch.setattr(sys, "argv", ["train", "--dataset", "Replica", "--dry-run", *args])
        train_density_rig.main()
        return json.loads(capsys.readouterr().out)

    fixed = dry_run()
    assert (fixed["lidar_scale"], fixed["camera_scale"]) == (0, 1)
    assert not fixed["density_ba"] and fixed["joint_ba_rounds"] == 0
    assert fixed["lidar_ba_rounds"] == 0
    assert fixed["fixed_density"] and fixed["final_estimate"] == "fine_stage_se3_mean"
    assert fixed["photometric_schedule"]["average_window"] == 32
    assert fixed["surface_pyramid"]["neural"] and fixed["camera_only_dense_tail"]
    assert fixed["joint_range_ray_budget"] == 0
    cam = dry_run("--scale", "2")
    assert (cam["lidar_scale"], cam["camera_scale"]) == (0, 2)
    import pytest
    for flag in ("--replica-optimize-lidar", "--replica-full-ba"):
        with pytest.raises(SystemExit, match="2"):
            dry_run(flag)


def test_replica_rejects_full_ba_resume_in_fixed_mode(tmp_path, monkeypatch):
    import pytest

    (tmp_path / "hook.json").write_text('{"pipeline":"corner_ba","joint_ba_rounds":16}')
    monkeypatch.setattr(sys, "argv", ["train", "--dataset", "Replica", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="different BA schedule"):
        train_density_rig.main()
    (tmp_path / "hook.json").write_text('{"pipeline":"corner_ba","density_ba":false,"joint_ba_rounds":0}')
    with pytest.raises(ValueError, match="different BA schedule"):
        train_density_rig.main()


def test_replica_fixed_joint_is_opt_in_and_replica_only(monkeypatch):
    import pytest

    for options in (["--dataset", "EasyColor"], ["--dataset", "Replica", "--full-scene"],
                    ["--dataset", "Replica", "--replica-full-ba"]):
        monkeypatch.setattr(sys, "argv", ["train", "--dry-run", "--replica-fixed-joint", *options])
        with pytest.raises(SystemExit, match="2"):
            train_density_rig.main()


def test_fixed_lidar_separates_trajectory_from_global_geometry(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import pytest
    from src import soft_rig_initialization as stage

    capture = tmp_path / "capture"
    scans = capture / "all_pcd_body"
    scans.mkdir(parents=True)
    (capture / "replica.json").write_text("{}")
    (capture / "lidar_poses.txt").write_text("0 0 0 0 0 0 0 1\n1 1 0 0 0 0 0 1\n")
    for i in range(2):
        np.save(scans / f"{i}.000000.npy", np.array([[0., 0., 2.], [0., 1., 3.]]))
    calls = []

    def fit(local, lidar, ids, bounds, level, steps, seed, **kwargs):
        calls.append((lidar.copy(), steps))
        return SimpleNamespace(model=SimpleNamespace(save=lambda path: None))

    monkeypatch.setattr(stage, "train_field", fit)
    monkeypatch.setitem(sys.modules, "src.pure_geometry_worker",
                        SimpleNamespace(TopologyBudgetExceeded=RuntimeError))
    output = tmp_path / "density"
    stage.build_density_stage(capture, output, trajectory_only=True)
    assert (output / "input.txt").read_bytes() == (capture / "lidar_poses.txt").read_bytes()
    with pytest.raises(ValueError, match="scale 0"):
        stage.build_density_stage(capture, output, scale=1)
    assert not calls
    np.testing.assert_array_equal(np.load(output / "direct/coupled_poses.npy"),
                                  np.load(output / "direct/seed.npy"))
    assert json.loads((output / "direct/pose_updates.json").read_text()) == []
    # An explicit direct fit still reproduces the historical ablations.
    stage.build_density_stage(capture, output, scale=0, fixed_lidar=True)
    seed = np.load(output / "direct/seed.npy")
    assert len(calls) == 1 and calls[0][1] == 650
    np.testing.assert_array_equal(calls[0][0], seed)
    np.testing.assert_array_equal(np.load(output / "direct/coupled_poses.npy"), seed)
    assert json.loads((output / "direct/pose_updates.json").read_text()) == []
    with pytest.raises(ValueError, match="trajectory solver"):
        stage.build_density_stage(capture, output, scale=0, fixed_lidar=False)


def test_direct_all_scans_uses_rotated_laser_origin_and_preserves_returns(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from src import soft_rig_initialization as stage

    scans = tmp_path / "all_pcd_body"
    scans.mkdir()
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("extrin_calib:\n  extrinsic_T: [0.1, 0.0, 0.0]\n")
    (tmp_path / "lidar_poses.txt").write_text(
        "0 1 2 3 0 0 0 1\n1 1 2 3 0 0 1 0\n2 1 2 3 0 0 0 1\n")
    for i in range(3):
        # The second return is outside the body-centred cutoff but inside the laser cutoff.
        np.save(scans / f"{i}.000000.npy", np.array([[1., 1., 2.], [30.05, 0., 0.]]))
    def fit(local, poses, ids, bounds, level, steps, seed, **kw):
        assert local.shape == (3, 384, 3) and steps == 1000
        assert (local[:, :, 0] > 30).any()
        rays = stage.world_rays(local, poses, ids, origin_in_body=kw['origin_in_body'])
        np.testing.assert_allclose(rays.origins[::384], [[1.1,2,3],[.9,2,3],[1.1,2,3]])
        expected = local @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
        np.testing.assert_allclose(rays.origins + rays.directions * rays.ranges[:, None],
                                   expected.reshape(-1, 3), atol=5e-6)
        return SimpleNamespace(model=SimpleNamespace(save=lambda path: None))

    monkeypatch.setattr(stage, "train_field", fit)
    monkeypatch.setitem(sys.modules, "src.pure_geometry_worker",
                        SimpleNamespace(TopologyBudgetExceeded=RuntimeError))
    output = tmp_path / "stage"
    stage.build_density_stage(tmp_path, output, direct_calibration=calibration)
    with np.load(output / "beams.npz") as bank:
        np.testing.assert_array_equal(bank["train"], [0,1,2])
        assert not bank["held"].size
    protocol = json.loads((output / "direct/protocol.json").read_text())
    assert protocol["origin_in_body"] == [.1,0,0] and protocol["scans"] == 3


def test_direct_geometry_previews(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from src.soft_rig_initialization import direct_geometry_preview
    from src.dataloader import reader_easycolor
    from src.corner_schedule import direct_preview_steps

    assert direct_preview_steps(1000) == list(range(0, 1001, 100))
    monkeypatch.setattr(reader_easycolor, "capture_metadata", lambda *a, **kw: {})
    seen = []
    worker = SimpleNamespace(
        preview_cameras=lambda meta, poses: (np.array([7]), [], []),
        preview=lambda model, ids, cams, rgb, mid, step: seen.append((mid, step)),
        save=lambda file, record: file.write_text(json.dumps(record)),
    )
    monkeypatch.setitem(sys.modules, "src.pure_geometry_worker", worker)
    emit = direct_geometry_preview(None, None, tmp_path/"poses.txt", tmp_path, 650)
    for step in range(651):
        emit(None, step)
    assert seen == [(tmp_path/"mid", step) for step in [0,100,200,300,400,500,600,650]]
    record = json.loads((tmp_path/"run.json").read_text())
    assert record["optimizer_updates"] == 650 and record["status"] == "complete"


def test_old_partial_run_is_protected(tmp_path, monkeypatch):
    import pytest

    (tmp_path / "hook.json").write_text('{"steps":20000}')
    monkeypatch.setattr(sys, "argv", ["train", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="another training pipeline"):
        train_density_rig.main()


def test_rebuild_uses_only_fixed_training_scans(tmp_path, monkeypatch):
    import subprocess
    import numpy as np
    import pytest
    from src.soft_rig_initialization import rebuild_density

    capture = tmp_path / "capture"
    out = tmp_path / "run"
    for folder in (capture/"all_pcd_body", capture/"all_image", capture/"all_image_undist",
                   out/"density_source", out/"stage1"):
        folder.mkdir(parents=True)
    for index in range(3):
        np.save(capture/"all_pcd_body"/f"{index}.npy", np.zeros((1, 3)))
    np.savez(out/"density_source/beams.npz", train=[0, 2])
    lidar = np.stack([np.eye(4), np.eye(4)])
    lidar[1, 0, 3] = 1.25
    np.savez(out/"stage1/rig.npz", times=[0., 2.], lidar=lidar)
    target = out/"geometry_input/room0"

    def launch(cmd, **kwargs):
        assert cmd[cmd.index("--profile")+1] == "stable"
        assert cmd[cmd.index("--steps")+1] == "10000"
        assert sorted(p.name for p in (target/"all_pcd_body").iterdir()) == ["0.npy", "2.npy"]
        assert (target/"all_image_undist").samefile(capture/"all_image_undist")
        np.testing.assert_allclose(np.loadtxt(target/"lidar_poses.txt")[:, 1], [0., 1.25])
        (out/"geometry").mkdir()
        (out/"geometry/run.json").write_text(json.dumps(dict(
            geometry_profile="stable", status="complete", steps=10000, optimizer_updates=10000, lidar_pose_optimization=False)))

    monkeypatch.setattr(subprocess, "run", launch)
    args = capture, capture/"calibration.yaml", "room0", out
    assert rebuild_density(*args) == (out/"geometry/geosvr", 10000)
    record = out/"geometry/run.json"
    valid = json.loads(record.read_text())
    record.write_text(json.dumps(dict(valid, lidar_pose_optimization=True)))
    with pytest.raises(RuntimeError, match="Incomplete geometry"):
        rebuild_density(*args)
    record.write_text(json.dumps(dict(valid, steps=650, optimizer_updates=650)))
    with pytest.raises(RuntimeError, match="Incomplete geometry"):
        rebuild_density(*args)


def test_native_error_panels_use_common_mask(tmp_path):
    import numpy as np
    import cv2
    from src.corner_panels import ReprojectionPanels

    gt = np.zeros((100, 120, 3), np.uint8)
    mask = np.ones(gt.shape[:2], np.uint8)
    left = mask.copy()
    left[:, :60] = 0
    panels = ReprojectionPanels("Campus")
    panels(16, gt, ["lidar", "field"], [gt + 90, gt + 80], [mask, left])
    panels.save(tmp_path)
    errors = cv2.imread(str(tmp_path / "reprojection_error.png"))
    assert errors.shape == (138, 360, 3)
    assert not errors[40:, 120:180].any()
    assert errors[40:, 180:240].any()
    assert cv2.imread(str(tmp_path / "detail.png")).shape == (88, 180, 3)


def test_formal_camera_schedule_is_shared(monkeypatch, capsys):
    from src.corner_schedule import schedule
    for dataset in ("EasyColor", "fastlivo2", "OxfordSpires", "Replica", "KITTI"):
        expected = schedule()
        monkeypatch.setattr(sys, "argv", ["train", "--dataset", dataset, "--dry-run"])
        train_density_rig.main()
        spec = json.loads(capsys.readouterr().out)
        assert not spec["density_ba"] and spec["lidar_scale"] == 0
        assert spec["progressive_color"] and spec["ba_replay_gif"]
        assert spec["camera_only_ba"] and spec["time_jitter_ms"] == 10
        assert not {"tie_initial_weights","mount_initialization","rig_trajectory"} & spec.keys()
        assert "trajectory_tie" not in spec and "trajectory_association" not in spec
        assert "time_correction_sigma_s" not in spec
        assert spec["global_density"] == ("direct" if dataset == "KITTI" else "stable")
        for key in expected:
            assert spec[key] == expected[key], (dataset, key)


def test_optional_timing_plan_and_resume(tmp_path, monkeypatch, capsys):
    import pytest
    args = ["train", "--scale", "4", "--time-jitter-ms", "80", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args + ["--dry-run"])
    train_density_rig.main()
    spec = json.loads(capsys.readouterr().out)
    assert spec["time_jitter_ms"] == 80 and "time_correction_sigma_s" not in spec
    monkeypatch.setattr(sys, "argv", args)
    spec["time_jitter_ms"] = 200.
    (tmp_path / "hook.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="--time-jitter-ms 200"):
        train_density_rig.main()


def test_camera_only_skips_trajectory_prior(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--dry-run"])
    train_density_rig.main()
    spec = json.loads(capsys.readouterr().out)
    assert spec["camera_only_ba"]
    assert not {"trajectory_tie","trajectory_association","tie_initial_weights","mount_initialization"} & spec.keys()


def test_resume_rejects_different_trajectory_constraints(tmp_path, monkeypatch):
    import pytest
    from src.corner_schedule import schedule
    monkeypatch.setattr(sys, "argv", ["train", "--out", str(tmp_path)])
    for key in ("trajectory_tie", "trajectory_association"):
        old = schedule()
        old[key] = {"along":0.}
        (tmp_path / "hook.json").write_text(json.dumps(old))
        with pytest.raises(ValueError, match="different BA schedule"):
            train_density_rig.main()


def test_formal_resume_rejects_old_mount_objectives(tmp_path, monkeypatch):
    import pytest
    from src.corner_schedule import schedule

    old = dict(schedule(),tie_initial_weights=[24,8])
    monkeypatch.setattr(sys, "argv", ["train", "--out", str(tmp_path)])
    for camera_only in (False, True):
        if camera_only:
            old.pop("tie_initial_weights")
            old["mount_initialization"] = "input-pose-least-squares-v1"
        (tmp_path / "hook.json").write_text(json.dumps(old))
        with pytest.raises(ValueError, match="different BA schedule"):
            train_density_rig.main()


def test_replica_rejects_resume_from_nonaveraged_96_round_run(tmp_path, monkeypatch):
    import pytest
    from src.corner_schedule import schedule
    old = schedule()
    old.update(final_estimate="last_iterate", average_rounds=[])
    (tmp_path / "hook.json").write_text(json.dumps(old))
    monkeypatch.setattr(sys, "argv", ["train", "--dataset", "Replica", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="different BA schedule"):
        train_density_rig.main()


def test_batch_fixed_scans_and_camera_only_noise():
    import pytest
    from scripts.run_svba_scale_batch import command
    case = dict(dataset="EasyColor", sequence="Campus", capture="capture", calibration="calibration")
    plan = dict(name="camera_s2", camera_scale=2)
    _, args = command(plan, case)
    assert args[args.index("--camera-scale") + 1] == "2"
    assert "--lidar-scale" not in args
    assert float(args[args.index("--time-jitter-ms") + 1]) == 20.
    with pytest.raises(ValueError, match="camera-only"):
        command(dict(plan, lidar_scale=1), case)
    with pytest.raises(ValueError, match="camera-only"):
        command(plan, dict(case, dataset="Replica", optimize_replica_lidar=True))


def test_visual_ba_geometry_reuse(tmp_path):
    import pytest
    from src.corner_schedule import verify_visual_geometry

    stage = tmp_path / "stage1"
    stage.mkdir()
    geometry = tmp_path / "geometry"
    geometry.mkdir()
    record = dict(status="complete", geometry_profile="stable", lidar_pose_optimization=False,
                  steps=10000, optimizer_updates=10000)
    spec = dict(solver="fixed trajectory", scale=0, lidar_scale=0, lidar_ba_rounds=0,
                lidar_ba_protocol="fixed", local_mapping_steps=0, levels=[],
                global_density="stable", final_mapping_steps=10000)
    (geometry / "run.json").write_text(json.dumps(record))
    (stage / "pose_updates.json").write_text("[]")
    (stage / "protocol.json").write_text(json.dumps(spec))
    verify_visual_geometry(tmp_path, direct_all_scans=False)
    for change in [dict(scale=1), dict(lidar_scale=1), dict(solver="two-sided submap"),
                   dict(lidar_ba_rounds=10), dict(final_mapping_steps=650), dict(final_mapping_steps=1000)]:
        (stage / "protocol.json").write_text(json.dumps(dict(spec, **change)))
        with pytest.raises(ValueError, match="fixed"):
            verify_visual_geometry(tmp_path, direct_all_scans=False)
    (stage / "protocol.json").write_text(json.dumps(spec))
    (geometry / "run.json").write_text(json.dumps(dict(record, optimizer_updates=9000)))
    with pytest.raises(ValueError, match="Incomplete"):
        verify_visual_geometry(tmp_path, direct_all_scans=False)


def test_resume_checks_adaptive_schedule_before_touching_checkpoints(tmp_path, monkeypatch, capsys):
    import pytest
    args = ["train", "--out", str(tmp_path), "--scale", "10"]
    monkeypatch.setattr(sys, "argv", args + ["--dry-run"])
    train_density_rig.main()
    plan = json.loads(capsys.readouterr().out)
    assert (plan["mount_translation_cm"], plan["mount_rotation_deg"], plan["time_jitter_ms"]) == (100,10,100)
    monkeypatch.setattr(sys, "argv", args)
    (tmp_path / "ba_log.json").write_text("[]")
    for key, change in (("surface_pyramid", {"guarded_surface": False}),
                        ("surface_validation", {"retained_min": 0.7}),
                        ("photometric_schedule", {"patience": 2})):
        saved = dict(plan)
        saved[key] = dict(plan[key], **change)
        (tmp_path / "hook.json").write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="different BA schedule"):
            train_density_rig.main()
    (tmp_path / "hook.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="rolling pose window"):
        train_density_rig.main()


def test_jitter_does_not_change_the_solver(monkeypatch, capsys):
    from src.corner_schedule import verify_schedule
    for ms in (0,50,100):
        monkeypatch.setattr(sys, "argv", ["train", "--dry-run", "--time-jitter-ms", str(ms)])
        train_density_rig.main()
        verify_schedule(json.loads(capsys.readouterr().out))


def test_visual_stage_before_render_and_skip_on_finalize(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from src import training_log
    calls = []
    @contextmanager
    def record(cmd, log, *, cwd):
        calls.append((cmd,log.name))
        yield
    monkeypatch.setattr(training_log,"logged_worker",record)
    train_density_rig.run_ba(tmp_path,tmp_path)
    assert [name for _,name in calls] == ["surface.log","train.log"]
    assert calls[0][0][1:3] == ["-m","src.visual_surface_pipeline"]
    assert calls[1][0][-2:] == ["--worker",str(tmp_path)]
    (tmp_path/"rig.npz").touch()
    train_density_rig.run_ba(tmp_path,tmp_path)
    assert calls[2:] == calls[1:2]
