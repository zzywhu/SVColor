# Running SVBA

SVBA optimizes all camera poses on a fixed LiDAR density field. The surface pyramid is followed by differentiable SH0 rendering and density-guided coloring of the measured returns. Every eighth RGB frame is excluded from color sourcing and retained for pose optimization and reprojection evaluation.

## Environment

Use a Linux CUDA development environment with a matching PyTorch build and CUDA compiler. The tested environment used Python 3.10, PyTorch 2.7.1 with CUDA 11.8 and a local GeoSVR checkout. Run these commands from the repository root.

```bash
export SVBA_PYTHON="$(command -v python)"
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
git clone https://github.com/Fictionarry/GeoSVR.git third_party/GeoSVR
git -C third_party/GeoSVR checkout 44bf7e74471e4cbeb2a11a7f86870208a2861bd1
export SVBA_GEOSVR="$PWD/third_party/GeoSVR"
(cd "$SVBA_GEOSVR/cuda" && "$SVBA_PYTHON" setup.py build_ext --inplace)
```

An existing checkout and environment can be selected with `SVBA_GEOSVR` and `SVBA_PYTHON`. The model and CUDA extension come from the pinned checkout. SVBA does not invoke GeoSVR's training scripts.

## Inputs and training

Set `SVBA_DATA_ROOT` to the parent of `EasyColor-Dataset`, `OxfordSpires` and `Replica`. For a single scene, pass `--capture` and `--calibration` explicitly. EasyColor captures need timestamped images, body-frame scans and the measured LiDAR trajectory. Replica uses RGB-D frames, `traj.txt` and `cam_params.json`.

```bash
python run_svcolor.py --dry-run
python run_svcolor.py --sequence Campus --scale 1
python run_svcolor.py --dataset Replica --sequence room0
python run_svcolor.py --dataset fastlivo2 --sequence Retail_Street --scale 10
python run_svcolor.py --dataset OxfordSpires --scale 10
python scripts/run_svba_scale_batch.py --config cfg/experiments/teaser_camera_s10.json --dry-run
```

Each scale unit adds 10 cm of shared translation, 1° of rotation and up to ±10 ms of per-image timestamp jitter at initialization. The LiDAR trajectory stays fixed. Use `--time-jitter-ms` to override the half-width. The [schedule](../src/corner_schedule.py) controls the visual pyramid, rendering BA and final 32-iterate pose average.

Use `--out RUN` for a specific output directory, `--geometry-only` to stop after geometry, or `--stage RUN/density_source` to reuse compatible geometry. A completed run contains `pose_final.txt`, `rig.npz`, `density.pt`, `mid/`, `field_coloring/colored.pcd` and `results/metrics.json`. To recompute reprojection metrics for a compatible run, use `python run_svcolor.py --evaluate-only RUN`. This updates the evaluation files in place.

## Optional viewer

The camera viewer adapts the EasyColor PoseVisualizer. See its [MIT notice](../src/easycolor_viewer/LICENSE). Install CMake, Eigen3, PCL, OpenGL and GLFW3. Set `SVBA_VIEWER_DEPS` to the external EasyColor `thirdparty` directory containing `glad/src/glad.c` and `imgui/backends`, or place those dependencies under `third_party/viewer`.

```bash
python view_svcolor.py --build-only
python view_svcolor.py --run RUN --validate-only
python view_svcolor.py --run RUN
```

## Tests

```bash
PYTHONPATH="$SVBA_GEOSVR/cuda:$SVBA_GEOSVR:$PWD" "$SVBA_PYTHON" -m pytest -q tests
```

The CUDA tests need a visible GPU. Source notices for retained rasterization components are in [LICENSE](../LICENSE) and [LICENSE_inria.md](../LICENSE_inria.md).
