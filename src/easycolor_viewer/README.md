# EasyColor PoseVisualizer integration

`src/pose_visualizer.cpp` is copied **without changes** from `/home/zzy/EasyRender/src/EasyColor`. The copied header changes only the default cloud mode from After to Crossfade. The original ImGui and GLAD dependencies and licenses are vendored alongside them. `UPSTREAM.json` records copied files, upstream/local SHA-256 and this startup-default patch.

Only `main.cpp` (SVColor inputs, ROS-free CLI) and `CMakeLists.txt` (standalone target) are new. This uses EasyColor's actual native renderer and controls, including Before/After/Crossfade, animation progress, point opacity/size, camera frustums and trajectory.

```bash
conda activate svcolor
cd /home/zzy/SVColor
python view_svcolor.py --run output/EasyColor/Campus/20261120_235218
```

The first launch compiles the native program and independently colors two full LiDAR clouds using training photos and the initial/optimized camera poses. Inputs and build files are cached under `.cache/easycolor_viewer/`. Later launches reuse them. No rendering, training, pose localization or metric update is performed. No ROS master or EasyColor checkout is needed at runtime.

System dependencies: a C++17 compiler, CMake, PCL common/io, Eigen3, OpenGL and GLFW3 development files. These are already available on this machine. A graphical desktop session is required to open the window.

`python view_svcolor.py --build-only` compiles only; `--run RUN --validate-only` checks cloud and pose loading without opening a window. `--rebuild` reconstructs the colored-cloud cache.

The pose adapter accepts SVColor's matrix format: `idx timestamp Rcw(9 row-major) tcw(3)`. Packed PCD RGB is accepted as either uint32 (SVColor) or float32 (PCL), preserving the exact color bits.

Rendering/UI behavior remains that of EasyColor; this adapter uses its two-stage mode, as SVColor has no PnP intermediate stage. Startup defaults: **Crossfade, Point Alpha 0.1, Point Size 2**. Change cloud opacity using `Point Alpha`, switch `Cloud Mode`, use animation `Progress` for pose interpolation, and adjust `Camera Size`. Mouse navigation: left-drag rotates, right-drag pans, wheel zooms.
