# 脚本索引

正式训练：`python run_svcolor.py --sequence Campus_obj`，配置在 `cfg/svcolor.yaml`，实现位于 `src/`。这些脚本不由正式入口自动排队启动。独立可视化使用根目录 `view_svcolor.py --run RUN`，直接启动 EasyColor 原生 PoseVisualizer，不改变训练和评估。

正式基线使用正常整图随机候选采样 `ba_sampling: baseline` 和 BA SH 权重 `ba_sh_weight: 0.25`。有效深度区域采样和关闭 BA SH 均须显式指定实验参数；地图原生 SH 训练始终独立于 BA SH 开关。

| 类别 | 脚本 |
|---|---|
| 正式评估的兼容命令 | `evaluate_geosvr_ba.py RUN`；推荐使用 `run_svcolor.py --evaluate-only RUN`，它会选择正确的 worker 环境 |
| 后端与输入兼容命令 | `patch_geosvr.py`、`prepare_geosvr.py`；实际实现为 `src/geosvr_backend.py`、`src/geosvr_input.py` |
| 独立先验缓存迁移 | `migrate_geosvr_cache.py RUN` |
| 解析梯度、相机、性能检查 | `check_geosvr_ba.py`、`check_geosvr_camera.py`、`check_geosvr_corner.py`、`benchmark_geosvr_corner.py` |
| 冻结场诊断 | `check_heldout_convergence.py`、`cross_render_geosvr.py`、`audit_reprojection_frame.py` |
| 相机变量分解的冻结场对照 | `validate_pose_factorization.py`；物理 LiDAR 和场固定，只改变 camera 优化参数化 |
| 共享体素表面片 BA | 正式入口加 `--pose-parameterization extrinsic-body --pose-backend shared-surface`；`check_shared_surface_ba.py REFERENCE_RUN --output DIR` 为原生 GPU 集成检查 |
| 表面片完整训练对照 | `run_pose_factorization_study.py --reference-run REFERENCE_RUN --parameterization extrinsic-body --pose-backend shared-surface`；训练与匹配基线比较完成后，可用 `finalize_pose_safeguard_study.py STUDY_JSON --frames 94 175 176 177 178 179 180 181 182 183 184 185` 补充逐帧诊断，该脚本不启动训练 |
| 角点 SH0 匹配对照 | `run_pose_factorization_study.py --reference-run REFERENCE_RUN --parameterization extrinsic-body --color-layout corner_sh0`；继承基线预算和调度，只改变颜色布局；GPU 检查增加了隔离密度权重及高阶 SH 后的 SH0 空间位姿梯度检查 |
| 平面 NCC 相机 BA | 正式入口加 `--pose-photo ncc`；`check_geosvr_ncc.py REFERENCE_RUN --output DIR` 检查原生深度／法向构造的完整 patch、相机更新和留出冻结行为；`run_pose_factorization_study.py --reference-run REFERENCE_RUN --pose-photo ncc` 启动匹配的完整训练与比较 |
| 相机可信度调度 | 正式入口加 `--camera-confidence adaptive`；`check_camera_confidence.py REFERENCE_RUN --output DIR` 检查训练相机评分、地图采样、暂停／NCC邻居排除和状态恢复；`run_pose_factorization_study.py --reference-run REFERENCE_RUN --camera-confidence adaptive` 仅跑一个候选，与已有共享外参灰度基线比较 |
| 粗差剔除＋硬白名单 | 正式入口加 `--camera-confidence hard`；`check_hard_camera_filter.py REFERENCE_RUN --output DIR` 在原生 CUDA 环境验证内点 BA、主视角／NCC 邻居严格排除及留出定位；`run_pose_factorization_study.py --reference-run REFERENCE_RUN --camera-confidence hard` 只跑候选，与保留的共享外参基线对比 |
| 前瞻相机＋RGB 回滚 | 已是正式默认；`check_lookahead_pose.py REFERENCE_RUN --output DIR` 在原生 CUDA 环境核对集合外相机固定、整图 RGB 验收及地图／LiDAR 不变。历史不兼容实验须显式加 `--pose-update-policy baseline` |
| LiDAR 支撑 BA 采样 | 正式入口加 `--ba-sampling lidar-supported`；`check_lidar_ba_sampling.py REFERENCE_RUN --output DIR` 检查训练 LiDAR 支撑、可微渲染、冻结场与相机覆盖；`run_pose_factorization_study.py --reference-run REFERENCE_RUN --ba-sampling lidar-supported` 继承前瞻 RGB 基线，只跑采样候选 |
| 逐轮 BA 监督监控 | `monitor_ba_sampling.py --run RUN --reference-run REFERENCE --study STUDY_JSON`；在 `pose_parameterization_comparison/` 持续更新原始／权重等效监督量、计划／可优化／RGB接受相机数 CSV 和趋势图，以及重点帧源组覆盖。只读监控，不启动、停止或修改训练；留出帧不伪记为零观测 |
| 共享外参＋逐帧时间偏移 | 正式入口加 `--pose-parameterization extrinsic-time`；`check_time_pose.py` 为原生 GPU 冻结场集成检查，`audit_time_pose.py RUN` 检查组合关系与逐帧时间偏移 |
| 相机异常修正保护 | 正式入口加 `--pose-parameterization extrinsic-body --pose-safeguard both`；`check_pose_safeguards.py` 检查解析先验、独立 patch 与回退；`finalize_pose_safeguard_study.py STUDY_JSON` 仅等待指定实验并完成评估，不启动训练 |
| 显式训练对照 | `run_geosvr_ba_comparison.py`、`run_geosvr_schedule_study.py`、`run_geosvr_lr_study.py` |
| 实验比较 | `compare_geosvr_schedule.py`、`compare_geosvr_sh.py`、`compare_geometry_runs.py` |
| 角点 CUDA 实验后端 | `patch_geosvr_corner.py`、`patch_geosvr_mixed.py` |
| 原生 GeoSVR 固定位姿基线 | `run_official_geosvr.py` |
| 历史验证 | `validate_geosvr.py`、`validate_lidar_geometry.py`、`validate_lidar_surface.py`、`check_geosvr_pose_recovery.py` |
| 历史人工排队工具 | `queue_geosvr_corner.py`、`run_geosvr_remaining_studies.py`；仅显式调用时执行，当前旧队列已停止 |
| 早期角点流程 | `legacy/run_corner.py`、`legacy/render_corner.py` |
| 上游数据集工具 | DTU、TNT、MipNeRF360、ScanNet++ 等原始脚本，保留供上游功能使用 |

GPU 检查与比较脚本通常需要 `geosvr` 环境，以及与目标运行记录一致的 CUDA、checkout 和仓库路径。正式入口会自动配置这些路径；手动调用研究脚本时应参照其 docstring。历史命令及旧默认值见 `docs/experiment_history.md`。
