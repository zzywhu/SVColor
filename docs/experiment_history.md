> 历史实验记录，保留旧命令和当时默认值；正式入口与当前默认配置以根目录 README.md 和 cfg/svcolor.yaml 为准。旧角点入口已迁移到 scripts/legacy/run_corner.py。自动排队脚本不会由正式入口调用。

# SVColor

## GeoSVR 骨干 BA 验证

新入口保留官方 GeoSVR 整图训练、单目先验及不确定性、多视图几何正则、剪枝与细分；在同一密度场上增加 LiDAR 首次返回约束，并交替更新逐帧相机 pose。LiDAR 轨迹固定，不使用 track。

```bash
conda activate svcolor
cd /home/zzy/SVColor
python run_geosvr_ba.py --sequence Campus_obj --steps 20000
```

启动器调用独立的 `geosvr` Conda 环境和 GeoSVR 原版 CUDA 扩展。输入默认为数据集 `pose/pose_init.txt`，413 张图像保持原始 750×750 尺寸，361 张参与场训练、52 张留出。留出 RGB 只用于在冻结场上优化自身相机 pose，不能更新场，因此渲染指标属于“相机定位后的留出渲染”。每 1000 步输出 `mid/`，结束后独立上色 LiDAR 点云并反投影到留出视角评估 pose。

当前数据没有独立的高精度参考表面。留出 LiDAR 的测距和局部法线比较仅称为“LiDAR 一致性”，受测距噪声、轨迹误差和有效射线选择影响，不能据此宣称绝对几何精度或 mesh 精度。pose 主要比较训练图像独立上色后的留出反投影 PSNR，渲染比较留出图像 PSNR/SSIM。

反投影 PSNR 是逐像素图像一致性指标，也受点云几何、遮挡、采样和颜色迁移影响，不等于清晰度或独立的 pose 真值精度。`scripts/audit_reprojection_frame.py` 可复算指定帧并交叉组合两套上色点云与 query pose，区分颜色和反投影位姿对分数的影响。亮度拟合、模糊和位移测试仅作诊断，不替代正式原图计分。

相机像素约定用 `--camera-pixels legacy|opencv` 显式记录。默认 `legacy` 保留已有调度对照：OpenCV 内参原样导出，原生 CUDA 的 `index + 0.5` 射线与点云投影有半像素差异。`opencv` 在导出给光栅器的主点上加 0.5，原始内参保持不变，同时同步 BA 和 PGSR 深度几何；训练及留出定位使用一致约定。`scripts/check_geosvr_camera.py --output PATH` 已用实际 CUDA 射线检查：修正后回投原始像素的最大误差约 1.5e-5 像素，深度反投影与 PGSR 一致。半像素正确性不代表长训练质量已经验证，也不足以解释第 000 帧约 9 像素的偏差。

实验性调度通过 `--schedule coupled` 启用，尚未替代默认调度。20,000 步时，从第 1,000 步开始尝试 BA；每次接受 pose 更新后，地图至少更新 361 步且实际覆盖所有训练视角，才执行下一次 BA 或待处理的剪枝/细分。结构更新优先于已到期的下一轮 BA，防止结构调整一直被推迟。低贡献体素连续两次确认后才剪除；结构调整延长到第 18,000 步附近，pose 更新最晚到第 17,000 步，为地图预留至少 3,000 步恢复。像素位移连续三轮足够小时降低 BA 频率；达到预算截止不代表 pose 已收敛，实际状态记录在 `schedule_events.jsonl`。

```bash
python run_geosvr_ba.py --sequence Campus_obj --steps 20000 --schedule coupled
```

`scripts/run_geosvr_schedule_study.py` 直接启动新调度，与已完成的相同输入、预算、损失和体素 SH 基线比较。结束后在本次运行的 `schedule_comparison/` 输出整图及近/远景留出渲染指标、远景细节拼图和独立上色的共同有效像素反投影指标。近/远景掩码来自两种 query pose 下共同有效的独立 LiDAR 支撑，不是稠密语义分割。

高阶 SH 的独立实验开关为 `--sh-warmup 5000 --sh-ramp 1000`：前 4,999 步只使用 SH0，第 5,000/6,000/7,000 步分别开放到一/二/三阶，最终容量保持一致。默认 `--sh-warmup 0` 保留官方从三阶开始的行为。此开关尚未完成长训练验证，不属于已验证的正式配置；当前首轮调度实验保持官方 SH 策略。

调度对照入口也支持 `--variant early_ba`（仅提前并加密 BA，结构和学习率仍按原生流程），以及 `--variant slow_ba`、`--variant sh_warmup`。`slow_ba` 从 BA 间隔为 500 的参考组出发，仅改为 1000；`sh_warmup` 继承参考组的调度，只改变高阶 SH 开放时间。每组均从同一初始 pose 新建场，不是从参考组 checkpoint 续训；这些选项不会自动启动或排队。`--variant camera_pixels` 仅启用上述 OpenCV 相机适配，比较报告显式标记相机模型对照；纯调度对照拒绝混用像素约定，checkpoint 续跑也不能更换约定。`--variant no_lidar` 仅关闭 LiDAR 测距 loss，其他监督和调度保持参考设置；报告显式声明监督对照。

`--variant no_recovery` 单独去掉 pose 更新后的地图恢复门控，`--variant single_prune` 单独将低贡献剪枝确认次数从二次改为一次，同样要求已完成的 coupled 参考组。底层开关为 `--map-recovery coverage|steps|none` 和 `--prune-confirmations 1|2`；默认仍是完整视角覆盖与二次确认。这些是用于验证机制的实验选项，未验证前不替代当前配置。多组比较可用 `--additional-run LABEL PATH`，所有方法统一取共同有效像素。

新运行每 5,000 步及最后一步，在 `geosvr/checkpoints/` 保存完整精度模型、SparseAdam 和 SVColor sidecar。sidecar 包含相机、恢复/剪枝状态、LiDAR 采样顺序、相机采样顺序及随机数状态。使用 `--reference-run PATH --load-iteration 10000 --restore-state` 可从完整三件套继续到参考运行原定的结束步数，结果写入新的时间戳目录；该模式继承参考输入和调度。只指定 `--reference-run` 则保留原来的“只加载模型、重建优化器”语义。完整状态续跑保留原始细分倍率和学习率预热基准。固定相机的 20 步连续/第 10 步恢复检查中，采样、RNG、学习率和相机状态一致，原生留出渲染 PSNR 相差约 1e-8 dB；CUDA 参数仍有小量非确定性差异，不保证逐比特复现。

调度实验意外中断时，可给同一 `--variant` 和 `--reference-run` 加上 `--resume-run INTERRUPTED_RUN --load-iteration 10000`。它只恢复相同参考组下已失败的同种实验，输出到新时间戳目录。比较通过 `--allow-restored-prefix` 验证模型、优化器和 sidecar 均链接自完整继承链，并按前缀加续跑的有效预算匹配；日志分别记录续跑成本和前缀来源，不把后半程耗时当成全程耗时。只有模型、没有完整状态的续跑不能冒充完整预算对照。

`scripts/run_geosvr_lr_study.py --reference-run PATH` 将已完成运行的最后 2,000 步分成“保留原生 LR 衰减”和“不衰减”两条完整状态续跑。要求相同的共享 checkpoint、已结束的训练相机 BA 和尾段内实际存在的 LR 下降；逐组核验最终 LR 与不变的训练相机，并统一有效像素比较结果。仅执行尾段，时间不冒充两次独立全程训练。Campus_obj 已完成此对照：原生衰减续跑与此前结果仅差约 0.0007 dB；取消衰减的整图 PSNR 只增加 0.011 dB，SSIM 降低约 0.007。使用相同查询 pose 交叉比较时，保留衰减的场在两套查询下都高约 0.14 dB、0.013 SSIM，因此目前保留原生衰减。训练相机在此尾段不变，反投影差异反映留出定位对场的响应。

`scripts/cross_render_geosvr.py --run LABEL PATH --run LABEL PATH --output-dir PATH` 对已完成的体素 SH 场交叉使用各组最终相机查询：同一列 pose 和内参相同，只换冻结场。它不额外训练或定位相机，用于检查场与相机的共同适应；对角线必须复现已有留出指标。需在 GeoSVR 环境中，将其 CUDA 和源码放在 `PYTHONPATH` 前面；混用像素约定必须显式加 `--allow-camera-pixels-change`。这项诊断不能提供独立 pose 真值。

`scripts/check_heldout_convergence.py RUN` 在冻结场上保存第 4、8、12 轮定位快照，各轮含 4 次 LM 更新，训练相机保持不变。原来的 `pose_final.txt` 和四轮评分保留；额外结果在 `heldout_convergence/`。默认每轮重抽候选图像块，`--sampling fixed` 是独立的诊断选项，结果写入 `heldout_fixed_samples/`。固定采样虽能使更新趋近零，但本次共同像素比较的反投影 PSNR 更低，并出现两个严重退化视角，因此不采用它作为正式策略。此脚本同样需要 GeoSVR 环境和对应的 CUDA/源码路径。

比较器增加 `--localization-rounds 12` 后，所有方法必须已有相同预算的定位快照及全尺寸留出 PNG，报告另存到 `schedule_comparison_round12/`。缺少快照或使用了不同采样策略会拒绝比较。Campus_obj 的两组已完成场均受益于增加定位预算；目前原调度和 OpenCV＋提前 BA 的十二轮留出渲染分别为 23.55 和 24.27 dB，独立上色反投影在共同像素上为 19.94 和 20.57 dB。仍有一帧反投影明显退化，尚不能宣称所有相机都已达到同等精度。正在训练的各组继续保留原四轮流程，再统一追加十二轮评估。

```bash
# 相同 LiDAR 权重与两万步预算，仅关闭/打开相机 BA；自动顺序执行并评估
python scripts/run_geosvr_ba_comparison.py --steps 20000
```

角点 SH 对照使用独立的 `third_party/GeoSVR_Corner` CUDA 扩展：SH0 与全部高阶 SH 共享密度角点索引，在射线中点对角点颜色做三线性插值，场训练和 BA 射线使用相同积分定义。BA 的解析梯度包含颜色空间插值和 SH 视角方向两条路径。目前对应官方 `triinterp1` 配置。细分时三线性继承所有 SH 系数，剪枝时保留共享角点并同步优化器。显存较大的 SH 继承和 BA 射线按块处理。

```bash
python run_geosvr_ba.py --sequence Campus_obj --steps 20000 --color-layout corner
```

“角点 SH0＋体素高阶 SH”使用 `--color-layout corner_sh0`，以及独立的 `third_party/GeoSVR_Mixed` 扩展。SH0 在体素内插值，高阶 SH 每体素计算一次，合成后再截断负颜色；BA 射线采用相同定义。细分时插值继承 SH0，复制父体素高阶 SH 给子体素。这个选项只改变颜色布局，保留当前 BA 约束、固定内参和训练调度。

```bash
python run_geosvr_ba.py --sequence Campus_obj --steps 20000 --color-layout corner_sh0

# 等全角点 SH 对照完成评估后，短测并自动启动 SH0 角点对照
python scripts/queue_geosvr_corner.py \
  --after output/EasyColor/Campus_obj/geosvr_corner_queue.json \
  --state output/EasyColor/Campus_obj/geosvr_mixed_queue.json \
  --color-layout corner_sh0
```

新对照结束后会重算“初始 pose、体素 SH、全角点 SH、角点 SH0”四种独立上色点云的共同有效留出像素，同时拼接三种训练布局的 RGB、深度和法向，结果在新实验的 `sh_comparison/`。

先用 `scripts/check_geosvr_corner.py` 核对 CUDA 与 BA 射线的一致性、SH/密度参数梯度、六自由度 pose 梯度及细分/剪枝/保存加载。`scripts/queue_geosvr_corner.py` 可等待已运行的对照结束，再自动执行上述检查、短测、角点训练及对比。对比脚本会重新构建初始 pose、体素 SH BA、角点 SH BA 的三个独立彩色 LiDAR 点云，统一在三者共同有效的留出像素上评分。

角点 CUDA 反向将 8 个密度和 24 个颜色梯度打包为 32 通道，按线程错开原子写回通道；细分梯度单独累积，保留原来的细分优先级定义。750×750 原图、1.5 倍内部光栅化采样、SH 三阶的同 checkpoint 测量中，早期粗网格反向从约 217 ms 降至 102 ms，细网格从约 15.8 ms 降至 14.7 ms。上述是单次整图渲染反传基准，完整训练还包含第二次更新、LiDAR、BA 和细分。`scripts/benchmark_geosvr_corner.py` 可复测；本次结果随重启实验保存在 `performance/summary.json`。

结果保存在 `output/EasyColor/Campus_obj/<时间戳>/`。此入口仍在验证，下面的正式入口尚未切换。

## 正式训练

```bash
conda activate svcolor
cd /home/zzy/SVColor
python run_svcolor.py --dataset EasyColor --sequence Campus_obj
```

正式流程使用原版 SVRaster 的整图训练、剪枝、细分和 SH。默认训练 30,000 步，从第 2,000 步开始每隔 1,500 步更新逐帧相机位姿。相机位姿块使用跨视角原图块和 SH 渲染光度梯度。LiDAR 轨迹固定，原始测距继续监督体素密度。可用 `--scene-steps`、`--pose-start` 和 `--pose-every` 调整训练预算。

默认从第 16,000 步开始，在 2,000 步内渐增 GeoSVR 表面修正和近景深度法线一致性。相机位姿、密度和 SH 继续交替更新。表面修正权重为 1e-6，法线一致性权重为 0.001。使用 `--geometry-regularization off` 可关闭新增几何项，使用 `--geometry-from` 可调整启用时间。

```mermaid
flowchart LR
    L[固定轨迹的 LiDAR 测距] -->|首次返回约束| F[共享密度与 SH 场]
    I[训练原图] -->|整图 RGB 和 SSIM| F
    F -->|可信深度和 SH 光度梯度| P[逐帧相机位姿]
    P -->|更新射线和跨视角关系| F
    G[渐增的表面修正与法线一致性] --> F
```

默认每 1,000 步检查体素细分和剪枝，细分截止为第 24,000 步，剪枝截止为第 27,000 步，最后 3,000 步固定体素布局继续优化。前景和背景合计的体素细分数量上限为 10,000,000。

默认从 T7 的 `/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio/<序列>/` 加载 `all_image/`、`all_pcd_body/`、`lidar_poses.txt` 和 `pose/pose_init.txt`。可用 `--capture-root`、`--data-dir`、`--initial-pose` 和 `--calibration` 指定输入。默认相机标定为 `cfg/easycolor_r3lio_calibration.yaml`。

默认按时间顺序每八帧留出一帧。训练相机优化结束后，通过冻结的场和训练位姿单独配准留出相机。留出原图只用于配准自身位姿和评分。使用 `--test-every 0` 可用全部相机训练并跳过留出评分。

输出按 `output/<数据集>/<序列>/<北京时间 YYYYMMDD_HHMMSS>/` 保存。根目录的 `pose_init.txt` 和 `pose_final.txt` 保存输入和最终相机位姿。`joint_ba/` 保存场的 checkpoint 和相机位姿更新日志。`comparison/easycolor_reprojection/` 保存留出 RGB 渲染、反投影拼图、逐帧 PSNR 和汇总。反投影沿用 EasyColor 的原始 LiDAR 扫描上色流程。各组使用自己的 LiDAR 轨迹将扫描变到世界系，用各自训练相机和原图经深度缓冲独立上色，再用各自的留出相机位姿反投影。PSNR 在共同有效像素上计算，同时记录每组覆盖率。

每 1,000 步保存一张 `mid/<迭代次数>.jpg`，包含四个代表训练视角。每行依次是原图、渲染 RGB、SVRaster 密度法线和中值深度法线。

## 几何反馈验证

`--geometry-regularization surface` 启用 GeoSVR 的 CUDA 表面修正和近景深度法线一致性。`--geometry-regularization multiview` 进一步加入可反向更新密度的 7×7 平面图像块 NCC 与目标视角深度一致性。正式入口的 `--geometry-from` 默认为 16,000，之后 2,000 步内线性增加正则权重。几何图像块每四步计算一次，使用独立随机数流。相机块继续从完整场求解逐帧位姿。扩展通过 `pip install ./cuda --no-build-isolation` 编译，启用几何模式时会检查内核功能标记。

几何更新使用训练相机、30 米以内的高不透明度表面、深度连续区域及目标视角可见性筛选。目标深度在本次几何更新中固定，源视角深度和法线保持梯度。相机更新与场更新交替执行，LiDAR 轨迹始终固定，RGB 沿用官方整图训练及前背景体素。上游来源与实际移植范围记录在 `UPSTREAM.json`。

```bash
python scripts/validate_geosvr.py --sequence Campus --manifest /tmp/svcolor_geosvr_campus.json
python scripts/compare_geometry_runs.py /tmp/svcolor_geosvr_campus.json
```

对照脚本分别运行 `off`、`surface` 和 `multiview`，默认每组 30,000 步、从第 4,000 步启用正则。可加 `--geometry-from 16000` 复验正式默认时机。各次运行保存于标准时间戳目录。汇总写入最后一组的 `comparison/geosvr/`，包含共同有效像素上的 EasyColor 点云反投影 PSNR、逐帧差值、留出 RGB 评分、交叉相机位姿渲染评分、共同 LiDAR 射线的测距及平面法线误差，以及 RGB、深度和法线拼图。

本轮完成 Campus 三组早启用对照，以及 Campus_obj 的早启用和延后启用对照。表面修正与法线一致性在两个场景均降低了共同 LiDAR 样本的测距及法线误差。反投影与 RGB 的收益随场景和启用时间变化。正式默认采用 Campus_obj 上更接近基线反投影与渲染质量的延后方案。完整数据分别位于 `output/EasyColor/Campus/20261119_222638/comparison/geosvr/` 和 `output/EasyColor/Campus_obj/20261119_232008/comparison/geosvr/`。这是两个场景、单随机种子的验证。

### LiDAR 表面约束对照

```bash
python scripts/validate_lidar_surface.py \
  --reference output/EasyColor/Campus_obj/20261119_232008 \
  --updates 5000
```

从同一个已完成的 checkpoint 出发，固定所有相机位姿、LiDAR 轨迹和体素布局，仅继续更新共享密度与 SH。A 组保留现有表面正则和 ±15 cm 首次返回带，B 组将高置信度测量的返回带收窄到 ±5 cm，C 组在 B 的基础上加入权重 0.001 的 LiDAR 平面法线约束。三组使用相同的新优化器状态、最终阶段学习率、训练图像顺序和每步 512 条共同有效 LiDAR 射线。默认各继续更新 5,000 次。

置信度只使用训练 LiDAR 扫描。20 点与 50 点邻域的 PCA 法线必须一致，邻域半径小于 0.5 m，平面标准差小于 2 cm，且在前后各六个训练扫描中至少获得两次重叠平面确认。跨扫描点面误差须小于 3 cm，法线夹角小于 10°，并排除掠射角。C 组在测量落点处监督三线性密度梯度方向，梯度直接更新角点密度。

输出保存在标准时间戳目录，各组有自己的 `mid/` 和 `joint_ba/`。`comparison/` 保存同一套相机位姿下的留出 RGB、深度、法线拼图和评分，以及 32 个独立留出 LiDAR 扫描上共同有效射线的测距与法线误差。参考 checkpoint 的留出相机已用各自图像配准，这次对照冻结并复用这些位姿。留出 RGB 不参与本轮场训练。本轮没有相机或 LiDAR 位姿变化，EasyColor 原始点云上色反投影相同，因而这里只筛选表面约束，不报告位姿提升。

Campus_obj 本轮结果位于 `output/EasyColor/Campus_obj/20261120_104145/`。在 10,272 条共同有效的独立留出射线上，A/B/C 的测距中位误差为 6.47/6.37/6.37 cm，法线中位误差为 38.79/38.92/38.79°，留出 RGB PSNR 均约 24.487 dB。窄带只有约 1 mm 的总体测距收益，新增法线项尚未改善整体留出法线质量。它在受监督训练落点处将法线中位误差从 A 的 27.97° 降到 C 的 9.72°，但此诊断不能作为泛化收益。正式默认配置保留原方案。

可用 `python scripts/validate_lidar_surface.py --diagnose <本轮输出目录>` 复查测量落点处和实际渲染表面处的法线，诊断写入 `comparison/training_surface_diagnostic.json`。源 checkpoint 哈希、完整相机表与体素布局一致性检查见本轮的 `source_verification.json`。

## 实验入口

纯 LiDAR 几何独立验证使用 `python scripts/validate_lidar_geometry.py`。默认在 Campus_obj 的 412 个训练扫描上使用全部有效返回，按打乱后的完整测量池逐轮遍历，每步 8,192 条射线。默认对照 `RangeNormal` 与 `Consistency`，两组都有首次返回、渲染测距和 LiDAR 平面法线监督，后一组额外加入深度—法线一致性。相机和 LiDAR 位姿固定，SH 冻结，RGB 只用于拼图定位。使用 `--ablation normal` 可复现测距组与加法线组的旧对照。

独立验证默认采用 8、9、10、11 四个 Octree 层级，每层更新 1,500 次。细分选择受训练测量落点支撑的体素，使用官方三线性细分继承密度，每层重新建立密度优化器。这是针对纯 LiDAR 的细分选择依据，未使用官方图像贡献度选择规则。法线由单扫描 20/50 点邻域 PCA 估计，并由其他训练扫描的平面一致性确认。留出扫描从不参与初始化、法线估计或训练。

验证输出保存于标准时间戳目录。各组目录分别保存训练日志和可由原版模型加载的 checkpoint，`mid/<步数>.jpg` 每 1,000 步输出原图、深度、密度法线和中值深度法线。`comparison/` 保存 32 个独立留出扫描的逐射线评估与深度、法线拼图。已有 RGB＋LiDAR 联合训练场仅作背景参考，其训练预算和体素布局与本实验不同。

纯 LiDAR 深度—法线一致性每四步选取至多 256 个可靠中心，在各自 LiDAR 原点周围构建四条邻近射线。从它们的渲染测距恢复三维局部法线，与中心密度梯度法线比较，梯度同时回传到深度与法线。只保留不透明、深度连续并接近真实测距的局部表面，额外邻近射线没有伪造的测距标签。权重默认为 0.1，几何启动后渐增，可用 `--consistency-weight`、`--consistency-every` 和 `--consistency-patches` 调整。

添加 `--prune-unsupported` 可额外输出 `ConsistencyPruned20mm`，它是同一训练场的剪枝副本，没有额外训练。只删除中心到全部训练测量的距离超过体素半对角线加支撑余量的体素，余量默认 2 cm。使用 `--prune-margins .05 .02 0` 可同时比较三档，余量越小剪枝越强。对已完成的运行可用 `python scripts/validate_lidar_geometry.py --prune-only <运行目录> --prune-margins .02 0` 追加副本与评估，已有同名副本不会覆盖。`comparison/support.jpg` 用红色标出离训练测量超过 10 cm 的渲染表面，用黄色标出面积至少八像素的独立图像分量。这些是支撑诊断，不是天空或噪声的语义标签。留出扫描不用于训练、筛选或剪枝。

独立入口默认直接读取原始数据及 `pose/pose_init.txt`，相机只用于几何预览。使用 `--manifest <input_manifest.json>` 可复用既有预览相机，使用 `--reference <joint_ba目录>` 可增加已有联合场的评估参考。重新评估已有输出可运行 `python scripts/validate_lidar_geometry.py --evaluate-only <运行目录>`。

Campus_obj 的完整纯 LiDAR 对照位于 `output/EasyColor/Campus_obj/20261120_133149/`。训练池有 2,531,165 条测量和 768,944 条可靠法线，每组更新 6,000 次、访问 49,152,000 条射线，最终有 6,693,984 个体素，最细边长约 2.99 cm。测距组与加法线组的共同有效射线测距中位误差为 3.77/3.71 cm，法线中位误差为 49.18/40.08°，有效射线比例为 63.67/65.39%。地面法线误差从 41.72° 降到 27.23°，立面未改善。该场可作为几何初始化候选，尚未并入正式训练默认流程。

深度—法线一致性及更强剪枝对照位于 `output/EasyColor/Campus_obj/20261120_135155/`。两组同起点各训练 6,000 步，SH 与全部位姿冻结。随后只在一致性组的同一个 checkpoint 上追加 5/2/0 cm 余量剪枝，体素数分别为 6,455,165、5,510,741、2,931,301，四个检查视角的无测量支撑像素分别为 6,117、4,576、5,179，有效留出射线比例分别为 66.08%、66.05%、62.26%。在全部对照的共同射线上，2 cm 方案保持约 3.70 cm 测距中位误差；0 cm 方案损失覆盖率。当前建议采用 2 cm 余量，仍保留其他强度结果。`comparison/pruning_support.jpg`、`pruning_depth.jpg` 和 `pruning_normal.jpg` 保存强度对照图。加入更强剪枝后共同有效射线集合发生变化，最新评分统一来自 `comparison/summary.json`。

`run_svraster_ba.py` 保留固定相机和共享场的历史对照，也可显式使用 `--camera-sh-weight 0.25 --optimize-lidar --reference-run <固定 LiDAR 运行目录>` 复现实验版 LiDAR 关键帧联合优化。此时反投影读取实验版导出的优化 LiDAR 轨迹。新建实验默认也读采集目录的 `pose/pose_init.txt`。复用旧数据配置时通过 `--prepared` 或 `--reference-run` 保留原实验输入。

之前的角点 SH0 后端可用 `python run_svcolor.py --backend corner --sequence Campus_obj` 运行。该后端仍支持 `--far-voxels --full-image --full-image-backend tile`、`--split-priority contribution`、`--skip-mesh` 和 `--geometry`。固定密度的位姿实验可用 `python run_svcolor.py --mode pose --rounds 64` 运行。

本机使用 Conda 环境 `svcolor`（`/home/zzy/anaconda3/envs/svcolor`）、Python 3.10、PyTorch 2.7.1 和 CUDA 11.8。依赖版本记录在 `environment-easycolor.json`。上游实现和校验记录见 `UPSTREAM.json`。下方为 SVRaster 的重建、渲染和网格提取说明。

---

![teaser](./asset/teaser.jpg)

### [Project page](https://svraster.github.io) | [Arxiv](https://arxiv.org/abs/2412.04459) | [jupyter notebooks](./notebooks/)

<details>
<summary>Paper abstract</summary>
We propose an efficient radiance field rendering algorithm that incorporates a rasterization process on adaptive sparse voxels without neural networks or 3D Gaussians. There are two key contributions coupled with the proposed system. The first is to adaptively and explicitly allocate sparse voxels to different levels of detail within scenes, faithfully reproducing scene details with 65536^3 grid resolution while achieving high rendering frame rates. Second, we customize a rasterizer for efficient adaptive sparse voxels rendering. We render voxels in the correct depth order by using ray direction-dependent Morton ordering, which avoids the well-known popping artifact found in Gaussian splatting. Our method improves the previous neural-free voxel model by over 4db PSNR and more than 10x FPS speedup, achieving state-of-the-art comparable novel-view synthesis results. Additionally, our voxel representation is seamlessly compatible with grid-based 3D processing techniques such as Volume Fusion, Voxel Pooling, and Marching Cubes, enabling a wide range of future extensions and applications.
</details>

**Updates:**
- Jun 6, 2025: Major code refactoring. Add [document](./articles/model_creation_tutor.md) to create model from voxels or points in a differentiable way.
- Mar 18, 2025: Revise literature review. Support depthanythingv2 relative depth loss and mast3r metric depth loss for a better geometry.
- Mar 8, 2025: Support ScanNet++ dataset. Check the [benchmark](https://kaldir.vc.in.tum.de/scannetpp/benchmark/nvs) for our results on the 3rd-party hidden set evaluation. Our [short article](./articles/scannetpp_dataset.md) may be helpful if you want to work on scannet or indoor environement.

## Install
1. Install Pytorch first. The tested versions are `1.13.1+cu117` and `2.5.0+cu124`.
2. May need to install cuda-toolkit for your virtual environment that is aligned with the installed pytorch:
    - `conda install -y -c "nvidia/label/cuda-11.7.0" cuda-toolkit`
    - `conda install -y -c "nvidia/label/cuda-12.4.0" cuda-toolkit`
3. `pip install -r requirements.txt` for other packages.
4. `pip install -e cuda/` for sparse voxel CUDA rasterizer and some utilities.


## Reconstructing your own capture
Below go through the workflow for reconstruction from a scene capturing. Check [example.ipynb](./notebooks/example.ipynb) for an actual example.

### Data preparation
We recommend to follow [InstantNGP](https://github.com/NVlabs/instant-ngp/blob/master/docs/nerf_dataset_tips.md#colmap) video or images processing steps to extract camera parameters using COLMAP. [NerfStudio](https://docs.nerf.studio/quickstart/custom_dataset.html) also works.

We now only support pinhole camera mode. Please preprocess with `--colmap_camera_model PINHOLE` of InstantNGP script or `--camera-type pinhole` of NerfStudio script.

### Scene optimization
```bash
python train.py --eval --source_path $DATA_PATH --model_path $OUTPUT_PATH
```
All the results will be saved into the specified `$OUTPUT_PATH` including the following results:
- `config.yaml`: The config file for reproduction.
- `pg_view/`: Visualization of the training progress. Useful for debugging.
- `test_stat/`: Some statistic during the training.
- `test_view/`: Some visualization during the training.

The configuration is defined by the following three, the later overwrites the former.
- `src/config.py`: Define the configuable setup and their initial values.
- `--cfg_files`: Sepcify a list of config files, the later overwrites the former. Some examples are under `cfg/`.
- command line: Any field defined in `src/config.py` can be overwritten through command line. For instances: `--data_device cpu`, `--subdivide_save_gpu`.

Like InstantNGP and other NeRF variants, defining a proper main scene bounding box is crucial to quality and processing time. Note that the main scene bound is defined for the main 3D region of interest. There are another `--outside_level` (default 5) Octree levels for the background region. The default main scene bound heuristic may work well in many cases but you can manually tweak them for a better results or covering new type of capturing trajectory:
- `--bound_mode`:
    - `default`
        - Use the suggested bbox if given by dataset. Otherwise, it automatically chose from `forward` or `camera_median` modes.
    - `camera_median`
        - Set camera centroid as world origin. The bbox radius is set to the median distance between origin and cameras.
    - `camera_max`
        - Set camera centroid as world origin. The bbox radius is set to the maximum distance between origin and cameras.
    - `forward`
        - Assume [LLFF](https://github.com/Fyusion/LLFF?tab=readme-ov-file#local-light-field-fusion) forward-facing capturing. See `src/utils/bounding_utils.py` for detail heuristic.
    - `pcd`
        - Use COLMAP sparse points to compute a scene bound. See `src/utils/bounding_utils.py` for detail heuristic.
- `--bound_scale`: scaling the main scene bound (default 1).

For scenes with background masked out, use `--white_background` or `--black_background` to specify the background color.

Other hyperparameter suggestions:
- Ray termination
    - `--lambda_T_inside 0.01` to encourage rays to stop inside the Octree. Useful for real-world scenes.
    - `--lambda_T_concen 0.1` to encourage transmittance to be either 0 or 1. Useful for scenes whose background pixels are set to white or black. Remember to set either `--white_background` or `--black_background` in this case.
- Geometry
    - `--lambda_normal_dmean 0.001 --lambda_normal_dmed 0.001` to encourage self-consistency between rendered depth and normal.
        - Also cite [2dgs](https://arxiv.org/abs/2403.17888) if you use this in your research.
    - `--lambda_ascending 0.01` to encourage density to be increasing along ray direction.
    - `--lambda_sparse_depth 0.01` to use COLMAP sparse points loss to guide rendered depth.
        - Also cite [dsnerf](https://arxiv.org/abs/2107.02791) if you use this in your research.
    - `--lambda_depthanythingv2 0.1` to use depthanythingv2 loss to guide rendered depth.
        - It uses the huggingface version.
        - It automatically saves the estimated depth map at the first time you activate this loss for the scene.
        - Also cite [depthanythingv2](https://arxiv.org/abs/2406.09414) and [midas](https://arxiv.org/abs/1907.01341) if you use this in your research.
    - `--lambda_mast3r_metric_depth 0.1` to use the metric depth derived from MASt3R to guide the rendered depth.
        - You need to clone MASt3R and install all its dependency.
        - You also need to set `--mast3r_repo_path {abs_path_to_mast3r_repo}`.
        - It automatically saves the estimated depth map at the first time you activate this loss for the scene.
        - Also cite [MASt3R](https://arxiv.org/abs/2406.09756) and [DUSt3R](https://arxiv.org/abs/2312.14132) if you use this in your research.
- `--save_quantized` to apply 8 bits quantization to the saved checkpoints. It typically reduce ~70% model size with minor quality difference.

### Measuring FPS
```bash
python render.py $OUTPUT_PATH --eval_fps
```

### Rendering views
- Rendering full training views:
    - `python render.py $OUTPUT_PATH --skip_test --rgb_only --use_jpg`
- Rendering testing views and evaluating results:
    - It only works when training with `--eval`.
    - `python render.py $OUTPUT_PATH --skip_train`
    - `python eval.py $OUTPUT_PATH`
- Render fly-through video:
    - `python render_fly_through.py $OUTPUT_PATH`

### Interactive viewer
```bash
python viz.py $OUTPUT_PATH
```
You can then navigate the trained scenes using a web browser. Another interactive viewer is in [example jupyter notebook](./notebooks/example.ipynb) using Kaolin. The FPS of the visualizer is bottleneck by streaming images via network protocal, especially when the it runs on remote server.

https://github.com/user-attachments/assets/44f1737a-c4d3-416d-bdf1-da8b3ecad57b

WebGL is now supported. Thanks [samuelm2](https://github.com/samuelm2) for implementing the [svraster-webgl](https://github.com/samuelm2/svraster-webgl/) viewer.

### Meshing
Remember to train with `--lambda_normal_dmean 0.001 --lambda_normal_dmed 0.001` to get a better geometry. Using sparse depth from COLMAP may also help `--lambda_sparse_depth 0.01`. After the scene optimization completed, run:
```bash
python extract_mesh.py $OUTPUT_PATH
```

### Fusing 2D modality
We can fuse 2D vision foundation feature or sementic segmentation results into voxels easily and instantly. The fusion can naturally smooth out the multi-view inconsistent predictions. More video results are in the [project page](https://svraster.github.io/).
- [demo_segformer.ipynb](./notebooks/demo_segformer.ipynb)
    - We run Segformer to estimate 2D semantic segmentation for all the training views and fuse the 2D semantic into 3D sparse voxel field.
    - ![fusing_segformer](asset/fusing_segformer.jpg)
- [demo_vfm_radio.ipynb](./notebooks/demo_vfm_radio.ipynb)
    - We do Voxel Pooling first as RADIOv2.5 feature is high-dimensional (768 dim). The fusion step is the same as for Segformer.
    - The final fields are a coarser vision foundation model feature field and a density field in original high-resolution.
    - ![fusing_radio](asset/fusing_radio.jpg)


## Documents
- Check [model_creation_tutor](./articles/model_creation_tutor.md) for a tutorial on various ways to create a model instance.
- Check [model_functions](./articles/model_functions.md) for the properties and functions of a model instances.


## Experiments on public dataset

**Note:** Be sure to double check the following two experimental details which has non-trivial impact to the quantitative results.
- Ground-truth downsampling: Results from (1) the internal downsampling `--res_downscale` and (2) the preprocessed down-sampled images specified by `--image_dir_name` are very different. We follow the original 3DGS to use `--image_dir_name`.
- LPIPS input scale: We follow the original 3DGS to use RGB in range of [0, 1] as default. The correct implementation should be in [-1, 1] which is reported as the corrected LPIPS by `eval.py`.

### Download the 3rd-party processed datasets
- Novel-view synthesis
    - [Mip-NeRF360 dataset](https://jonbarron.info/mipnerf360/)
    - [T&T and DeepBlending dataset](https://github.com/graphdeco-inria/gaussian-splatting#running)
    - [Synthetic NeRF dataset](https://www.matthewtancik.com/nerf/)
    - [Scannet++ dataset](https://kaldir.vc.in.tum.de/scannetpp/)
        - Check [scripts/scannetpp_preproc.py](./scripts/scannetpp_preproc.py) for pre-processing.
- Mesh reconstruction
    - [DTU dataset](https://github.com/Totoro97/NeuS)
        - Check [scripts/dtu_preproc.py](./scripts/dtu_preproc.py) for pre-processing.
    - [Tanks&Temples dataset](https://github.com/hbb1/2d-gaussian-splatting)

### Running base setup
```bash
exp_dir="baseline"
other_cmd_args=""

# Run training
./scripts/mipnerf360_run.sh     output/mipnerf360/baseline     $other_cmd_args
./scripts/synthetic_nerf_run.sh output/synthetic_nerf/baseline $other_cmd_args
./scripts/tandt_db_run.sh       output/tandt_db/baseline       $other_cmd_args
./scripts/dtu_run.sh            output/dtu/baseline            $other_cmd_args
./scripts/tnt_run.sh            output/tnt/baseline            $other_cmd_args

# Summarize results
python scripts/mipnerf360_stat.py     output/mipnerf360/baseline
python scripts/synthetic_nerf_stat.py output/synthetic_nerf/baseline
python scripts/tandt_db_stat.py       output/tandt_db/baseline
python scripts/dtu_stat.py            output/dtu/baseline
python scripts/tnt_stat.py            output/tnt/baseline
```


## Acknowledgement
Our code is originally developed on the amazing open-source codebase: [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization). The codebase has been very different now.

If you find our work useful in your research, please be so kind to give us a star and citing our paper.
```bibTeX
@inproceedings{svraster,
  author       = {Cheng Sun and
                  Jaesung Choe and
                  Charles Loop and
                  Wei{-}Chiu Ma and
                  Yu{-}Chiang Frank Wang},
  title        = {Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field
                  Rendering},
  booktitle    = {{CVPR}},
  year         = {2025},
}
```
