# SVColor

SVColor 在同一个 GeoSVR 密度与颜色场中交替优化地图和逐帧相机 pose。LiDAR 轨迹固定，测距监督约束几何；不使用 track、COLMAP 匹配或反射率。地图沿用 GeoSVR 原生整图训练、单目深度先验及不确定性、多视图几何正则、远景体素、剪枝和细分。

## 正式训练

```bash
conda activate svcolor
cd /home/zzy/SVColor
python run_svcolor.py --sequence Campus_obj
```

正式配置自动读取 `cfg/svcolor.yaml`，无需重复传 `--config`。额外 YAML 覆盖正式配置，命令行参数再覆盖 YAML：

```bash
python run_svcolor.py --config cfg/svcolor.yaml --sequence Campus_obj --steps 30000
# 使用已经做过匹配对照的 20,000 步预算
python run_svcolor.py --sequence Campus_obj --steps 20000
# 只打印最终参数，不创建输出、不启动训练
python run_svcolor.py --sequence Campus_obj --dry-run
```

启动器使用 `svcolor` Conda 环境，训练与评估子进程使用独立的 `geosvr` Conda 环境，默认 Python 为 `~/anaconda3/envs/geosvr/bin/python`，可用 `--geosvr-python` 覆盖。CUDA 为默认执行路径。本机已安装的环境无需重新创建；不会使用项目 `.venv`。`CUDA_VISIBLE_DEVICES` 沿用调用者设置，未设置时使用 GPU 0。

默认数据源为 `/media/zzy/T7/SLAM_DATASET/EasyColor-Dataset/r3lio/<sequence>`，读取其 `pose/pose_init.txt`。`--capture-root`、`--calibration`、`--initial-pose` 可覆盖输入。全部图像保留原始尺寸和帧数，不限制视角；Campus_obj 为 413 张 750×750 图像，每八张留出一张，361 张训练、52 张留出。

| 配置 | 正式默认 |
|---|---|
| 训练预算 | 30,000 次原生 GeoSVR iteration |
| 相机 BA | 第 1,000 步开始，每 500 步执行一次，每次 3 次解析 LM 更新 |
| 相机参数化 | 共享外参＋逐帧自由辅助 pose，`extrinsic-body`；真实 LiDAR 固定 |
| 相机更新调度／验收 | `lookahead-rgb`：优化下一采样区间的相机，整图 RGB loss 不降则回滚 pose；相机照常训练 |
| BA 观测采样 | `baseline`：原始灰度纹理 patch＋弱 SH 射线；LiDAR 支撑采样为单独实验选项 |
| BA SH 光度项 | 开启，`ba_sh_weight: 0.25`；BA 内固定密度和 SH，用渲染 RGB 残差约束 pose |
| 地图收敛尾段 | 最后 3,000 步停止训练相机 BA，继续更新地图 |
| LiDAR | 固定轨迹，首次返回测距 loss 权重 0.002 |
| 颜色 | 原生体素 SH3，从训练开始开放，不做 SH0 预热 |
| 剪枝、细分、学习率 | 原生 GeoSVR；保留 0.1 学习率衰减 |
| 相机像素约定 | OpenCV 原始内参与 CUDA 像素中心一致 |
| 留出相机定位 | 冻结场和训练相机，12 轮，每轮 4 次 LM，每轮重采样图像块 |
| 保存 | 每 1,000 步 mid 拼图；每 5,000 步及末步完整 checkpoint |

`mid/<iteration>_pose.png` 同时保存相机锥体图：蓝色为全部相机，正式模式红色为下一地图训练区间计划使用的相机，包含 pose 更新被 RGB 回滚的相机；标题标明区间和数量。最后一次 BA 覆盖全部剩余地图训练尾段。红色不是可信白名单。相机均用当前 pose，坐标为相对初始轨迹均值的米制位置；图中不增加点云或数据文件。前瞻计划、实际采样计数和原生顺序随完整 checkpoint 保存。

配置中的 `schedule: legacy` 表示使用**原生地图调度**，BA 时机由配置中的 `pose_*` 显式指定。它不会启用实验性的 `coupled` 结构等待控制器。30,000 步时，原生地图时间表通过官方 `sche_mult=1.5` 缩放；BA 保持上述间隔，最后一次为第 27,000 步。20,000 步时最后一次 BA 为第 17,000 步。

BA 期间冻结地图，用可靠渲染中值深度引导的跨视角原图图像块残差，以及较弱的 SH RGB 射线残差优化前瞻相机集合。候选 pose 经原生整图 RGB loss 验收，通过才写回，否则保留旧 pose；随后更新原生相机缓存及多视图邻居。没有有限差分 pose 梯度，不剔除地图训练相机。按用户选择，共享外参＋前瞻 RGB 已作为正式基线；这不表示所有帧的反投影都优于旧版，185和301等异常帧仍需改进。

## 输出与评估

输出位置为 `output/<dataset>/<sequence>/<北京时间戳>/`，例如 `output/EasyColor/Campus_obj/20261120_235900/`。可以用 `--output-dir` 显式指定一个不存在的目录。

```text
<run>/
  run.json                    # 输入来源、参数、进程状态、评估协议和最终指标
  svcolor.yaml                # 本次配置来源快照
  resolved_options.json       # YAML 与命令行合并后的选项
  input_manifest.json         # 标定、轨迹、全帧信息与像素约定
  hooks.json                  # GeoSVR 场与 BA 的实际设置
  pose_init.txt
  pose_final.txt              # 全部训练相机和定位后的留出相机
  heldout_pose.json           # 留出定位的逐轮求解记录
  train.log
  evaluation.log
  pose_updates.jsonl
  lidar_updates.jsonl
  lookahead_rgb.jsonl         # 前瞻计划、逐帧 RGB 验收与实际采样核对
  mid/001000.jpg              # 四个代表训练视角，原尺寸拼接
  geosvr/config.yaml          # 实际生效的原生地图配置
  geosvr/checkpoints/         # 模型、优化器、相机/采样器/RNG 三件套
  input/                     # 原图链接、NeRF 相机适配和先验缓存链接
  comparison/
    heldout/<frame>.png        # 全尺寸留出 RGB
    render.jpg                # GT、RGB、中值深度、密度法向
    render_per_frame.csv
    reprojection.jpg          # 各方法独立上色的点云反投影拼图
    reprojection_per_frame.csv # 共同掩码 PSNR 和各自覆盖率
  evaluation.json
```

`mid` 每行只有 **GT RGB｜Render RGB｜密度法向｜中值深度法向**，不存原始张量。训练结束后不渲染全部 train 视角。GeoSVR 自身的日志和预览可能在 `geosvr/` 下增加原生文件。

留出图像可以优化自身相机 pose，但不训练场、不参与点云上色，因此渲染指标属于**定位后的留出渲染质量**。最终渲染和反投影均使用保存的最终 pose。初始组用初始相机、候选组用优化相机，分别按 EasyColor 流程对原始 LiDAR 扫描独立上色；只使用训练图像，再反投影到留出视角，在共同有效像素计算 PSNR，并报告覆盖率。两组都使用固定的原始 LiDAR 轨迹。

反投影 PSNR 反映图像一致性，也受几何、遮挡、点采样和颜色影响，不是独立的位姿真值。留出 LiDAR 测距及法向仅作为传感器一致性指标，不宣称绝对表面精度。

可视化工具独立于训练和评估，不自动向 `comparison/` 写对比图。启动方式：

```bash
conda activate svcolor
python view_svcolor.py --run output/EasyColor/Campus/20261120_235218
```

这里直接启动 **EasyColor 原生 OpenGL＋GLFW＋ImGui 的 `PoseVisualizer`**。其渲染实现、ImGui 和 GLAD 已原样复制到 `src/easycolor_viewer/`；只增加独立 CMake 和 SVColor 输入适配，不依赖 ROS、浏览器或原 EasyColor 工程目录。

首次启动自动编译，并用各自训练相机独立上色原始 LiDAR，生成初始/优化两套完整彩色点云，缓存在 `.cache/easycolor_viewer/`。后续直接加载缓存；不重新训练、定位或更新指标。启动默认 **Crossfade、透明度 0.1、点大小 2**。原生界面保留 `Cloud Mode` 的 Before/After/Crossfade、动画 Progress、`Point Alpha`、`Camera Size`、轨迹、RGB/JET 和鼠标旋转/平移/缩放。

需要桌面图形会话。`--build-only` 只编译，`--run RUN --validate-only` 检查点云和 pose 加载而不打开窗口，`--rebuild` 重建上色缓存。系统依赖为 C++17、CMake、PCL、Eigen3、OpenGL 和 GLFW3；本机已具备。代码来源与许可证见 [原生查看器说明](src/easycolor_viewer/README.md)。

可重新运行已有训练结果的渲染与评估，不重新训练或定位：

```bash
python run_svcolor.py --evaluate-only output/EasyColor/Campus_obj/<run>
# 等价的评估入口
python render_svcolor.py output/EasyColor/Campus_obj/<run>
```

## 恢复与检查

```bash
python run_svcolor.py --reference-run output/EasyColor/Campus_obj/<run> \
  --load-iteration 10000 --restore-state
```

恢复到原运行计划的结束步数，继承原输入、像素约定、BA 和留出定位协议，将结果写入新时间戳目录。需要对应步数的 `_model.pt`、`_optim.pt`、`_svcolor.pt` 三件套。旧四轮定位实验恢复时仍保持四轮，不会悄悄改成十二轮。仅指定 `--reference-run` 而没有 `--restore-state` 是实验性的模型加载续训，会重建优化器。

```bash
# 准备实际输入和命令，但不启动训练
python run_svcolor.py --sequence Campus_obj --prepare-only --output-dir /tmp/svcolor_prepare_check
python -m pytest -q tests/test_svcolor_training.py tests/test_geosvr_cache.py \
  tests/test_geosvr_camera.py tests/test_geosvr_recovery.py tests/test_geosvr_schedule.py
```

## 后端和缓存

正式相机位姿参数化为 `--pose-parameterization extrinsic-body`：

```bash
python run_svcolor.py --sequence Campus_obj --pose-parameterization extrinsic-body
```

该选项只改变相机优化器：`T_cw[i] = E_cl @ B_lw[i]`，同时优化共享外参和每帧辅助 LiDAR pose 副本；原始 LiDAR 轨迹、点云和测距射线保持固定。固定第一张训练图像的辅助 pose 消除分解歧义，但它的相机 pose 仍可随共享外参更新。损失保持当前逐帧相机方案不变，不额外加入辅助轨迹先验；因此这是相同 6N 自由度的参数化对照，不应宣称增加了独立几何约束。结果额外保存 `camera_factorization.json/.npz`，辅助 pose 不用于 LiDAR 监督或点云上色。留出阶段固定训练得到的共享外参和训练相机，仅定位留出相机。

`scripts/validate_pose_factorization.py REFERENCE_RUN` 是原生 GeoSVR 环境下的快速诊断：在同一个冻结场上，两个方案均从原始 camera pose 开始，默认执行相同的 53 个 BA 块（每块 3 次 LM）和 12 轮留出定位，再独立上色、统一有效像素比较。它不会更新密度或颜色，不能冒充完整联合训练。按用户确认，正式默认已采用共享外参＋自由 pose；需要逐帧直接参数化对照时显式指定 `--pose-parameterization camera`。这一选择没有解决所有异常帧，不应理解为位姿跳变已解决。

相机可信度控制地图训练的实验入口：

```bash
python run_svcolor.py --sequence Campus_obj --pose-update-policy baseline --camera-confidence adaptive
```

保留正式灰度 patch、弱 SH 射线项和完整共享外参 BA，不加入 NCC 位姿项、角点 SH0 或新的 pose 正则。每次 BA 后，仅用训练相机统计独立源 patch 数、相机邻接数、图像4×4区域覆盖，以及排除先验／阻尼的局部光度信息。信息矩阵按0.02弧度／0.10米尺度归一，消去本帧旋转后检查平移信息；其他相机暂作条件量，因此不是完整联合 BA 协方差，也不包含 SH 信息。

另采样未参与求解的训练 patch，源中心与拟合中心至少相隔6像素。同时评估两端共同更新，以及每个端点单独更新、另一个端点固定为 BA 前 pose 的结果；仅在两种检查都不佳时归责，保护共享外参带来的协同改善。统计验证误差变化、修正的邻域差异和反向摆动。大幅修正本身不会直接判异常。这些都是当前场上的一致性证据，不是 pose 真值；相同错误表面仍可能通过验证。

用0.6的历史 EMA 平滑评分，地图训练采样权重为 `0.1+0.9*score²`，不再重复乘 loss。连续两轮有异常证据的相机可暂停地图采样，连续两轮重新满足验证条件后恢复。全部训练相机继续参与后续 BA，暂停不删除图像。最多暂停15%，每个连续24帧分组至少保留两帧活动，属于覆盖保护的时间近似。参数均是显式实验设置，尚未证明最优。

GeoSVR 原生地图 NCC 的邻居同时排除暂停相机和权重低于0.3的相机；无合格邻居时跳过该次多视角项，不回退到不可信邻居。低权重相机仍可能低频作为主训练视角；真实 LiDAR 监督独立、保持原权重。原生覆盖／剪枝统计保留全部训练相机，避免仅因暂缓 RGB 训练就剪除对应区域；细分、剪枝的周期和阈值保持不变。留出视角不进入评分或训练池，定位和反投影协议不变。

新增 `camera_confidence.jsonl`、`camera_confidence_latest.json/.csv`，记录逐帧信息、验证残差、权重、暂停状态、上一阶段采样次数和邻居筛选数量；完整 checkpoint 侧车保存评分历史和独立采样 RNG。该选项默认 `off`，尚未推广。相机的 BA 残差本身没有降权，因此不可信帧仍可能影响相邻相机的联合求解，需要通过这组实验判断实际收益。

粗差剔除＋硬白名单实验入口（保持正式灰度版、共享外参＋自由 pose）：

```bash
python run_svcolor.py --sequence Campus_obj --pose-update-policy baseline --camera-confidence hard
```

每次训练 BA 共3次 LM 尝试：先做1次诊断粗解，按五点灰度 patch 的 RMS 用 `max(2, median+3×1.4826×MAD)` 检测粗差，整块剔除；弱 SH 射线项按完整 RGB 三通道另行检测。随后从 **BA 前 pose** 出发，仅用内点做2次求解，粗解不写回相机。灰度残差已除以0.06；这些阈值是光度实验阈值，不是像素坐标误差的卡方检验。

另采样不参与求解、源中心距拟合点至少6像素的验证 patch，检查每个候选相机更新。验证支持不足、内点率低于70%，或验证代价超过本轮起点的 `1.10×cost+0.02` 时回滚该相机。共同移动与单端移动的检查取较优值，保护共享外参带来的协调修正。所有相机继续进入后续 BA；支撑不足的帧暂时冻结本次更新。

白名单要求：至少12个拟合内点源组、6个验证内点源组；两组各至少3个可靠相邻相机，每条邻边至少3个不同内点组；拟合和验证内点率均至少70%；覆盖4个图像网格；旋转消去后的条件平移信息最小特征值至少0.002、最小／最大比至少1e-5；验证代价不恶化。上述相邻支撑只计入上一轮白名单相机。首轮通过即加入，已有成员本轮不通过立即退出，退出者需连续两轮通过才能恢复；不按固定比例保留相机，也不因覆盖不足强行放回。

白名单在两次 BA 间固定，**只有白名单相机能作为地图 RGB 训练主视角和原生地图 NCC 邻居**，池内均匀采样。原生覆盖／剪枝统计仍保留全部训练视角，LiDAR 监督独立。如果白名单为空则停止并报告，禁止回退到未通过的图像。首次 BA 前保留原生启动阶段的采样。`mid/*_pose.png` 蓝色为全部相机，红色为本轮完整白名单，图中注明有效迭代区间。

留出定位同样用1次诊断＋3次内点求解，并验证候选更新；训练 pose 和场固定，不把留出图像用于场训练。公平性评估仍用全部训练图像独立上色，再在统一有效 mask 上评价留出反投影；不会偷偷只挑白名单图像上色。粗差、逐帧支撑、白名单及上一阶段采样次数记入 `camera_confidence.jsonl` 和最新 CSV；恢复训练保存完整白名单、恢复计数和采样 RNG。此模式仍是实验选项，默认 `off`；其收益需由对照验证，不能把当前场的一致性当作位姿真值。

前瞻相机集合＋整图 RGB 回滚为正式默认，显式指定方式：

```bash
python run_svcolor.py --sequence Campus_obj --pose-update-policy lookahead-rgb
```

这一对照借鉴 SpaRV VI-C 的调度／验收方式，保留共享外参＋自由相机的正式灰度 patch、弱 SH 射线项和3次 LM；不添加焦距优化、角点 SH0、NCC 位姿项或粗差白名单。每次 BA 读取原生 `camera_order` 中紧随本步的500个训练步，取其相机并集作为待优化集合。最后一次 BA 则覆盖剩余地图训练尾段。没有重排、加权或删减训练图像；原生地图 NCC 邻居也不加筛选。

只优化集合内的相机，其余相机可作固定的跨视角灰度锚点。共享外参的作用由辅助机体变量补偿，保证集合外的 camera pose 完全不动。分解的固定锚相机不在集合时，本次共享外参固定，但集合内的辅助 pose 仍可自由更新；锚相机在集合时允许共享外参变化。这是同一6N自由相机分解的子集求解，物理 LiDAR 轨迹始终固定。

3次 LM 提案完成后，在同一个冻结场上，按更新前后 pose 分别进行原生整图渲染（750×750、`ss=1`、不加遮罩、不做随机增强）。每个相机只在 `L_rgb=(1-λ)×MSE+λ×(1-SSIM)` 严格下降时接受更新，否则恢复旧 pose。λ 取原生配置 `lambda_ssim`，当前为0.02；使用原生 fused SSIM。只回滚参数，相机仍按原采样计划训练。每个区间结束都核对实际采样次数与前瞻计划完全一致，包括最后地图训练尾段。

为控制变量，BA 仍为1000步开始、每500步一次、27000步结束；体素和学习率调度保持原生，并非完整复现 SpaRV 的体素适配同步周期。留出定位仍为12轮×4次 LM，不额外引入 RGB 回滚；所有评价沿用独立上色＋统一有效 mask。`lookahead_rgb.jsonl` 保存计划、逐帧更新前／候选 RGB loss、回滚和采样核对结果；`mid/*_pose.png` 红色为下一区间计划使用的全部相机，包含已回滚的相机，不代表可信白名单。checkpoint 保存计划与原生采样顺序，支持完整恢复。旧的全相机 BA 控制可显式用 `--pose-update-policy baseline`；历史 NCC、角点 SH0、硬白名单等不兼容实验需同样显式回到旧策略。

正式默认采用**正常整图随机候选采样，并开启 BA SH 光度项**：`ba_sampling: baseline`、`ba_sh_weight: 0.25`。先从图像内部随机抽候选，再执行纹理、可靠渲染深度、跨视角可见性和遮挡检查；不是把天空或无效深度直接用于 BA。预算为每视角128个源中心、每相机对最多24个五点 patch、每视角最多48条弱 SH 射线。地图原生 SH 颜色训练与 BA 的稀疏 SH 位姿因子是两个独立环节。

有效深度区域直接采样保留为实验：显式加 `--ba-sampling rendered-depth`。它在有效渲染深度、相机 Z 深度不超过30米的区域均匀抽候选，源五点均须有效，目标仍执行原有双线性深度连续性和遮挡检查；训练 BA 和留出定位都应用该限制。此选项不加入 LiDAR 平面筛选、分层采样、返回概率软权重或6组观测门槛。`ba_sampling.jsonl` 记录额外的候选区域和覆盖诊断；正式 `baseline` 的监督总量及 RGB 验收记录在 `pose_updates.jsonl` 和 `lookahead_rgb.jsonl`。

`scripts/check_render_depth_sampling.py RUN --output DIR` 在记录的原生 worker 环境里只读取最终 checkpoint 和当时的 pose，对比两种采样并检查全部源观测的深度范围，不执行地图或位姿优化。

关闭 BA 的弱 SH RGB 因子做对照时，使用 `python run_svcolor.py --sequence Campus_obj --ba-sh-weight 0`。只关闭冻结场的稀疏 SH 位姿因子，原生整图颜色／SH 训练、灰度 patch BA 和整图 RGB 更新验收继续执行。正式默认权重仍为0.25。对照脚本可传相同的 `--ba-sh-weight 0`，自动记录唯一权重差异；原生地图 SH 配置不随此开关改变。

LiDAR 支撑 BA 采样的实验入口（非默认）：

```bash
python run_svcolor.py --sequence Campus_obj --ba-sampling lidar-supported
```

正式默认采样仍为 `baseline`，此项仅验证观测选择。用训练 LiDAR 返回构造有限半径的局部平面，检查多扫描支持；非平面点仍用于独立遮挡 z-buffer。相机像素射线及四个双线性邻域角点必须落在有限表面片内、通过遮挡检查，五点 patch 的局部法向也须一致。原生渲染深度须在当前密度训练使用的 `lidar_band` 容差内与 LiDAR 距离一致。首次回波概率在同一半带宽内计算，当前为±15cm，不随体素细分收窄，也不再用0.70作剔除门槛。

对几何检查合格的观测，回波概率只提供连续权重：单射线 `w=0.5+0.5*q`，灰度相机对先合并 `q_pair=sqrt(q_source*q_target)` 再计算一次权重，避免两端重复衰减。即使当前场尚未很好地解释该 LiDAR 表面，观测仍保留至少0.5的基础权重；这不适用于几何／遮挡不合格的像素，它们仍被剔除。求解器在鲁棒损失外乘w，雅可比与残差乘sqrt(w)，全部权重在一个 BA 块内固定。几何支持不由渲染场决定，LiDAR 密度监督始终保留。

直接从有 LiDAR 表面片覆盖、渲染深度有效且有纹理的像素生成每图最多2048个不重复候选，检查完整五点足迹；再按6×6图像网格、每幅图有效距离三分位、四种梯度方向选择最多128个源中心。目标可见性与返回概率过滤后，才按同样分层分配每对24个 patch 的预算。SH 射线从已验证源像素选取，先检验不透明度再限制每图最多48条。灰度因子的三维位置仍是 SVRaster 渲染中值表面，不替换成固定 LiDAR 点；SH 因子仍正常体渲染。每次 BA 内冻结全部关联／掩码，少于6个独立源组支持的相机暂缓本次 pose 更新，但始终保留地图训练资格，不回退到无 LiDAR 支撑观测。

此实验不改变训练图像、相机对连接图、3次 LM、RGB 回滚、1024条/步 LiDAR 密度监督及其权重／命中带宽，也不改变留出定位。`lidar_sampling_bank.json` 记录训练几何来源、策略版本和确定性标识；`ba_sampling.jsonl` 同时记录原始观测数量、权重等效数量、相机覆盖和采样耗时。完整恢复会核对几何标识及采样策略，旧硬门槛 checkpoint 不能冒充新策略的完整状态续训。

`check_lidar_ba_sampling.py REFERENCE_RUN --iteration N --output DIR` 只读取冻结 checkpoint，不执行地图优化。加 `--checkpoint-poses` 同时读取该 checkpoint 当时的相机 pose，仍不恢复优化器。它在同一场和相同 pose 下构造原采样作为参照，验收新策略的 patch 数至少为原来的50%、SH射线数至少50%、权重等效patch数至少30%，以及至少80%的计划相机有足够 BA 观测；不足则报告 `insufficient_coverage`，不能仅凭“有一次更新被接受”启动长训练。这些是防止监督枯竭的工程预检标准，并不证明位姿精度已经改善。报告同时列出仍然支撑不足的相机，禁止用无 LiDAR 支撑观测补数。

共享体素表面片 BA 的实验入口：

```bash
python run_svcolor.py --sequence Campus_obj \
  --pose-update-policy baseline --pose-parameterization extrinsic-body --pose-backend shared-surface
```

该模式固定真实 LiDAR 轨迹，不使用视觉 track。从真实测距射线构造稳定的局部表面片；每片包含中心和四个邻近实测点，而不是一整片共用一个颜色。各样本的位置由同一个 SVRaster 密度场在测距值 ±0.15 米内的条件首次命中均值决定，不使用 SDF 或任意密度等值面。每个样本至少由三个训练相机共同观测；每片最多选十二个视角平衡开销，所有相机都参与候选选择，不减少图像数量或分辨率。

每个 BA 块冻结体素布局和观测关联，将逐帧相机、活动角点密度和临时的逐样本灰度外观放进同一个稀疏 LM 系统。相机和密度均使用解析梯度；临时外观用于多视角一致性，不另建颜色地图。LiDAR 测距误差与自由空间／命中似然约束密度，测距尺度为 5 厘米，另设活动密度相对本块初值的 20% 尺度信赖项。这些数值是实验设置。BA 替代旧的成对 patch 和弱 SH 位姿项；原生整图 RGB、SH、几何正则、剪枝、细分及 30,000 步训练仍保留。

每块预留约 20% 表面片验证，拟合片不复用验证片的原始测距射线。还需通过独立训练 LiDAR 射线的似然检查和遮挡可见性检查，失败则回退。验证射线仍来自训练划分，不能冒充独立几何真值。细分后重建角点关联；持久样本的原始射线编号随断点侧车保存。留出定位固定密度、SH、共享外参和训练相机，仅用训练 RGB 建立外观模板来定位留出相机。

`shared_surface_updates.jsonl` 记录支持相机数、活动／实际更新角点数、接受与回退、测距及可见性检查和耗时；`shared_surface_frames.jsonl` 记录逐帧变化与验证误差。独立上色反投影协议保持不变。该后端默认关闭，平坦或重复纹理区域仍可能存在歧义，尚不据此宣称位姿精度提升。

相机异常修正的实验保护使用：

```bash
python run_svcolor.py --sequence Campus_obj --pose-update-policy baseline --pose-parameterization extrinsic-body --pose-safeguard both
```

`both` 保留完整逐帧六维修正，增加相对修正软约束及逐帧验证。令 `D_i=C_i @ inverse(C_i_init)`，约束 `D_i^-1 @ D_j` 接近单位变换，连接时间排序后的第 1、4、12 个邻帧；共享外参的共同左乘不受该项惩罚。默认相邻帧位置/旋转尺度为 0.05 米/1 度，较远连接按时间间隔的平方根放宽；采用解析雅可比及稳健损失，不修改真实 LiDAR 轨迹。

每个 BA 块按唯一源 patch 分组预留约 20% 观测，相同源 patch 在不同目标视角的重复使用始终放在同一组。预留组不参与位姿求解雅可比。对至少有 6 个独立验证 patch 组的帧，若候选验证均值超过该 BA 块初始值的 1.05 倍再加 0.02，就回退该帧；重新检查相邻端点，最后仍须通过整体目标下降检查。光度项按每相机 128 个参考残差归一化，只降低观测较多的权重，不放大稀疏观测，且保留原稳健损失的阈值。

这些保护也用于冻结场的留出相机定位，训练相机和共享外参在该阶段固定。`pose_frame_updates.jsonl` 记录各训练帧每次 BA 的 patch、SH、相对修正项及独立验证误差，`pose_updates.jsonl` 记录回退帧。该选项默认 `off`，尚未替换正式策略。`relative`、`validation` 可做组成项研究；所有非 `off` 选项都启用上述观测归一化，因此不能把组合实验收益直接归因于某一个模块。

角点 SH0 的独立颜色布局对照使用 `--color-layout corner_sh0`，例如：

```bash
python run_svcolor.py --sequence Campus_obj \
  --pose-update-policy baseline --pose-parameterization extrinsic-body --color-layout corner_sh0
```

SH0 在共享角点存储并三线性插值，高阶 SH 仍按体素存储；整图训练使用独立的 `GeoSVR_Mixed` CUDA tile 扩展。BA 冻结地图参数，采用相同颜色积分的可微射线因子，梯度经过 SH0 的空间插值传给相机；下一轮整图训练再更新颜色和密度。其余成对 patch、弱 SH 项权重、30,000 步调度和固定真实 LiDAR 保持原设置，不启用共享表面片后端。它不是把 SH 系数直接加到相机参数上，亦不保证颜色梯度一定改善定位。默认颜色布局仍为体素 SH。

`check_geosvr_corner.py --color-layout corner_sh0 --output FILE` 检查 CUDA／射线结果一致、参数及位姿梯度、剪枝细分继承和断点加载；另在诊断中冻结不透明度权重并去除高阶 SH，单独检查 SH0 空间插值能否产生平移梯度。该隔离操作只用于检查，不影响训练。

平面 NCC 位姿约束的实验入口：

```bash
python run_svcolor.py --sequence Campus_obj \
  --pose-parameterization extrinsic-body --pose-photo ncc
```

该模式沿用原相机对、候选中心与成对预算，先从可信 SVRaster 深度选择表面，再用原生渲染的世界坐标法向构造局部平面。把源图像中心的 7×7 像素射线与平面求交，形成块内固定的世界坐标样本；两个相机投影均可微。因此这是平面单应性的世界坐标实现，接受相机更新后会重新建立表面关联。完整 patch 在源、目标渲染深度上均需通过可见性／深度一致性检查，并剔除低纹理和初始 `1-corr² >= 0.9` 的观测。法向逐相机渲染并采样，不缓存所有整图法向。

光度项采用与 GeoSVR `lncc` 相同的平方相关性，LM 残差为 `sqrt(1-corr²+1e-6)/0.2`，每个完整 patch 只产生一行带两端相机解析雅可比的残差；沿用原有稳健损失。`0.2` 是显式实验尺度，未宣称经过调参。SH 射线光度项、pose 先验、固定真实 LiDAR、原生密度／颜色训练与调度均保持不变；本次相机 LM 不解锁密度变量。留出相机也使用同一 NCC 度量定位，场和训练相机保持固定。

该实验同时把原来的五点灰度差改成完整平面 patch 与 NCC，不能单独归因于归一化。它保留为默认关闭的 `--pose-photo` 选项，当前只支持原生调度、成对 BA 和 `--pose-safeguard off`。`pose_updates.jsonl` 额外记录光度度量和每片样本数；逐帧修正记录、mid 与独立上色反投影评估保持原输出协议。

共享外参＋逐帧时间偏移的受限模型使用：

```bash
python run_svcolor.py --sequence Campus_obj --pose-parameterization extrinsic-time
```

该模式要求原始 LiDAR 关联生成的 `pose_init.txt`。相机由 `T_cw[i] = E_cl @ inverse(T_wb(t_image[i] + offset[i]) @ T_bl)` 生成：固定原始 LiDAR 轨迹，位置线性插值、旋转 SLERP，使用解析时间梯度优化共享 6 维外参和每帧 1 维偏移。初始查询时刻取最近的 LiDAR 采样，默认允许围绕该时刻 ±1 秒、每次 LM 至多 0.1 秒；同时遵守原相机步长限制和真实轨迹覆盖范围。所有图像保留，末尾越界图像从轨迹端点开始，可以向轨迹内部调整。可用 `--time-shift-bound` 和 `--time-step-bound` 显式修改界限。

不额外加入时间先验；相机先验、光度因子、训练预算和 LiDAR 监督保持原设置。匀速运动中外参和时间可能互相补偿，分解值不能直接视为真实时钟标定。该模型只能沿既有轨迹调整每帧机体位置，无法单独修正任意侧向误差。留出阶段固定共享外参、训练相机和场，仅优化留出图像的标量时间偏移。额外输出 `camera_time_factorization.json/.npz`；完整断点侧车同时保存外参和查询时间，可准确恢复。实际 LiDAR 射线和点云几何始终不变。

原始 GeoSVR 位于 `third_party/GeoSVR`，固定提交 `44bf7e74471e4cbeb2a11a7f86870208a2861bd1`。启动器从它创建 `third_party/GeoSVR_BA` 并加入明确的 SVColor hooks；原生 CUDA 使用 `third_party/GeoSVR/cuda`。原始仓库不改写，hooks 外的训练代码会逐字校验。若重新部署，先恢复该版本及其依赖，并在 `geosvr` 环境中编译：

```bash
git clone https://github.com/Fictionarry/GeoSVR.git third_party/GeoSVR
git -C third_party/GeoSVR checkout 44bf7e74471e4cbeb2a11a7f86870208a2861bd1
conda activate geosvr
# 安装该 checkout 的依赖后编译，与 PyTorch/CUDA 版本一致。
CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=8.6 \
  python -m pip install --no-build-isolation --no-deps ./third_party/GeoSVR/cuda
```

GeoSVR 的 Depth Anything V2 Large 权重保留在 `third_party/GeoSVR/.cache/huggingface/`。训练使用离线权重；单目深度先验缓存位于 `.cache/mono_priors/<RGB内容哈希>/`，只依赖图像内容和尺寸，不依赖相机 pose 或旧实验目录。已有 Campus_obj 的 826 个先验文件已迁移。新场景在权重齐全时自动推理先验。需要手动迁移其他已完成先验时：

```bash
python scripts/migrate_geosvr_cache.py output/EasyColor/<sequence>/<run>
```

缓存中保存真实文件或硬链接，删除原实验目录不会使缓存失效。此次整理不删除已有实验输出。

## 代码组织与证据

- `run_svcolor.py`：正式命令入口；`cfg/svcolor.yaml`：正式默认值。
- `src/geosvr_training.py`：配置、输入准备、原生 worker、恢复和评估调度。
- `src/geosvr_ba.py`：LiDAR 监督、训练相机 BA、mid 和最终留出定位。
- `src/geosvr_backend.py`、`geosvr_input.py`、`geosvr_camera.py`、`geosvr_cache.py`：后端接入、相机约定与独立缓存。
- `src/geosvr_evaluation.py`、`lidar_evaluation.py`：正式评估。
- `src/pose_solver.py`、`surface_patch_pose.py`、`sh_pose_photo.py`：解析 pose 求解及光度约束。
- `src/shared_surface_{field,patch,solver,ba}.py`：固定 LiDAR 参考射线的表面片、活动密度解析雅可比与联合稀疏 BA。
- `scripts/`：检查、独立对照、上游适配的兼容命令；见 [脚本索引](scripts/README.md)。
- `scripts/legacy/`：早期角点工作流；`src/legacy_svraster_training.py`：历史 SVRaster 流程。原生 SVRaster 源码保留供历史对照及共享工具使用。
- `run_geosvr_ba.py`：实验兼容入口，**保留原实验默认值**；`run_svraster_ba.py`：旧 SVRaster 对照兼容入口。二者不作为正式训练入口。

目前推荐配置的匹配证据来自 Campus_obj 单场景、20,000 步对照：统一十二轮留出定位后，旧调度与 OpenCV＋提前 BA 的留出渲染 PSNR 为 23.55/24.27 dB，SSIM 为 0.804/0.851，独立上色共同像素反投影 PSNR 为 19.94/20.57 dB，52 个视角中 51 个改善。第 288 帧仍有定位异常。30,000 步保留此前要求的正式预算，不宣称已完成同等对照。

取消原生 LR 衰减和延迟高阶 SH 均未获得更好的综合结果。全角点 SH 有小幅收益，但当前调度下的“角点 SH0＋体素高阶 SH”尚未充分验证，保留为实验选项。历史记录及上游使用说明见 [实验历史](docs/experiment_history.md)，代码来源见 [UPSTREAM.json](UPSTREAM.json)。遵守根目录及各上游仓库的许可证。
