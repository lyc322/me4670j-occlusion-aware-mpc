# 仓库详细说明（给 LLM 阅读用）

> 本文档是 `me4670j-occlusion-aware-mpc` 仓库的**自包含技术说明**，供另一个语言模型（GPT）在
> 不访问代码的情况下理解项目、回答问题或撰写材料。数字与代码结构均来自仓库当前状态
> （main = `d60be37`，tag `demo-2026-12-10`）。

---

## 0. 元信息

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/lyc322/me4670j-occlusion-aware-mpc`（public, MIT） |
| 分支 | `main`（唯一主线；其余 6 个分支均已并入，0 提交领先） |
| Tag | `v1.0.0`（首个发布）、`v1-baseline`（V1 冻结基线）、`demo-2026-12-10`（演示版） |
| 规模 | 291 个被跟踪文件；**92 个 Python 文件 / 11 619 行**；**125 个测试全绿**；16 张结果图 + 9 个演示 GIF |
| CI | GitHub Actions（ubuntu, Python 3.11）：`pip install -r requirements.txt` → `unittest discover` → 一次 headless 冒烟运行 |
| 网页报告 | GitHub Pages（`docs/index.html`，由 `docs/build_pages.py` 从 `REPORT_zh.md` 生成） |
| 依赖 | numpy, scipy, casadi 3.8.2（IPOPT 3.14.19 + MUMPS）, matplotlib, scikit-learn, pyyaml；可选 `requirements-3d.txt`：mujoco, imageio-ffmpeg |

---

## 1. 项目是什么

在 **10 m × 8 m 的 2D 室内地图**上，让差速机器人从起点自主行驶并**精确对接充电桩**
（位置 < 5 cm、航向 < 5°、|v| < 0.05 m/s、|ω| < 0.1 rad/s）。环境中有**被墙遮挡的移动目标**，
机器人只有 2D LiDAR（360°、3 m、180 线、10 Hz、σ = 1 cm）和已知静态地图，**没有目标真值**。

项目的真正研究问题不是"能不能对接"，而是：

> **在部分可观测的动态环境里，"预测目标"和"推理未知空间"各自能换来什么？**

回答（全部可复现、带统计检验）：

1. **预测是唯一统计显著的改进**：A→B 成功率 76.1 % → 93.3 %，配对 6:37，p < 0.001；
2. **遮挡感知在成功率上并不优于预测**：B↔C 配对 15:12，p = 0.70，C 多花 5.4 s；
3. 遮挡感知换到的是**间隙**：L 型盲角三个场景 C 100 %、最小间隙 0.21–0.68 m（B 只有 0.09–0.11 m）；
4. 它在"贴脸"几何（0.2 m 挤压走廊、1.6 m 门洞）失效（55 % / 80 %），
   据此做的 D1/E/F 把这两类场景修回 100 %/90 %+，并把间隙恢复（F：96.7 %、间隙中位数 0.30 m、p5 +0.03 m）；
5. 对照实验表明**"单纯减速"能拿回大部分成功率（95 %）但每场景多 5 s**，且不是所有场景都安全。

---

## 2. 与课程指南的对应（ME4670J）

| 指南要求 | 实现位置 |
|---|---|
| 2D 差速机器人、LiDAR、已知静态地图 | `simulation/world.py`、`lidar.py`、`robot.py` |
| 全局规划（A*） | `planning/global_planner.py`（栅格 0.05 m + 膨胀 + 捷径 + 弧长参数化） |
| 聚类 / 跟踪（DBSCAN、圆拟合、Kalman、匈牙利） | `perception/tracker.py`、`kalman_filter.py` |
| MPC（CasADi/IPOPT） | `planning/mpc.py` |
| 遮挡分析（可见/遮挡/前沿/可达集） | `perception/occlusion.py` |
| 制动律 `v = sqrt(a²τ²+2ad) − aτ` | `planning/risk_model.py` |
| 三种对比方法 A/B/C | `configs/methods.yaml` + `simulation/simulator.py` |
| Phase-1 验收 | `main.py --phase1`、`legacy_phase1/`（原始作业文件，未改动） |
| 指标（成功率、碰撞、时间、路径长、终位姿误差） | `experiments/metrics.py` |
| 团队计划（3 人 × 4 周，2D 优先） | `PROJECT_SUMMARY_FOR_REVIEW.md` |

---

## 3. 快速上手指南

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe -m unittest discover -s tests -v          # 125 个测试，约 1 min
.venv\Scripts\python.exe main.py --phase1                          # 指南验收（4.01 cm / 2.60°）
.venv\Scripts\python.exe main.py --scenario corner_fast --method F # 单场景单方法
.venv\Scripts\python.exe -m experiments.benchmark --instances 20   # 546 次主实验（约 2 h）
.venv\Scripts\python.exe -m experiments.demo_showcase              # 生成 6 张对比图 + 记分牌
.venv\Scripts\python.exe -m experiments.demo_gifs                  # 生成 9 个演示 GIF（约 8 min）
.venv\Scripts\python.exe docs\build_pages.py                       # 重建网页报告
```

可选 3D：`pip install -r requirements-3d.txt` 后
`.venv\Scripts\python.exe -m experiments.phase6_3d`。

---

## 4. 架构与模块职责

```
configs/     robot.yaml map.yaml mpc.yaml perception.yaml risk.yaml methods.yaml
             （全部参数外置；__init__.py 提供 load_file/load_all/method_profile）
simulation/  world（解析几何：Rect/Circle/ray_distance/cast_rays）
             raycast（向量化 slab 求交）、lidar（含静态回波剔除）
             dynamic_obstacle（行人式目标：分段速度 + 加减速 + 停顿 + 摆动）
             robot（差速模型、控制限幅、对接判定）
             simulator（闭环：LiDAR→跟踪→遮挡→风险→MPC→命令→碰撞/对接判定，并采集指标）
             mujoco_scene / mujoco_lidar（3D 传感，drop-in）
             floorplan / multilevel / energy / gauntlet / iwanna / mujoco_gallery（组员扩展）
planning/    global_planner（A* + 捷径 + 弧长参考）、mpc（CasADi/IPOPT，一次构造多次求解）
             risk_model（制动律反解、保持点、承诺通行、可达集风险、孔径测量）
             docking（末段精对接）、recoverability / branch_d2（组员扩展）
perception/  kalman_filter（CV 模型）、tracker（DBSCAN + 定半径圆拟合 + 匈牙利关联）
             occlusion（可见/遮挡/前沿/可达集，栅格 0.08 m，向量化线段遮挡测试）
experiments/ scenarios（13 个场景 + with_phase/with_instance）、benchmark、metrics、
             plot_results、plot_random、summarise_random、report_tables、runs_csv、
             ablation_d1、prediction_under_acceleration、phase6_3d、demo_showcase、demo_gifs
             + 组员的 lab_* / recovery_* / floorplan_npc_learning / multilevel_energy / branch_d2_*
tests/       125 个单元/集成测试
legacy_phase1/ 原始 Phase-1 作业（main.py/mpc.py/robot.py/test_solver.py），未改动
webots/      可选 3D 场景生成器（未实机验证，已在报告中声明）
docs/        网页报告生成器 + 生成的 index.html
results/     所有实验产物（见 §8）
```

每 0.1 s 的控制循环：`LiDAR 扫描 → 静态回波剔除 → DBSCAN → 圆拟合 → Kalman/匈牙利跟踪 →
遮挡分析（可见/遮挡/前沿/可达集）→ 参考采样（+横移）→ 目标外推 → 风险层（速度包络/保持点/预观测）
→ MPC → 命令过滤 → 差速积分 → 碰撞与对接判定`。

---

## 5. 关键算法细节

### 5.1 MPC（`planning/mpc.py`）

- 决策变量：`X(3, N+1)`、`U(2, N)`、三组软约束松弛 `S`；N = 20 时 **285 变量 / 555 约束**。
- 代价：
  `3‖p−p_ref‖² + 0.05(1−cosΔθ) + 0.15‖u‖² + 0.6‖Δu‖²`，
  终端 `20‖p_N−p_ref‖² + 8(1−cosΔθ_N)`。
- 硬约束：`v∈[−0.25,0.6]`、`ω∈[±1.5]`、**|Δv| ≤ a·dt = 0.05 m/s 每步**（迫使提前制动）。
- 软约束：静态矩形（圆角矩形距离）+ 动态圆，`slack ≥ 0`，罚 `4000σ² + 10000σ`；
  规划器在一次 `Opti` 构造后反复 `set_value` 求解，热启动 = 上一拍解平移；失败时清空热启动重试，
  连续 10 次失败才判 `mpc_failure`（期间降级刹车）。
- 求解耗时：12–20 ms（机器空闲、N = 20）；负载高时可到 40–65 ms。

### 5.2 跟踪（`perception/`）

- DBSCAN（eps 0.16 m，min_samples 3）→ 定半径圆拟合（代数最小二乘 + 6 次 Gauss–Newton）→
  匈牙利关联（门限 0.6 m）→ 每目标一个 CV Kalman（`q_pos=0.02, q_vel=0.5, r_meas=0.04`）。
- 目标消失后允许 `coast_frames = 6`（0.6 s）滑行；A 的 `coast_frames = 0`（立即丢弃）。

### 5.3 遮挡分析（`perception/occlusion.py`）

对 0.08 m 栅格的每个**自由**单元，判断从机器人当前位置到该单元的线段是否被静态矩形挡住
（向量化精确线段-矩形测试）：

- `visible`：可见；`shadow`：不可见且自由（"未知 ≠ 安全"）；
- `frontier`：可见与不可见区域的边界（目标可能冒出来的位置）；
- `reach_masks[j]`：从 `shadow` 出发、在自由空间内做 BFS 膨胀 j 次的区域，
  对应时间 `reach_times[j] = j·res / v_hidden`（默认 `v_hidden = 0.5 m/s`）；
  用测地膨胀（不穿墙）而不是欧氏距离——墙另一侧不算"近"。
- 单次 `analyse` 约 3 ms。

### 5.4 风险层（`planning/risk_model.py`）

- **制动律反解**：`v_max(d) = sqrt(a²τ² + 2ad) − aτ`（a = 0.5，τ = 0.30），
  可用距离再减去机器人半径 + 目标半径 + 间隙。
- **速度包络**：对预测第 k 步算距离 `d_k`，反解 `v_k^cap`，用 `v_prev − a·k·dt` 作下界保证可执行。
- **保持点 + 承诺通行**：再减 `hold_margin = 0.8 m`，让机器人停在能看见盲区出口的位置；
  停稳且 1.2 m 内无目标时开 `commit_window = 1.8 s`，以 v_max 快速穿过（曝光 3 s → 1.8 s）；
  `block_timeout = 3.0 s` 防饥饿。
- **间隙势场**：把预测轨迹推向可见一侧（最近前沿格，ρ = 0.55 m，权重 40）。
- **D2 扩展**：`risk_mode="reach"` 时改为对**时间索引可达集**反解（第 k 步用 `reach_times[j] ≥ k·dt` 的掩膜），
  `reach_margin = 0.10 m`；**孔径测量** `aperture_width(world, point, tangent)` 给出开口自由宽度，
  窄于 `narrow_aperture = 2.0 m` 时用 `narrow_hold_margin = 1.4 m` 并要求停满 `peek_time = 0.8 s`。

---

## 6. 七种控制器（`configs/methods.yaml`）

所有方法共享地图、规划器、传感器、跟踪器、MPC 权重、对接判定，**只差信息使用方式**。

| key | 名称 | 观测/记忆 | 速度 | 遮挡推理 |
|---|---|---|---|---|
| `A` | 反应式 | 当前帧，`coast_frames=0` | 目标冻结在最后观测位置 | 无 |
| `B` | 预测式 | 当前帧 + 0.6 s 滑行 | Kalman 匀速外推 | 无 |
| `C` | 遮挡感知 | 同 B | 同 B | 边界距离包络 + 0.8 m 保持点 + 势场 |
| `D` | Adaptive（D1） | 同 C | 同 C | + `min_vcap = 0`（可真正停车）+ `directional_block`（只有前方目标阻止通行） |
| `E` | D2 | 同 C | 同 C | 可达集风险 + 窄口预观测（`reach_risk` + `peek`） |
| `F` | 混合 | 同 C | 同 C | 可达集风险全程；0.8 m 退避**只在仍看不见目标时**（`release_radius = 2.5 m`）；窄口退 1.4 m + 停 0.8 s |
| `Bslow` | 对照 | 同 B | 同 B | 无，但 `v_cap = 0.35 m/s` 硬限速 |

其他开关（默认关闭，用于消融）：`escape_commit`（背后目标接近时允许通行，实测冗余）、
`yield_offset`（横向让行，实测**有害**：`corner_fast` 6/6 → 1/6，已关闭）。

---

## 7. 实验设计

### 7.1 场景（13 个，`experiments/scenarios.py`）

| 名称 | 几何 | 目标行为 |
|---|---|---|
| `static_map` / `static_clutter` | 静态（无动态目标），后者含家具 | — |
| `crossing` | 开阔，目标横穿机器人路径 | 恒速 |
| `head_on` | 迎面相遇 | 恒速 |
| `blind_wall1` | 指南地图，目标从墙 1 后出来 | 0.5 m/s |
| `blind_wall1_fast` | 同上，目标 0.85 m/s（超出 `v_hidden` 假设） | 快 |
| `corner` / `corner_fast` / `corner_two` | L 型走廊（0.12 m 薄墙 + 自由端），1/2 个目标 | 绕墙端 |
| `general_pillar`（未见） | 独立柱，目标绕柱 | 0.5–0.65 m/s |
| `general_door`（未见） | 1.6 m 门洞，目标在门后房间巡逻 | 0.5 m/s |
| `held_tjunction`（留出） | T 字路口，目标在墙后走廊 | 0.6 m/s |
| `held_corridor24`（留出） | 2.3 m 走廊，目标在走廊内 | 0.6 m/s |

地图统一 10 × 8 m；指南地图参数：隔墙 `[3.9,3.2,4.3,8.0]`、`[6.8,0,7.2,4.2]`，
家具 `[0.7,6.0,2.7,7.2]`，起点 `(0.5,0.5,0°)`，桩 `(8.5,5.5,0°)`。

### 7.2 目标运动模型（非理想匀速）

折线 + 分段速度（0.35–0.95 m/s）+ 梯形加减速（0.6–1.2 m/s²）+ 拐点停顿（0.2–1.0 s）+
横向摆动（2–3.5 cm @ 0.4 Hz）。控制器完全不知道这些；目标**不感知机器人**（开环）。

### 7.3 随机实例与配对

- `Scenario.with_instance(index, base_seed)`：相位 `φ ~ U(0,6)` s、目标速度整体缩放 `κ ~ U(0.85,1.15)`，
  种子 = `crc32(场景名) + 1000·seed + index`，可完全复现；
- **同一实例上跑所有方法**（配对）；`benchmark --instances N` 生成。
- 输出：`results/benchmark_random.csv`（按场景/方法聚合）与 `*_runs.csv`（逐次运行的全部标量）。

### 7.4 指标

成功率、碰撞率、完成时间、路径长、终位姿误差、**最小表面间隙**（均值/p5/中位数/最小值）、
近失配时间占比（< 0.2 m 的周期比例）、**碰撞时机器人速度与相对接触速度**、松弛统计
（`slack_dyn_max`、非零步数）、**整周期端到端时延**（mean/p95/p99、>100 ms 比例）、
`config_hash`（合并配置 sha1 前 12 位）。所有比例给 **95 % Wilson 区间**；
同实例配对用 **McNemar 精确检验**（`metrics.paired_compare`）。

---

## 8. 主要结果

> **口径说明（重要）**：数字来自三组实验，不能混用——
> ① **546 次主实验**（9 动态场景 × 20 实例 × A/B/C，每方法 **180 次**）；
> ② **60 实例演进集**（6 场景 × 10 实例 × C/D/E/F/B-slow，每方法 **60 次**）；
> ③ **留出集**（2 图 × 8 实例 × B/B-slow/C/F，每方法 **16 次**）。

### 8.1 Phase-1 验收

17.9 s / 9.46 m / 180 拍；位置误差 **4.01 cm**、航向 **2.60°**、终速 0、终角速度 0，全部通过；
求解 19.8 ms / p95 26.2 ms（机器空闲）。时域扫描 N = 10…40：11.2 → 35.8 ms，终误差 3.7–4.4 cm。

### 8.2 主实验（①，每方法 180 次，95 % Wilson）

| 方法 | 成功率 | 碰撞 | 平均时间 | 间隙中位数 | 间隙 p5 |
|---|---|---|---|---|---|
| A | 137/180 = 76.1 % [69.4, 81.8] | 43 | 19.2 s | 0.50 m | −0.03 m |
| B | 168/180 = 93.3 % [88.7, 96.1] | 12 | 20.1 s | 0.50 m | −0.01 m |
| C | 165/180 = 91.7 % [86.7, 94.9] | 15 | 26.3 s | 0.55 m | −0.01 m |

配对（180 对）：**A→B 6:37，p < 0.001**；**B↔C 15:12，p = 0.70**（C +5.4 s）；A→C 15:43，p < 0.001。

逐场景（成功数 / 间隙中位数）：`corner_fast` A 7/20 C 20/20（0.65 vs −0.02）；
`corner_two` 7/19/20；`corner` 10/18/20；`blind_wall1_fast` 20/20/**11**；
`general_door`（未见）20/20/**16**；`general_pillar`（未见）13/18/19；`crossing`、`head_on` 全 20/20。

### 8.3 演进与对照（②，每方法 60 次）

| 方法 | 成功 | 碰撞 | 平均时间 | 间隙中位数 | 间隙 p5 |
|---|---|---|---|---|---|
| C | 52/60 = 86.7 % | 8 | 28.8 s | 0.22 m | −0.02 m |
| D | 54/60 = 90.0 % | 6 | 28.7 s | 0.27 m | −0.01 m |
| E | 58/60 = 96.7 % | 2 | 26.5 s | 0.11 m | +0.01 m |
| **F** | **58/60 = 96.7 %** | **2** | 27.7 s | **0.30 m** | **+0.03 m** |
| B-slow | 57/60 = 95.0 % | 3 | 32.8 s | 0.14 m | +0.03 m |

配对：C→F 2:8（p = 0.109）；D→F 2:6（p = 0.289）；E↔F **2:2（p = 1.000）**，F 多 1.1 s、间隙高 0.10 m；
B-slow vs F 2:3（p = 1.000），F 快 4.6 s。

D1 消融（`blind_wall1_fast`，6 实例）：C 2/6 → +真停车 2/6 → **+方向性阻塞 4/6（间隙 0.35 m）**
→ +逃逸 4/6 → +横向让行 **0/6**；`corner_fast` 上各变体 6/6，除横向让行 1/6（含 90 s 超时）。

### 8.4 留出集（③）

`held_tjunction`：B 8/8（0.30 m）、C 8/8（0.33）、F 8/8（**0.38**）、B-slow **7/8**（0.18）。
`held_corridor24`：四个方法都 8/8，F 29.4 s（1.07 m），B 23.9 s（1.51 m）。
**说明：两张留出图的几何不够苛刻，未复现失效机制，因此既不能证实也不能证伪 F 的优势**；
只说明 F 零回退。

### 8.5 三维传感（MuJoCo）

同一 YAML 地图挤成 3D box（墙 1.0 m、家具 0.7 m、边界环内侧面精确落在 0/10、0/8 m），
传感器 0.24 m 高打水平 3D 射线；`MuJoCoLidar(Lidar)` 只重写 `scan`。
2D vs 3D 测距 max|Δr| = **8.9e-16 m**（12 位姿），带目标 2.2e-16 m；
`corner`/C 的 3D 闭环与 2D 逐位相同（30.80 s、1.034 m、3.35 cm）。
**边界**：只证明"控制器与 2D 几何解耦"，不涉及 3D 运动/接触动力学。

### 8.6 匀速预测在变速目标上的代价（只看可见样本）

| 目标运动 | 匀速 2 s 误差 | "假设不动" | 增益 |
|---|---|---|---|
| 恒速 0.50 m/s | 35.0 cm | 87.6 cm | ×2.50 |
| 加速 0.30→0.85 | 56.8 cm | 92.4 cm | ×1.63 |
| 制动 0.85→0.08 | 21.4 cm | 30.5 cm | ×1.42 |
| 每拐点停 2 s | 64.1 cm | 48.0 cm | **×0.75** |

结论：匀速预测在加速目标上仍有效（增益 2.5× → 1.6×），目标会**停下**时比"假设不动"更差。

### 8.7 端到端时延（诚实评估）

| 场景/方法 | 求解 mean/p95 | 整周期 mean | p95 | >100 ms 占比 |
|---|---|---|---|---|
| static_map B | 40.7 / 61.3 ms | 58.0 ms | 84.5 ms | 1 % |
| static_map C | 57.3 / 98.0 ms | 83.4 ms | 124.4 ms | 14 % |
| corner B | 64.6 / 160.6 ms | 89.4 ms | 196.9 ms | 12 % |
| corner C | 54.5 / 98.2 ms | 82.6 ms | 132.3 ms | 14 % |

同一份 Phase-1 代码在不同机器状态下求解均值从 19.8 ms 变到 42.8 ms（终误差仍 4.01 cm）。
**结论：端到端达不到 10 Hz**（瓶颈：求解 40–65 ms + 每周期 9 次 EDT ≈ 9 ms）。

---

## 9. 结果文件清单（`results/`）

| 文件 | 内容 |
|---|---|
| `benchmark_random_runs.csv` | 546 次主实验逐次指标（222 kB） |
| `benchmark_random.csv` | 主实验按场景/方法聚合 |
| `benchmark_random_D_runs.csv`、`_E_runs.csv`、`_F_runs.csv`、`benchmark_bslow_runs.csv` | 演进集逐次指标（各 60 次） |
| `benchmark_heldout_runs.csv` | 留出集 64 次 |
| `ablation_d1.md/json` | D1 组件消融 |
| `benchmark_summary.json`、`benchmark.csv` | V1 基线（90 次，4 个手选相位） |
| `fig_trajectories.png`、`fig_metrics.png`、`fig_speed_envelope.png`、`fig_occlusion.png` | 报告主图 |
| `fig_random_safety_efficiency.png`、`fig_random_clearance_ecdf.png` | V3 安全-效率散点 / 间隙 ECDF |
| `demo_*.png`（6 张 + 记分牌） | 演示对比图（同一实例多方法） |
| `gif_*.gif`（9 个） | 演示动画（单方法 6 个 + 三格对比 3 个） |
| `prediction_under_acceleration.*`、`fig_prediction_acceleration.png` | 预测研究 |
| `phase6_3d.*`、`fig_3d_scene.png` | 3D 验证 |
| `phase1_sweep.json`、`fig_phase1_sweep.png` | 时域扫描 |

20–25 MB 的逐步日志（`benchmark_random.json` 等）**不入库**，可用命令重跑后由
`experiments.runs_csv` 生成紧凑 CSV。

---

## 10. 组员扩展（均已并入 main，125 个测试覆盖）

1. **3D 传感与 3D 演示**（`simulation/mujoco_scene.py`、`mujoco_lidar.py`、`mujoco_gallery.py`）：
   精确等价的 3D 场景、追尾相机、扫描/遮挡图/户型/trap/六方法的 3D 演示 GIF。
2. **程序化户型 + NPC 行为学习**（`simulation/floorplan.py`、`experiments/floorplan_npc_learning.py`）：
   12 房间随机连通户型（polyomino）、四种 NPC 语法；在 **4 个未见户型**（2 486 样本）上
   2 s 位移预测：学习模型 **68.6 cm** vs 匀速 99.7 cm vs "不动" 86.7 cm；
   变速情形 匀速 **449.8 cm** vs 学习 **114.8 cm**。
3. **多层楼房 + 电池能耗**（`simulation/multilevel.py`、`energy.py`）：
   两层 4×3、电梯（12 s、0.0743 Wh/次）、18650 单节电池（10.8 Wh，六点放电曲线、50 mΩ 内阻），
   `P dt` 积分与二次解 `I = (Vocv − sqrt(Vocv²−4RP))/(2R)`；seed 7 两条策略：
   0.1271 Wh / 93.7 s（含 1 次超时）与 0.1050 Wh / 56.6 s（含 1 次超时）——**只能看量级**。
4. **盲角脱困实验**（`experiments/lab_*`、`recovery_*`、`planning/recoverability.py`）：
   160 场景 × 3 控制器 = 480 次（跑在 `v1-baseline` 上）：规则基线 112/160（关键时序 25/40）；
   两种"可退避判断"变体 97/160（14/40）——负结果；后续"接近速度限 0.25 m/s"在 40 个关键场景
   **39/40 安全、零接触**（基线 25/40、15 次接触），空场景 +3.3 s/次。
5. **可见性感知分支 MPC**（`planning/branch_d2.py`、`experiments/branch_d2_*`）：
   在盲区前对"继续 / 绕行 / 停等"做分支评估并收紧 `v_cap`；通过 `run(branch_planner=...)` 接入，
   **默认关闭**，不影响 A/B/C/D/E/F。

---

## 11. 局限与"不要写进论文"的说法

**局限**：

1. 2D 理想化：圆形目标、完美运动学、无打滑、**真值位姿**（无里程计漂移、无 SLAM）；
2. 目标**不感知机器人**（开环脚本），所以"停住被撞"是模型决定的；
3. C 的假设：隐藏目标 ≤ 0.5 m/s 且从遮挡区出发；0.85 m/s 会打破它（`blind_wall1_fast`）；
4. 软约束意味着极端情况可能"付钱撞上去"，只有 `status='fail'` 的降级路径；
5. **端到端达不到 10 Hz**（58–89 ms 均值，12–14 % 周期 > 100 ms）；
6. **`reach(t)` 在 C/D 中只用于指标 `risk_overlap`**，不进入优化；E/F 才把它变成速度上限；
7. D1 是小改动（+2/10），统计不显著；门洞失败需要预观测（E/F）；
8. F 的阈值（`narrow_aperture = 2.0 m`、`release_radius = 2.5 m`）是在**发展集**上定的，
   留出验证的几何不够苛刻 → **不能声称泛化**；
9. 60 对样本下 B↔C、C↔E、D↔F 的差异都在噪声内；
10. 组员的能耗/多层结论是单实例（各含一次超时）；lab 走廊实验跑在 `v1-baseline` 上，
    与 V3 超参数不同，**不能横向比较**。

**不要写**（曾经错、已修正）：

- ✗ "C 的成功率更高"（B↔C 15:12，p = 0.70）；
- ✗ "遮挡感知让系统满足 10 Hz"（整周期 58–89 ms）；
- ✗ "匀速预测在加速目标上比不动更差"（可见样本上 ×1.63 更好；只有"目标会停下"才 ×0.75）；
- ✗ "F 在未见地图上验证了优势"（留出集没有复现失效几何，只证明零回退）。

---

## 12. 复现命令汇总

```powershell
# 测试与验收
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe main.py --phase1

# 主实验（546 次，约 2 h）
.venv\Scripts\python.exe -m experiments.benchmark --instances 20

# 演进集（C/D/E/F/B-slow，各 60 次）
.venv\Scripts\python.exe -m experiments.benchmark --instances 10 --methods C D `
    --scenarios blind_wall1_fast corner corner_fast corner_two general_door general_pillar `
    --out results\benchmark_random_D.json
.venv\Scripts\python.exe -m experiments.benchmark --instances 10 --methods E `
    --scenarios blind_wall1_fast corner corner_fast corner_two general_door general_pillar `
    --out results\benchmark_random_E.json
.venv\Scripts\python.exe -m experiments.benchmark --instances 10 --methods F `
    --scenarios blind_wall1_fast corner corner_fast corner_two general_door general_pillar `
    --out results\benchmark_random_F.json
.venv\Scripts\python.exe -m experiments.benchmark --instances 10 --methods Bslow `
    --scenarios blind_wall1_fast corner corner_fast corner_two general_door general_pillar `
    --out results\benchmark_bslow.json

# 留出验证
.venv\Scripts\python.exe -m experiments.benchmark --instances 8 `
    --scenarios held_tjunction held_corridor24 --methods B Bslow C F `
    --out results\benchmark_heldout.json

# 分析与图表
.venv\Scripts\python.exe -m experiments.ablation_d1 --instances 6
.venv\Scripts\python.exe -m experiments.summarise_random results\benchmark_random.json
.venv\Scripts\python.exe -m experiments.plot_random
.venv\Scripts\python.exe -m experiments.prediction_under_acceleration
.venv\Scripts\python.exe -m experiments.phase6_3d          # 需 requirements-3d.txt
.venv\Scripts\python.exe -m experiments.demo_showcase
.venv\Scripts\python.exe -m experiments.demo_gifs
.venv\Scripts\python.exe docs\build_pages.py
```

---

## 13. 术语表

| 术语 | 含义 |
|---|---|
| **可见 / 遮挡 / 前沿 / 可达集** | 从当前位姿看：已观测的空白、看不见的空白、两者边界、隐藏目标 k·dt 秒内可到达的区域 |
| **速度包络** | 对预测时域每一步给出速度上限的数组（由制动律反解得到） |
| **保持点 / 承诺通行** | 停在能看到盲区出口的位置；观察后开一个短窗口快速穿过 |
| **D1 / D2** | 本项目扩展：D1 = 方向性通行；D2 = 可达集风险（方法 E） |
| **E / F** | D2 的两个版本：E = 可达集风险 + 窄口预观测；F = E + "只在盲的时候退避" |
| **B-slow** | 预测控制器 + 0.35 m/s 硬限速，用于回答"是不是只是变慢" |
| **配对实验** | 同一随机实例上跑所有方法，用 McNemar 精确检验比较 |
| **Wilson 区间** | 二项比例的 95 % 置信区间（小样本比正态近似可靠） |
| **`risk_overlap`** | 预测路径落在可达集内的比例（仅指标，不参与控制） |
| **`slack_dyn` / `slack_risk`** | MPC 软约束的松弛量（>0 表示优化层面已"违规"） |

---

## 14. 给写作者的提示

- 引用成功率时**必须带样本量**（如 "165/180 = 91.7 %，95 % CI [86.7, 94.9]"），并注明来自哪一组实验；
- 想强调贡献：**"预测"是唯一显著改进**；**遮挡感知的价值在间隙而非成功率**；
  **失败机制可逐帧追溯**（0.8 m 保持点、0.05 m/s 地板、方向性通行）；
- 想强调工程：125 测试、CI、3D 等价（8.9e-16 m）、每次运行 `config_hash`、可达集 EDT 缓存；
- 想强调严谨：主动给反例（`blind_wall1_fast`、`general_door`）、B-slow 对照、留出验证的失败结论；
- 不要用"state-of-the-art"或"guaranteed safe"这类措辞：这是课程项目，不是安全保证。
