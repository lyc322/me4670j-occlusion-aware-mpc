> **V2 update (2026-12-08, commit `348e013`, tag `v1-baseline` frozen before it).**
> This document describes V1. Since it was written the project moved to V2 and the numbers
> below are superseded by `REPORT_zh.md` §8 (V2):
>
> * **fairness**: `coast_frames` is now 6 for both B and C (was 6 / 8);
> * **randomised, paired benchmark**: 7 dynamic scenarios x 6 random instances x 3 methods
>   (132 runs; phase ~ U(0,6) s, target speed scaled by U(0.85,1.15), same instance for
>   every method) with 95 % Wilson intervals and a McNemar test on the discordant pairs;
> * **V2 outcome**: A 32/42 = 76.2 %, B 38/42 = 90.5 %, C 38/42 = 90.5 % (B vs C paired
>   4:4, p = 1.00); C costs +6.3 s (+31 %); C wins `corner_fast` 6/6 vs B 3/6 with 0.62 m
>   clearance vs 0.03 m, and loses `blind_wall1_fast` 2/6 vs 6/6 (no room for its 0.8 m
>   hold in the guide map's 0.2 m squeeze);
> * **new metrics**: near-miss time ratio, relative contact speed, slack statistics and the
>   **end-to-end control cycle** latency - which shows the 10 Hz claim was wrong
>   (58-89 ms mean, p95 up to 197 ms, 12-14 % of cycles over 100 ms; the solver alone is
>   20-60 ms depending on the machine's power state);
> * **3D sensing** (MuJoCo) added and verified exact against the 2D ray caster
>   (max |dr| = 8.9e-16 m);
> * **prediction study** fixed (the `speed_up` scenario never accelerated in the window):
>   on visible samples the constant-velocity rollout is 2.50x better than "stays put" at
>   constant speed, 1.63x while accelerating, 1.42x while braking and **0.75x (worse) when
>   the target stops at waypoints**.
> * **`reach(t)` data flow verified**: the reachable set feeds only the `risk_overlap`
>   metric, not the controller (the controller uses shadow/frontier geometry + the braking
>   law). Method D's reachability-driven risk is therefore still future work.

# ME4670J 期末项目：遮挡感知 MPC 自主对接 —— 完整工作总结（供外部评审）

> 本文是给外部评审者（GPT）的自包含说明：不含代码也能看懂做了什么、为什么这样做、结果是什么、
> 哪里站不住。数字全部来自仓库内 `results/benchmark.json` / `benchmark.csv`，可复现。
> 项目根目录：`D:\2026.9\ME4670J\final project\code`。

---

## 0. 一句话概括

在 10 m × 8 m 的 2D 室内地图上，用 CasADi/IPOPT 写了一个 20 步时域的差速机器人 MPC，
实现了"全局 A* + LiDAR 聚类跟踪 + 遮挡几何分析 + 风险约束"的完整对接系统；
用 **A 反应式 / B 预测式 / C 遮挡感知** 三种只差"信息使用方式"的控制器，
在 9 个场景 × 4 个出现相位（共 90 次运行）上做了对比。
结论：**预测是成功率的主导因素，遮挡感知买到的是安全裕度；当目标运动不再匀速时，
遮挡感知从"只买裕度"变成"唯一能保成功率"的方法。**

---

## 1. 任务与验收（来自课程指南 PDF，8 页）

| 项 | 值 |
|---|---|
| 地图 | 10 m × 8 m，两个错位隔墙 + 一个家具块 |
| 隔墙 | `[3.9, 3.2, 4.3, 8.0]`、`[6.8, 0.0, 7.2, 4.2]`（轴对齐矩形，`[xmin,ymin,xmax,ymax]`） |
| 家具 | `[0.7, 6.0, 2.7, 7.2]` |
| 起点 / 充电桩 | `(0.5, 0.5)` / `(8.5, 5.5, 0°)` |
| 机器人 | 差速，半径 0.17 m，v ≤ 0.6 m/s，ω ≤ 1.5 rad/s |
| 传感器 | 2D LiDAR：360°、3 m、180 线、10 Hz、σ = 1 cm |
| 控制周期 | 0.1 s（10 Hz），预测时域 N = 20（2 s） |
| 对接验收 | 位置误差 < 5 cm、航向 < 5°、\|v\| < 0.05 m/s、\|ω\| < 0.1 rad/s |
| 制动律（指南给定） | `v_max = sqrt(a²τ² + 2 a d) − a τ`，`a = 0.5 m/s²`，`τ = 0.30 s` |

指南还要求：三种方法必须共享同一传感器/地图/对接判定；C 至少要在 2 个不同盲角场景评估；
**不许预设 C 一定更好**；给出碰撞率、成功率、时间/路径、终位姿误差、求解时延等指标；
团队计划 3 人 / 4 周；先完成 2D，Webots 3D 只是扩展。

---

## 2. 工程结构（Python 3.11 + casadi 3.8.2 / IPOPT 3.14 + numpy/scipy/sklearn/matplotlib）

```
configs/          robot.yaml map.yaml mpc.yaml perception.yaml risk.yaml methods.yaml（参数集中管理）
simulation/       world.py raycast.py lidar.py dynamic_obstacle.py robot.py simulator.py
planning/         global_planner.py mpc.py risk_model.py docking.py
perception/       kalman_filter.py tracker.py occlusion.py
experiments/      scenarios.py benchmark.py metrics.py plot_results.py phase1_sweep.py animate.py
tests/            56 个单元/集成测试（全部通过）
results/          benchmark.json/csv、5 张图、2 个 GIF
legacy_phase1/    原 Phase-1 作业原文件（未改动，保留可复现）
webots/           可选 3D 扩展（场景生成器 + 复用同一套模块的控制器，未实机验证，已在 README 声明）
REPORT_zh.md      607 行中文报告
```

规模：约 3.9k 行 Python（36 个文件，不含 `.venv`）。所有几何/参数在 YAML 里，改场景不需要改代码。

---

## 3. 模型（每层的关键假设与公式）

### 3.1 世界与传感器
- 静态世界 = 轴对齐矩形 + 地图边界；解析几何（点到矩形距离、射线-slab 求交、射线-圆二次方程），
  **全部向量化**（180 条射线一帧 ≈ 0.3 ms）。
- LiDAR：`ranges = min over obstacles`，加入 σ=1 cm 高斯噪声；**命中/未命中判定必须在加噪之前**，
  否则自由空间会出现幽灵目标（见 §8 的 bug 1）。
- 静态回波剔除：与已知静态表面距离 < 0.09 m 的回波判为静态（**必须包含地图边界**，见 bug 2）。

### 3.2 机器人
差速运动学，显式欧拉：`x += v dt cosθ`，`y += v dt sinθ`，`θ += ω dt`，`dt = 0.1`。
无打滑、无动力学。危险参数：`a_brake = 0.5 m/s²`、`tau_delay = 0.30 s`。

### 3.3 全局规划
0.05 m 栅格 + 膨胀（机器人半径 + 0.06 m）+ 八邻域 A*（octile 启发）→ 贪心视线捷径 → 0.05 m 重采样
→ **弧长参数化**。参考不是时间序列，而是"按弧长取 21 个点"：`s_k = s_0 + v_ref k dt`，
推进到终点后饱和在桩位姿，于是**同一个 NLP 既做跟踪又做对接**，末端自然减速停住。

### 3.4 感知
LiDAR 动态点 → DBSCAN（eps 0.16 m，min_points 3）→ **定半径圆拟合**（代数最小二乘 + 6 次 Gauss-Newton，
弧残差 > 0.35r 时退化为质心）→ 4 维 Kalman（`[px,py,vx,vy]`，匀速模型）→ 匈牙利关联（门限 0.6 m）
→ 连续 2 次关联才"确认"→ 丢失后按 `coast_frames` 外推（A=0，B=6，C=8）。

### 3.5 遮挡模型（C 的核心输入）
已知静态地图 + 当前位姿 ⇒ 解析判断每个 0.08 m 栅格是否可见（约 3 ms/帧）：

| 量 | 定义 | 用途 |
|---|---|---|
| `visible` | 自由且视线不被遮挡 | 已观测空间 |
| `shadow` | 自由但不可见 | **可能藏目标**的空间（未知 ≠ 安全） |
| `frontier` | shadow 中与 visible 相邻的格子 | 目标**可能冒出来**的位置 |
| `reach(t)` | 从 shadow 出发、**在自由空间内测地传播** `v_hidden·t` 可达的集合 | 隐藏目标 t 秒后可能的位置 |

`reach` 用**自由空间掩膜上的 BFS 膨胀**而不是欧氏距离——欧氏距离会把墙另一侧的房间算成"很近"，
测地距离才会绕过墙端，符合"隐藏目标只能从拐角走出来"。

### 3.6 决策（MPC）
CasADi Opti + IPOPT，变量 `X(3,N+1)`、`U(2,N)`、松弛 `S`；N = 20 时 **285 变量 / 555 约束**。

代价：
```
J = Σ_{k=0}^{N-1} [ 3‖p_k − p_k^ref‖² + 0.05(1 − cos Δθ_k) + 0.15‖u_k‖² + 0.6‖u_k − u_{k−1}‖² ]
  + 20‖p_N − p_N^ref‖² + 8(1 − cos Δθ_N)
```
约束：
- 硬：`v ∈ [−0.25, 0.6]`、`ω ∈ [−1.5, 1.5]`、**纵向加速度 `|v_{k+1} − v_k| ≤ a·dt = 0.05`**
  （这条让"提前制动"成为必需行为，而不是可以事后猛刹）；
- 软：静态矩形用**圆角矩形距离**、动态圆用圆距离，写成 `dist(X_k, O) + σ_k ≥ r_safe`，
  罚 `4000σ² + 10000σ`。软约束保证 NLP **永不不可行**（代价是极端情况求解器会"付钱撞上去"）。

求解器：`max_iter 200, tol 1e-4, print_level 0, sb yes, warm_start_init_point yes`；上一拍最优解平移热启动。
`sqrt(dx² + dy²)` 里加 `1e-12` 防止机器人恰好在障碍物上时 Jacobian 出 NaN。

### 3.7 三种方法（唯一差异是"信息"）
| | 观测 | 速度 | 遮挡推理 |
|---|---|---|---|
| A 反应式 | 当前帧 | **冻结**（当静态点） | 无 |
| B 预测式 | 当前帧 + 0.6 s 滑行 | Kalman 匀速外推 | 无 |
| C 遮挡感知 | 同 B | 同 B | 速度包络 + 间隙势场 + 保持点 |

### 3.8 方法 C 的三件套
1. **速度包络**：对每个预测步算到遮挡区的距离 `d_k`，用指南的制动律反解（扩展到隐藏目标迎面接近）：
   `v_k^cap = braking_speed_cap(d_k)`，其中 `d_stop(v) = vτ + v²/(2a) + κ v_hidden (τ + v/a)`，`κ = 0.5`。
   再做两步修正：用 `v_prev − a·k·dt` 做下界（保证上限**永远可达**，可以当硬上界用），
   并额外减 `hold_margin = 0.8 m`。
2. **保持点 + 承诺通行（peek-and-go）**：`hold_margin` 让机器人停在盲角外 0.8 m——**这个位置能看到
   盲区出口**（贴着墙角停则看不到，停车观察没有意义）。停在保持点后（包络 < 0.12 m/s、1.2 m 内无已确认目标），
   打开 1.8 s 承诺窗口，以 v_max 快速穿过（曝光从 ~3 s 降到 ~1.8 s）。加 3.0 s 防饥饿超时，
   避免巡逻目标把人永远锁死（消除了基线版本的 90 s 超时）。
3. **间隙势场**：软代价 `w·[max(0, ρ − ‖X_k − c_k‖)]²`，`c_k` 是最近 frontier 栅格，`ρ = 0.55 m`，
   `w = 40`，把转弯"推离"盲区。

---

## 4. 目标运动模型（重要：经过一次升级）

### 第一版（已废弃）：段内匀速直线
问题：这对 B 的匀速 Kalman 是**最有利**假设，会让"预测占主导"的结论偏乐观。

### 现版本（最终）：行人式运动（`simulation/dynamic_obstacle.py`）
每个目标 = 折线 + 四个非匀速特征：

| 特征 | 参数 | 物理含义 | 对哪一方不利 |
|---|---|---|---|
| 分段速度 | `speeds=[0.35…0.95]` 每段一个 | 快慢不一 | B |
| 梯形加减速 | `accel = 0.6–1.2 m/s²` | 起步/收脚、拐弯减速 | B |
| 拐点停顿 | `pause = 0.2–1.0 s` | "探头看一眼"再走 | B（速度瞬间归零） |
| 横向摆动 | `jitter = 2–3.5 cm`，0.4 Hz | 不走完美直线 | 所有方法 |

实现两个坑（都已修）：
- 摆动法向在拐点翻转会让目标瞬移 ~7 cm（跟踪器读出 ~1 m/s 假速度尖峰）→ 用 `sin²(π·frac)`
  把摆动在两端收零，位置与速度连续；
- 加减速距离必须计入段内行程，否则会在拐点"跳"到下一个 waypoint；段太短退化为三角形速度曲线。

**关键**：控制器完全不知道这些——B 仍用匀速外推，C 仍只用"未知空间 + 制动律"；
目标**不感知机器人**（开环），不会让路。

---

## 5. 实验设计

- 9 个场景：2 静态（`static_map`、`static_clutter`）+ 2 可视动态（`crossing` 横穿、`head_on` 迎面）
  + 5 盲角（`blind_wall1`、`blind_wall1_fast`、`corner`、`corner_fast`、`corner_two`）。
- 两张地图：指南地图（对角路线要同时擦过两个墙端，静态间隙 0.33 m / 0.20 m）、
  **L 型走廊**（0.12 m 薄墙从西边界伸到 x=6.6，机器人必须绕过自由端 90°；
  起点 (0.6,0.8)、桩 (5.0,6.4)）——这是"长暴露盲角"，让遮挡感知有发挥空间。
- 需要第二张地图的原因：指南地图的对角走廊只有 0.20 m 旁通间隙，无法"绕开"，只能减速；
  且保持点无处可放（见 §7 反例）。
- **相位蒙特卡洛**：隐藏目标何时出现对机器人不可知，因此整体平移 `delay ∈ {0,2,4,6} s` 跑 4 次；
  三种方法在同一相位下看到**完全相同**的目标轨迹。共 90 次运行（7 动态场景 × 3 方法 × 4 相位 + 2 静态 × 3）。
- 指标：成功率、碰撞率、完成时间、路径长、终位姿误差、**最小表面间隙**（圆心距 − 两半径）、
  遮挡暴露度（预测时域内落在可达集内的比例）、求解时延/失败、**碰撞时的机器人速度**。

---

## 6. 最终结果

### 6.1 Phase-1 验收（指南硬指标）
17.9 s / 9.46 m / 180 拍，终位姿 **4.0 cm、2.6°、v = 0、ω = 0**，全部通过；求解均值 19.8 ms、p95 26.2 ms。
时域扫描 N = 10…40：均值 11.2 → 35.8 ms，p95 13.5 → 54.7 ms，终误差 3.7–4.4 cm（对 N 不敏感）。

### 6.2 主表（每格：成功率 / 平均完成时间 s / 最小间隙均值 m）
| 场景 | A 反应式 | B 预测式 | C 遮挡感知 |
|---|---|---|---|
| static_map | 1.00 / 17.9 / — | 1.00 / 17.9 / — | 1.00 / 22.1 / — |
| static_clutter | 1.00 / 19.9 / — | 1.00 / 19.9 / — | 1.00 / 24.6 / — |
| crossing | 1.00 / 18.0 / 0.94 | 1.00 / 17.9 / 0.97 | 1.00 / 22.1 / 0.85 |
| head_on | 1.00 / 17.9 / 1.05 | 1.00 / 17.9 / 1.05 | 1.00 / 22.6 / 0.87 |
| blind_wall1 | 1.00 / 17.9 / 1.65 | 1.00 / 17.9 / 1.65 | 1.00 / 22.1 / 1.11 |
| **blind_wall1_fast** | 1.00 / 17.9 / 1.44 | 1.00 / 17.9 / 1.44 | **0.50** / 22.1 / 0.69 |
| corner | 0.75 / 24.3 / 0.01 | 1.00 / 25.2 / 0.06 | 1.00 / 32.8 / **0.44** |
| **corner_fast** | **0.50** / 24.3 / 0.04 | **0.50** / 24.0 / 0.08 | **1.00** / 31.7 / **0.64** |
| corner_two | 0.75 / 24.3 / 0.01 | 1.00 / 25.2 / 0.06 | 1.00 / 32.7 / **0.44** |

### 6.3 动态场景汇总（28 次/方法）
| 方法 | 成功率 | 碰撞次数 | 平均完成时间 | 碰撞时机器人速度 |
|---|---|---|---|---|
| A | 85.7 % | 4 | 20.1 s | 0.50 / 0.58 / 0.60 / 0.58 m/s |
| B | 92.9 % | 2 | 20.6 s | 0.60 / 0.12 m/s |
| C | 92.9 % | 2 | 26.9 s | **0.10 / 0.05 m/s** |

### 6.4 五条解读
1. **A 的失效有方向性**：4 次碰撞全在 0.5–0.6 m/s，即"它正全速撞向目标的运动方向"——
   把目标冻结在观测位置后，"从目标前面绕"变成"绕进目标即将到达的位置"。这不是"没看见"，是"看错了"。
2. **B 的预测在非匀速目标上退化**：匀速目标下 96.4 %，换行人式目标后 92.9 %，`corner_fast` 只有 2/4；
   机理：Kalman 匀速外推在"减速→停顿→再起步"时系统性算错闭合速度。
3. **C 是 `corner_fast` 唯一 4/4 通过的方法**，间隙 0.64 m vs A 0.04 / B 0.08（8 倍），时间 31.7 s（约 +1.3×）。
   机理：C 不预测目标轨迹，只判断"我的路径离遮挡区还剩多少距离"，目标怎么加减速不改变这一点。
4. **C 的失败模式很干净**：`blind_wall1_fast` 里 2/4，两次碰撞速度 0.10 / 0.05 m/s——**机器人已经停住，
   是目标走过来撞它**。全部 8 次动态碰撞里：A 的 4 次**没有一次**是"停住被撞"（都是 0.5–0.6 m/s 的决策错误），
   C 的 2 次**全部**是"停住被撞"。这条统计把"决策错误"和"非合作目标下的物理不可避免"分开了。
5. **C 的时间代价**相对 B 为 1.23–1.32×（绝对值 4–7 s），来自"必须能停住 + 退后 0.8 m 观察"的物理要求，
   不是实现低效。

### 6.5 结论（修订版）
> **遮挡感知不是预测的替代品，而是预测失效时的兜底。** 目标越不"匀速"，B 的预测越不可靠，
> C 的相对优势越明显；在恒速目标下 C 只买到裕度（同样的成功率，7 倍间隙）。

---

## 7. 反例与局限（不掩盖）

1. **`blind_wall1_fast` 里 C 输给 A/B（2/4 vs 4/4）**：指南地图的 0.2 m 挤压走廊里，
   C 按"离遮挡边界 0.8 m 停车"的规则停车时，停车点落在走廊内部——既没有观测优势，
   又因为减速把与往返目标的相遇相位推到更糟的时刻（相位漂移）。
2. **C 假设隐藏目标速度 ≤ 0.5 m/s**（`v_hidden`），目标 0.8–0.85 m/s 时假设被打破。
3. **目标不感知机器人**（开环脚本）：所以"停住被撞"是模型决定的，真实行人会让行；
   机器人也没有"横向让出通行权"的行为——这是最值得做的后续工作。
4. **软约束**：极端情况求解器会违反碰撞约束并接受惩罚；实现了 `status='fail'` 降级路径但未系统触发。
5. **2D 近似**：圆形目标、运动学完美、无打滑、真值位姿（无里程计漂移/SLAM）。
6. **样本量**：每 (场景, 方法) 只有 4 个相位、单一种子，统计置信度有限（4/4 与 2/4 的差异只能算趋势）。
7. **Webots 扩展未经实机验证**（环境没装 Webots），已在 `webots/README.md` 明确标注。

---

## 8. 工程上真正修掉的 bug（可信度证据）

1. **噪声在命中判定之后加入** → 自由空间出现幽灵目标：未命中的射线（原始 3.0 m）被噪声推到 2.99 m
   就被当成命中。改为先判定 `hit < max_range` 再加噪。
2. **地图边界回波没被当作静态** → 贴墙走时静态场景里一直有 3–7 条幽灵航迹。静态剔除改用
   `wall_clearance`（含边界）而不是 `rect_clearance`（只含矩形）。
3. **轴平行射线的边界项符号错误** → `np.where(d > 0, t_hi, …)` 与 `parallel` 掩膜混用时，
   数值上平行的分量（`d = +1e-16`）取到了错误分支，报出 0.4 m 的假墙。改用 `parallel` 掩膜优先。
4. **摆动法向在拐点翻转** → 目标位置瞬移 7 cm（见 §4）。
5. **栅格掩膜绘图转置** → 所有遮挡图关于对角线镜像（`mask` 是 `[ix, iy]`，`imshow` 需要 `.T`）。
6. **CasADi 的矩阵不等式必须方阵** → `opti.subject_to(S >= 0)` 改成 `opti.bounded(0, S, 1e6)`；
   另在 `sqrt` 里加 `1e-12` 避免 Jacobian NaN。

---

## 9. 复现命令

```powershell
cd "D:\2026.9\ME4670J\final project\code"
.venv\Scripts\python.exe -m unittest discover -s tests -v      # 56 个测试，约 15 s
.venv\Scripts\python.exe main.py --phase1                      # 指南验收
.venv\Scripts\python.exe main.py --scenario corner_fast --method C --gif results/corner_fast_C.gif
.venv\Scripts\python.exe -m experiments.benchmark --phases 0 2 4 6   # 90 次，约 10 min
.venv\Scripts\python.exe -m experiments.plot_results
.venv\Scripts\python.exe -m experiments.phase1_sweep
```

---

## 10. 我想请评审重点看的 6 个问题

1. **结论是否站得住**：`corner_fast` 上 C 4/4 vs A/B 2/4，但每个组合只有 4 个相位、单种子。
   要断言"遮挡感知在非匀速目标下保成功率"，最少需要多少样本？是否应该引入随机种子（噪声 + 相位抖动）？
2. **`hold_margin = 0.8 m` 是否过拟合**：这个参数是在 L 型场景上调出来的，直接决定 C 成败。
   有没有更"有原则"的取法（例如由感知视场/遮挡区几何导出，而不是手调）？
3. **保持点/承诺通行的状态机**（停在盲角外 → 观察 → 承诺 1.8 s 穿过）是不是"便宜的启发式"？
   有没有更连续、可微的替代（例如把"暴露时间"作为代价项直接优化）？
4. **软约束 vs 硬约束**：为保证 NLP 永不不可行而把碰撞约束软化，是否削弱了对比的说服力？
   应该怎样系统地统计"求解器付钱撞上去"的次数？
5. **评价指标**：现在用"最小间隙均值"，但它掩盖了分布。是否应该报 TTC（time-to-collision）分布、
   或"间隙 < 0.2 m 的时间占比"？成功率之外，什么指标最能反映"安全"？
6. **公平性**：C 多算了遮挡几何（约 +10–15 % 求解时间），B 没有。这种"信息优势"的比较是否公平？
   要不要给 B 也加"目标运动不确定性"（例如 IMM/CTRV 模型）作为更强的基线？
