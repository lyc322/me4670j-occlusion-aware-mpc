# 可选的 Webots 三维扩展（加分项）

> 说明：本项目的所有指标、图和结论都来自 2D 闭环仿真（`simulation/simulator.py`），
> Webots 只是"把同一套算法搬到三维场景"的演示性扩展。开发环境没有安装 Webots，
> 因此本目录的代码**未经 Webots 实机验证**，是按 Webots R2023b 的 API 编写的参考集成，
> 需要按你的 Webots 版本微调。

## 文件

```
webots/
  build_scene.py                     从 configs/map.yaml 生成 arena.wbt（几何与 2D 完全一致）
  arena.wbt                          生成的三维场景（可直接在 Webots 打开）
  controllers/me4670j_controller/    复用 code/ 下的全部模块的主控制器
  controllers/target_driver/         用 Supervisor 驱动目标圆柱（与 `corner` 场景同一条时序）
```

## 用法

```powershell
cd "final project\code"
.venv\Scripts\python.exe webots\build_scene.py     # 重新生成 arena.wbt
# 然后在 Webots 中打开 webots\arena.wbt 并运行
```

- 场景：`RectangleArena` 10 m × 8 m，两个隔墙 + 家具块，机器人（差速轮 + 180 线 3 m LiDAR），
  以及由 Supervisor 驱动的目标圆柱。
- 坐标映射：Webots 场景以原点为中心，因此 `x_webots = x_map - 5`、`y_webots = y_map - 4`
  （控制器里已处理）。
- 控制器直接 import `code/` 下的 `configs` / `planning` / `perception` / `simulation` 模块，
  所以三维场景里跑的**就是**报告中评估的同一个 MPC，而不是另写一套。

## 已知的差异与注意事项

1. Webots 的 `Lidar` 返回 `getRangeImage()`，单位与噪声模型与 2D 模型略有不同，
   `me4670j_controller.scan()` 只做了最简映射；正式使用建议改用 `range_image` + 标定。
2. 控制器的位姿直接取 GPS + Compass（真值），没有模拟里程计漂移；
   报告中的 2D 结果同样是真值位姿输入（MPC 只用到位姿，不依赖 SLAM）。
3. 若你的 Webots 版本不接受 `#VRML_SIM R2023b` 头部或 `Lidar` 字段名，
   按报错改 `build_scene.py` 中的模板即可。
