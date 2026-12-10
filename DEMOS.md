# 3D demos

Every main feature has a clip now. All of them come from the same MuJoCo gallery
(`simulation/mujoco_gallery.py`), which builds one model up front and then moves
pools of props around between frames: cylinders for moving targets, markers for
scan points and route dots, flat tiles for occluded cells and trap positions.

| file | what it shows | how it is made |
| --- | --- | --- |
| `results/demo_3d_map.gif` | one full run, chase camera, 3D LiDAR driving the controller | `experiments/mujoco_demo.py --scene map` |
| `results/demo_3d_house.gif` | orbit around the two-floor house and the lift shaft | `experiments/mujoco_demo.py --scene house` |
| `results/demo_scan.gif` | the LiDAR hit points as blue markers while the robot drives | `experiments/mujoco_gallery_demo.py --scene scan` |
| `results/demo_occlusion.gif` | the hidden region as orange tiles, the frontier as red markers - the project's core idea made visible | `--scene occlusion` |
| `results/demo_floorplan.gif` | orbit around a generated polyomino house, NPC routes as dotted lines | `--scene floorplan` |
| `results/demo_gauntlet.gif` | the hard house, all eleven moving targets animated | `--scene gauntlet` |
| `results/demo_iwanna.gif` | the serpentine trap corridor, barriers lighting up at their firing times | `--scene iwanna` |
| `results/demo_methods.png` | one frame per controller (A-F) at *its own closest encounter* | `--scene methods` |

Every clip also has a four-frame PNG contact sheet next to it, for places that
cannot play a GIF.

```powershell
.venv\Scripts\python.exe -m experiments.mujoco_gallery_demo --scene all
```

## What the clips do and do not claim

* The **geometry and the sensing are 3D**: walls are extruded boxes, and the
  `scan` and driving clips feed the controller with `MuJoCoLidar`, which ray-casts in
  the 3D scene. In the 3D-vs-2D check the ranges agree to 1e-16 m.
* The **motion is not**: the robot still integrates the planar differential-drive
  model, there is no contact dynamics and nothing can tip. Every frame's caption
  says so.
* The occlusion clip paints the *analysis* the controller uses, at the same poses it
  used, so what you see is the map the decision was made from, not a dramatisation.

## Camera note

MuJoCo free cameras take a **negative elevation** when looking down from above; a
positive value puts the camera under the floor and renders the slab's underside.
The chase shots use `distance 6-8, elevation -40`, overviews `distance 11-14,
elevation -44 to -58`.
