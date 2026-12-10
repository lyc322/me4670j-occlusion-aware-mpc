"""3D demo: the controllers driving the same map, rendered in MuJoCo.

Two clips come out of this script:

* ``--scene map``   the guide map as 3D geometry, one controller driving the run
  with **3D LiDAR** (``MuJoCoLidar``), every recorded step re-rendered from the
  chase camera and stitched into a GIF. The geometry and the ranges are the 3D
  ones; the motion is still the planar differential drive, stated on every frame.
* ``--scene house`` an orbit around the two-floor house with the lift shaft, so the
  multi-level geometry is visible from every side.

    python -m experiments.mujoco_demo
    python -m experiments.mujoco_demo --scene house

Writes ``results/demo_3d_<scene>.gif`` (and a ``.png`` contact sheet of four
frames, for readers who cannot play a GIF).
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

from experiments import scenarios
from simulation.multilevel import MultiLevelScene, generate_multilevel_house
from simulation.simulator import ClosedLoopSimulator
from simulation.world import Circle

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"


def _label(image, text):
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 20], fill=(255, 255, 255))
    draw.text((5, 4), text, fill=(20, 20, 20))
    return image


def map_demo(scenario_name: str, method: str, stride: int, width: int, height: int,
             gif_path: pathlib.Path):
    from PIL import Image

    from simulation.mujoco_lidar import MuJoCoLidar

    sim = ClosedLoopSimulator(scenarios.get(scenario_name), method=method, seed=0,
                              record=True)
    sim.lidar = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                            sim.cfg["robot"]["robot_radius"])
    result = sim.run()
    scene = sim.lidar.scene
    frames = result.get("frames", [])
    if not frames:
        return None
    radius = sim.cfg["robot"]["target_radius"]
    tiles = []
    for index in range(0, len(frames), stride):
        frame = frames[index]
        tracks = np.asarray(frame.get("tracks", []), dtype=float).reshape(-1, 4)
        scene.set_circles([Circle(x=float(row[0]), y=float(row[1]), radius=radius)
                           for row in tracks[:4]])
        image = scene.render(np.asarray(frame["pose"], dtype=float),
                             width=width, height=height, distance=6.0,
                             elevation=-40.0, azimuth=135.0)
        if image is None:
            return None
        tiles.append(_label(Image.fromarray(image),
                            f"{scenario_name} / method {method} - t {frame['t']:5.1f} s "
                            f"- {len(tracks)} target(s) in view - planar motion, 3D sensing"))
    tiles[0].save(gif_path, save_all=True, append_images=tiles[1:],
                  duration=int(100 * stride), loop=0)
    contact = pathlib.Path(gif_path).with_suffix(".png")
    picks = [tiles[0], tiles[len(tiles) // 3], tiles[2 * len(tiles) // 3], tiles[-1]]
    sheet = Image.new("RGB", (width * 2, height * 2), (255, 255, 255))
    for i, tile in enumerate(picks):
        sheet.paste(tile, ((i % 2) * width, (i // 2) * height))
    sheet.save(contact)
    return gif_path, contact, len(tiles)


def house_demo(gif_path: pathlib.Path, width=900, height=620, step=15):
    from PIL import Image

    house = generate_multilevel_house(7, floors=2)
    scene = MultiLevelScene(house)
    scene.set_robot(0, house.levels[0].start)
    scene.set_robot(1, house.levels[1].start)
    tiles = []
    for azimuth in range(0, 360, step):
        frame = scene.render_overview(width=width, height=height, azimuth=float(azimuth))
        if frame is None:
            return None
        tiles.append(_label(Image.fromarray(frame),
                            f"two-floor house, lift shaft - camera azimuth {azimuth} deg"))
    tiles[0].save(gif_path, save_all=True, append_images=tiles[1:],
                  duration=120, loop=0)
    contact = pathlib.Path(gif_path).with_suffix(".png")
    picks = [tiles[0], tiles[len(tiles) // 4], tiles[len(tiles) // 2], tiles[3 * len(tiles) // 4]]
    sheet = Image.new("RGB", (width * 2, height * 2), (255, 255, 255))
    for i, tile in enumerate(picks):
        sheet.paste(tile, ((i % 2) * width, (i // 2) * height))
    sheet.save(contact)
    return gif_path, contact, len(tiles)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="3D demo clips from MuJoCo")
    parser.add_argument("--scene", choices=("map", "house"), default="map")
    parser.add_argument("--scenario", default="corner_two")
    parser.add_argument("--method", default="C")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=460)
    args = parser.parse_args(argv)

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.scene == "map":
        gif = RESULTS / "demo_3d_map.gif"
        made = map_demo(args.scenario, args.method, args.stride,
                        args.width, args.height, gif)
    else:
        gif = RESULTS / "demo_3d_house.gif"
        made = house_demo(gif)

    if made is None:
        print("  no GL context: the demo needs a MuJoCo renderer, skipped")
        return 1
    gif_path, contact, count = made
    print(f"  {count} frames -> {gif_path} ({gif_path.stat().st_size // 1024} KB)")
    print(f"  contact sheet -> {contact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
