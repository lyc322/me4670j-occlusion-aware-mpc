"""3D demos for the project's main features, all from the same MuJoCo gallery.

Each scene is a separate clip:

``scan``       the driving run with the LiDAR hit points drawn as markers
``occlusion``  the same run with the occluded region painted as tiles and the
               frontier highlighted, which is the project's core idea made visible
``floorplan``  an orbit around a generated polyomino house, with the NPC routes
``gauntlet``   the hard house, all moving targets animated
``iwanna``     the serpentine corridor with its arrival-timed barriers
``methods``    one frame per controller (A-F) at the same moment, as a contact sheet

    python -m experiments.mujoco_gallery_demo --scene scan
    python -m experiments.mujoco_gallery_demo --scene all

Writes ``results/demo_<scene>.gif`` and a PNG contact sheet beside it.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

from experiments import scenarios
from simulation.behaviors import build_population
from simulation.floorplan import generate_floorplan, place_furniture
from simulation.gauntlet import generate_gauntlet
from simulation.iwanna import build_iwanna
from simulation.mujoco_gallery import Gallery
from simulation.simulator import ClosedLoopSimulator
from simulation.world import World

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
SCENES = ("scan", "occlusion", "floorplan", "gauntlet", "iwanna", "methods")


def _world_for(scenario, robot_radius=0.17, target_radius=0.25):
    return World(scenario.config()["map"], robot_radius, target_radius)


def _save_gif(tiles, path, duration=90):
    from PIL import Image

    if not tiles:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tiles[0].save(path, save_all=True, append_images=tiles[1:], duration=duration,
                  loop=0, optimize=True)
    picks = [tiles[0], tiles[len(tiles) // 3], tiles[2 * len(tiles) // 3], tiles[-1]]
    width, height = tiles[0].size
    sheet = Image.new("RGB", (width * 2, height * 2), (255, 255, 255))
    for i, tile in enumerate(picks):
        sheet.paste(tile, ((i % 2) * width, (i // 2) * height))
    sheet.save(path.with_suffix(".png"))
    return path


def _label(frame, text):
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 18], fill=(255, 255, 255))
    draw.text((4, 3), text, fill=(20, 20, 20))
    return image


def _run(scenario_name, method="C", seed=0):
    sim = ClosedLoopSimulator(scenarios.get(scenario_name), method=method, seed=seed,
                              record=True)
    return sim, sim.run()


def scene_scan(stride=4, size=(640, 400)):
    sim, result = _run("corner_two")
    gallery = Gallery(sim.world, cylinders=8, markers=300, tiles=0)
    frames = result["frames"]
    tiles = []
    radius = sim.cfg["robot"]["target_radius"]
    for index in range(0, len(frames), stride):
        frame = frames[index]
        pose = np.asarray(frame["pose"], dtype=float)
        tracks = np.asarray(frame.get("tracks", []), dtype=float).reshape(-1, 4)
        gallery.clear()
        gallery.set_cylinders([(row[0], row[1]) for row in tracks], radius=radius,
                              height=0.5)
        scan = sim.lidar.scan(pose, obstacles=())
        points = np.asarray(scan.get("points", []), dtype=float).reshape(-1, 2)
        if len(points):
            gallery.set_markers(points[::2], z=0.12, size=0.03,
                                colour=(0.10, 0.55, 0.90, 1))
        frame_img = gallery.render(pose, width=size[0], height=size[1],
                                   distance=8.0, elevation=-45.0, azimuth=135.0)
        if frame_img is None:
            return None
        tiles.append(_label(frame_img,
                            f"3D LiDAR scan - {len(points)} hits - t {frame['t']:5.1f} s"))
    return _save_gif(tiles, RESULTS / "demo_scan.gif")


def scene_occlusion(stride=6, size=(640, 400)):
    sim, result = _run("corner_two")
    gallery = Gallery(sim.world, cylinders=8, markers=120, tiles=180)
    frames = result["frames"]
    tiles = []
    for index in range(0, len(frames), stride):
        frame = frames[index]
        pose = np.asarray(frame["pose"], dtype=float)
        state = sim.occlusion.analyse(pose)
        gallery.clear()
        shadow = np.argwhere(state["shadow"])
        frontier = np.argwhere(state["frontier"])
        res = state["resolution"]
        tiles_pts = [((i + 0.5) * res, (j + 0.5) * res) for i, j in shadow[::2]]
        gallery.set_tiles(tiles_pts, size=res * 0.42, colour=(0.85, 0.40, 0.10, 0.65))
        gallery.set_markers([((i + 0.5) * res, (j + 0.5) * res) for i, j in frontier[:120]],
                            z=0.12, size=0.045, colour=(0.85, 0.10, 0.15, 1))
        tracks = np.asarray(frame.get("tracks", []), dtype=float).reshape(-1, 4)
        gallery.set_cylinders([(row[0], row[1]) for row in tracks], radius=0.25, height=0.5)
        frame_img = gallery.render(pose, width=size[0], height=size[1],
                                   distance=9.0, elevation=-50.0, azimuth=135.0)
        if frame_img is None:
            return None
        tiles.append(_label(frame_img,
                            f"occlusion map - orange = hidden, red = frontier - "
                            f"t {frame['t']:5.1f} s"))
    return _save_gif(tiles, RESULTS / "demo_occlusion.gif")


def scene_floorplan(size=(640, 420), frames=28):
    plan = generate_floorplan(3)
    specs = build_population(plan, 3, npcs=3, movers=1)
    routes = [np.asarray(spec["waypoints"], dtype=float) for spec in specs]
    place_furniture(plan, routes, 3)
    gallery = Gallery(_world_for(plan.scenario("house_3")), cylinders=8, markers=400,
                      tiles=0)
    dotted = []
    for route in routes:
        for a, b in zip(route[:-1], route[1:]):
            steps = max(2, int(np.linalg.norm(b - a) / 0.35))
            dotted += [tuple(a + (b - a) * (i / steps)) for i in range(steps + 1)]
    gallery.set_markers(dotted[:400], z=0.06, size=0.03, colour=(0.20, 0.35, 0.85, 1))
    movers = [(spec["waypoints"][0][0], spec["waypoints"][0][1])
              for spec in specs if spec.get("kind") == "object"]
    gallery.set_cylinders(movers, radius=0.30, height=0.5, colour=(0.65, 0.45, 0.20, 1))
    centre = (plan.width / 2, -plan.height / 2, 0.5)
    tiles = []
    for k in range(frames):
        azimuth = 360.0 * k / frames
        frame = gallery.render(plan.start, width=size[0], height=size[1],
                               distance=11.5, elevation=-44.0, azimuth=azimuth,
                               lookat=centre)
        if frame is None:
            return None
        tiles.append(_label(frame, f"polyomino house - {len(plan.rooms)} rooms, "
                                   f"{len(plan.doors)} doorways - azimuth {azimuth:.0f} deg"))
    return _save_gif(tiles, RESULTS / "demo_floorplan.gif", duration=110)


def _animated_targets(gallery, specs, t, colours):
    from simulation.dynamic_obstacle import DynamicTarget

    points = []
    for spec in specs:
        target = DynamicTarget(radius=spec.get("radius", 0.25),
                               waypoints=spec["waypoints"],
                               speed=spec.get("speed", 0.5),
                               mode=spec.get("mode", "pingpong"),
                               delay=spec.get("delay", 0.0),
                               name=spec.get("name", "t"),
                               speeds=spec.get("speeds"), accel=spec.get("accel"),
                               pause=spec.get("pause", 0.0), jitter=spec.get("jitter", 0.0))
        state = target.state_at(t)
        if state["active"]:
            points.append((state["pos"][0], state["pos"][1]))
    gallery.set_cylinders(points, radius=0.28, height=0.55, colour=colours)


def scene_gauntlet(size=(660, 420), steps=30, dt=0.6):
    gauntlet = generate_gauntlet(3)
    scenario = gauntlet.scenario()
    gallery = Gallery(_world_for(scenario), cylinders=20, markers=0, tiles=0)
    centre = (gauntlet.plan.width / 2, -gauntlet.plan.height / 2, 0.5)
    tiles = []
    for k in range(steps):
        t = k * dt
        gallery.clear()
        _animated_targets(gallery, gauntlet.specs, t, (0.85, 0.20, 0.25, 1))
        frame = gallery.render(gauntlet.plan.start, width=size[0], height=size[1],
                               distance=14.0, elevation=-55.0,
                               azimuth=120.0 + 0.5 * k, lookat=centre)
        if frame is None:
            return None
        tiles.append(_label(frame, f"gauntlet house - {len(gauntlet.specs)} moving "
                                   f"targets - t {t:4.1f} s"))
    return _save_gif(tiles, RESULTS / "demo_gauntlet.gif", duration=120)


def scene_iwanna(size=(660, 420), steps=30, dt=0.8):
    scene = build_iwanna(11, traps=5)
    gallery = Gallery(_world_for(scene.scenario()), cylinders=8, markers=120, tiles=0)
    centre = (scene.plan.width / 2, -scene.plan.height / 2, 0.6)
    # mark where each barrier fires
    gallery.set_markers([trap.xy for trap in scene.traps], z=0.08, size=0.07,
                        colour=(0.90, 0.45, 0.05, 1))
    tiles = []
    for k in range(steps):
        t = k * dt
        frame = gallery.render(scene.plan.start, width=size[0], height=size[1],
                               distance=13.0, elevation=-58.0,
                               azimuth=100.0 + 0.4 * k, lookat=centre)
        if frame is None:
            return None
        live = [trap for trap in scene.traps if t >= trap.fires_at_s - 2.5]
        gallery.set_cylinders([trap.xy for trap in live], radius=0.34, height=1.0,
                              colour=(0.90, 0.35, 0.10, 1))
        tiles.append(_label(frame, f"trap corridor - {len(live)} barrier(s) live - "
                                   f"t {t:4.1f} s"))
    return _save_gif(tiles, RESULTS / "demo_iwanna.gif", duration=130)


def scene_methods(size=(520, 340)):
    from PIL import Image

    methods = ("A", "B", "C", "D", "E", "F")
    tiles = []
    for method in methods:
        try:
            sim, result = _run("corner_two", method=method)
        except Exception:
            continue
        frames = result["frames"]
        if not frames:
            continue
        # show the closest encounter, which is the moment the methods differ:
        # a fixed timestamp mostly catches everyone parked at the dock
        def closest_clearance(frame):
            pose = np.asarray(frame["pose"], dtype=float)
            best = np.inf
            for truth in sim.targets.truth(frame["t"]):
                best = min(best, float(np.hypot(*(np.asarray(truth["pos"]) - pose[:2]))))
            return best

        pick = min(frames, key=closest_clearance)
        gallery = Gallery(sim.world, cylinders=8, markers=0, tiles=0)
        tracks = np.asarray(pick.get("tracks", []), dtype=float).reshape(-1, 4)
        gallery.set_cylinders([(row[0], row[1]) for row in tracks], radius=0.25, height=0.5)
        frame = gallery.render(np.asarray(pick["pose"], dtype=float),
                               width=size[0], height=size[1], distance=8.5,
                               elevation=-45.0, azimuth=135.0)
        if frame is None:
            return None
        tiles.append(_label(frame, f"method {method} - t {pick['t']:4.1f} s - "
                                   f"{result['status']}"))
    if not tiles:
        return None
    width, height = tiles[0].size
    sheet = Image.new("RGB", (width * 3, height * 2), (255, 255, 255))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 3) * width, (i // 3) * height))
    path = RESULTS / "demo_methods.png"
    sheet.save(path)
    return path


BUILDERS = {
    "scan": scene_scan,
    "occlusion": scene_occlusion,
    "floorplan": scene_floorplan,
    "gauntlet": scene_gauntlet,
    "iwanna": scene_iwanna,
    "methods": scene_methods,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="3D demos of the main features")
    parser.add_argument("--scene", default="all",
                        choices=("all",) + SCENES)
    args = parser.parse_args(argv)
    names = SCENES if args.scene == "all" else (args.scene,)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"  rendering {name} ...")
        made = BUILDERS[name]()
        if made is None:
            print(f"  {name}: no GL context, skipped")
            continue
        print(f"  {name}: {made.name} ({made.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
