"""Render a paired report and a branch-overlay demo from completed simulations."""

import argparse
import json
from pathlib import Path
import statistics

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
from matplotlib import animation
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.stats import binomtest

from experiments.branch_d2_study import FAMILIES, METHODS, trial
from simulation.dynamic_obstacle import TargetSet


LABELS = dict(B="B · Prediction", D="D1", F="F · Final hybrid", fixed="Fixed speed",
              single="Single trajectory", branch="Two branches", no_memory="No memory")
COLORS = ["#8a99ad", "#677997", "#4466a1", "#2b93ae", "#d27a46", "#19785e"]


def read(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    result = {tuple(row["key"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate trials in {path}")
    return result


def metrics(rows):
    fields = ("active_steps", "slow_steps", "cycle_p95", "useful_view_steps", "real_yield_steps",
              "backup_shortfall_steps")
    return dict(n=len(rows), safe=sum(row["safe"] for row in rows),
                contacts=sum(row["contact"] for row in rows),
                timeout=sum(row["status"] == "timeout" and not row["contact"] for row in rows),
                mean_penalized_s=statistics.mean(row["time"] if row["safe"] else row["deadline"] for row in rows),
                **{f"median_{field}": statistics.median(row[field] for row in rows) for field in fields})


def paired(groups, reference):
    pairs = [(g[reference], g["branch"]) for g in groups]
    gained = sum(not x["safe"] and y["safe"] for x, y in pairs)
    lost = sum(x["safe"] and not y["safe"] for x, y in pairs)
    times = [y["time"] - x["time"] for x, y in pairs if x["safe"] and y["safe"]]
    return dict(gained=gained, lost=lost, p=float(binomtest(gained,gained+lost).pvalue) if gained+lost else 1.,
                both_safe=len(times), median_paired_time_s=statistics.median(times) if times else None)


def plot(groups, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    positions = np.arange(len(FAMILIES))
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        stats = [metrics([group[method] for key, group in groups.items() if key[0] == family])
                 for family in FAMILIES]
        x = positions + (i - 2.5) * .13
        axes[0].bar(x, [s["safe"] / s["n"] * 100 for s in stats], .12, color=color, label=LABELS[method])
        axes[1].bar(x, [s["mean_penalized_s"] for s in stats], .12, color=color)
    for ax in axes:
        ax.set_xticks(positions, [name.title() for name in FAMILIES])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axes[0].set(ylabel="Safe docking (%)", ylim=(0,105))
    axes[1].set(ylabel="Mean time with failures scored at 36 s")
    axes[0].legend(fontsize=8, loc="lower left", ncol=2)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def demo(groups, generated, overall, out):
    matched = [(k, g) for k, g in groups.items() if k[0]=="door" and g["branch"]["active_steps"]]
    chosen = [
        min((p for p in matched if p[0][-1] % 5 == 0),
            key=lambda p: (not p[1]["branch"]["safe"], -p[1]["branch"]["useful_view_steps"],p[0]))[0],
        min((p for p in matched if p[0][-1] % 5 != 0),
            key=lambda p: (p[1]["branch"]["real_yield_steps"] == 0, not p[1]["branch"]["safe"],
                           -p[1]["branch"]["real_yield_steps"],p[0]))[0]]
    if generated:
        chosen.append(min(generated, key=lambda k: (not generated[k]["branch"]["safe"],
                                                    -generated[k]["branch"]["useful_view_steps"], k)))
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    header = fig.text(.5, .92, "", ha="center", fontsize=23, weight="bold", color="#172b41")
    sub = fig.text(.5, .85, "", ha="center", fontsize=12, color="#52617a")
    footer = fig.text(.5, .08, "", ha="center", fontsize=10, color="#52617a")
    axes = [fig.add_axes([.045,.19,.44,.59]), fig.add_axes([.515,.19,.44,.59])]
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    fps = 10
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=1900,
                                    extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    with writer.saving(fig, str(out), dpi=100):
        for index, key in enumerate(chosen):
            panels = []
            for ax, method in zip(axes, ("F", "branch")):
                row, log, scenario = trial((*key, method), capture=True)
                stored = (generated if key[0] == "generated" else groups)[key][method]
                if stored["status"] != row["status"] or abs(stored["time"]-row["time"]) > .15:
                    raise ValueError(f"Replay differs for {row['key']}")
                for step in log:
                    decision = step.get("branch_decision") or {}
                    common_count = decision.get("shared_steps",0)
                    if common_count and not np.allclose(decision["nominal"][:common_count],
                                                        decision["contingency"][:common_count]):
                        raise ValueError("The two trajectories diverged before the observation split")
                ax.clear()
                ax.set(xlim=(0,scenario.width), ylim=(0,scenario.height), aspect="equal",
                       xticks=[], yticks=[], facecolor="#f5f8fc", title=LABELS[method])
                for a,b,c,d in scenario.walls + scenario.furniture:
                    ax.add_patch(Rectangle((a,b),c-a,d-b,fc="#c0cad8",ec="#9ba9b9"))
                ax.scatter(*scenario.dock[:2], c="#7796b5", marker="s", s=38)
                body = Circle((0.,0.), .17, fc="#176e65" if method == "branch" else "#3a6aaf")
                ax.add_patch(body)
                people = [Circle((0.,0.), .25, fc="#d27b3d", zorder=5) for _ in scenario.targets]
                for person in people:
                    ax.add_patch(person)
                unknown = ax.scatter([], [], s=7, c="#f3a356", alpha=.22)
                shared, = ax.plot([], [], color="#6352b1", lw=3)
                go, = ax.plot([], [], color="#2ca184", lw=2)
                backup, = ax.plot([], [], color="#e58857", lw=2, ls="--")
                text = ax.text(.025,.98,"",transform=ax.transAxes,va="top",fontsize=9,
                               bbox={"fc":"white","ec":"none","alpha":.90})
                panels.append((row, log, TargetSet.from_specs(scenario.targets,.25), body, people,
                               unknown, shared, go, backup, text))
            header.set_text(("Door detected clear", "Observed pedestrian · yield", "Procedural floor plan")[index])
            sub.set_text(f"Matched map and LiDAR seed {key[-1]}   |   Left: current Final   Right: new planner")
            end = max(p[0]["time"] for p in panels)
            for frame in range(15*fps):
                t = end*min(1., frame/(14*fps))
                for row, log, targets, body, people, unknown, shared, go, backup, text in panels:
                    step = log[min(len(log)-1,round(t/.1))]
                    body.center = step["x"],step["y"]
                    for person, circle in zip(people,targets.circles(step["t"])):
                        person.center = circle.x,circle.y
                    decision = step.get("branch_decision") or {}
                    unknown.set_offsets(np.asarray(decision.get("hidden",[])).reshape(-1,2))
                    nominal = np.asarray(decision.get("nominal",[])).reshape(-1,2)
                    retreat = np.asarray(decision.get("contingency",[])).reshape(-1,2)
                    common = decision.get("shared_steps",0)
                    shared.set_data(*nominal[:common].T)
                    go.set_data(*nominal[max(0,common-1):].T)
                    backup.set_data(*retreat[max(0,common-1):].T)
                    action = decision.get("mode","tracking").replace("_"," ")
                    if t >= row["time"]:
                        action = "contact" if row["contact"] else row["status"]
                    text.set_text(f"{step['applied_v']:+.2f} m/s  |  {action}")
                footer.set_text(f"{t:.1f} s   ·   Purple: shared prefix   ·   Green: progress   ·   Orange: yield")
                writer.grab_frame()
        for ax in axes:
            ax.set_visible(False)
        header.set_text("Held-out paired results")
        sub.set_position((.5,.67))
        sub.set_text("\n\n".join(f"{LABELS[m]}     {overall[m]['safe']}/{overall[m]['n']} safe docks"
                                 f"     {overall[m]['contacts']} contacts" for m in METHODS))
        footer.set_text("Two-stage sampled MPC with soft risk costs. Video clips illustrate individual cases.")
        for _ in range(7*fps):
            writer.grab_frame()
    plt.close(fig)
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    root = args.out
    results = read(root / "final-d2-matrix.jsonl")
    ablation = read(root / "final-d2-ablation.jsonl")
    expected = {(f,g,s,m) for f in FAMILIES for g in range(4) for s in range(310,315) for m in METHODS}
    if set(results) != expected or set(ablation) != {(*key[:3],"no_memory") for key in expected}:
        raise ValueError("Incomplete held-out matrix or ablation")
    groups = {}
    for key,row in {**results,**ablation}.items():
        groups.setdefault(key[:-1],{})[key[-1]] = row
    floor = {}
    for key,row in read(root/"final-d2-generated.jsonl").items():
        floor.setdefault(key[:-1],{})[key[-1]] = row
    if len(floor) != 4 or any(set(g) != {"B","F","branch"} for g in floor.values()):
        raise ValueError("Incomplete procedural floor-plan trials")
    npc = read(root/"final-d2-npc.jsonl")
    if set(npc) != {(*key,"branch_npc") for key in floor}:
        raise ValueError("Incomplete learned-prediction trials")
    regression = read(root/"final-d2-regression.jsonl")
    if len(regression) != 12:
        raise ValueError("Incomplete regression scenarios")
    overall = {m:metrics([g[m] for g in groups.values()]) for m in (*METHODS,"no_memory")}
    summary = dict(overall=overall,
                   by_family={family:{m:metrics([g[m] for key,g in groups.items() if key[0]==family])
                                      for m in (*METHODS,"no_memory")} for family in FAMILIES},
                   paired={m:paired(groups.values(),m) for m in (*METHODS,"no_memory") if m!="branch"},
                   generated={**{m:metrics([g[m] for g in floor.values()]) for m in ("B","F","branch")},
                              "branch_npc":metrics(list(npc.values()))},
                   regression=[dict(key=key,status=row["status"],time=row["time"])
                               for key,row in sorted(regression.items())])
    summary_file = root/"final-d2-summary.json"
    summary_file.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plot(groups,root/"final-d2-comparison.png")
    summary["clips"] = demo(groups,floor,overall,root/"final-d2-demo.mp4")
    summary_file.write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
