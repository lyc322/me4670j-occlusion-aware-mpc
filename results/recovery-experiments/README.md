# Blind-junction docking experiments

These experiments were run from the [`v1-baseline`](https://github.com/lyc322/me4670j-occlusion-aware-mpc/tree/v1-baseline) simulator. The robot uses LiDAR and MPC to navigate a lab corridor with a blind side entrance and a recessed refuge where it can yield to pedestrians.

## Paired benchmark

The benchmark covers 160 scenarios across two layouts, four pedestrian timing conditions, and 20 seeds. Three controllers ran each scenario for a total of 480 runs. Safe docking required reaching the dock without footprint contact within 90 seconds.

| Controller | Safe docks, all scenarios | Safe docks, critical timing |
| --- | ---: | ---: |
| Rule baseline | 112/160 | 25/40 |
| Recovery check using the current scan | 97/160 | 14/40 |
| Recovery check using scan history | 97/160 | 14/40 |

In the critical condition, the pedestrian starts walking from the hidden branch 13–16 seconds after the run begins. The [demo video](recovery-formal-demo.mp4) shows two cases from the original benchmark. The second clip shows both recovery-check variants stopping while still in the pedestrian's path. See the [comparison plot](recovery-formal-comparison.png), [results summary](recovery-formal-summary.json), and [raw runs](recovery-formal-runs.jsonl).

## Reduced approach speed

The follow-up caps the rule baseline's approach speed at 0.25 m/s in the last 2.3 m before the corridor entrance. On the [same 40 critical scenarios](recovery-slow-approach-critical.jsonl), it completed 39 safe docks with zero contacts and one timeout. The original rule baseline completed 25 safe docks and had 15 contacts. In the [four no-pedestrian spot checks](recovery-slow-approach-clear-pilot.jsonl), the cap added 3.3 seconds per run. The [follow-up pilot](recovery-slow-approach-pilot.jsonl) contains 12 additional critical or late scenarios.

## Reproduce from the repository root

```sh
python -m pip install -r requirements.txt
python -m experiments.recovery_matrix --out reproduced/matrix.jsonl
python -m experiments.recovery_report --raw reproduced/matrix.jsonl --out reproduced
python -m experiments.recovery_approach --regimes critical --out reproduced/slow-approach-critical.jsonl
```

To render the original benchmark demo, install `imageio-ffmpeg`. The render replays the chosen scenarios.

```sh
python -m pip install imageio-ffmpeg
python -m experiments.recovery_demo --raw reproduced/recovery-formal-runs.jsonl --out reproduced/recovery-formal-demo.mp4
```
