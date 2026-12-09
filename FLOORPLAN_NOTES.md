# Floor-plan learning: procedural houses and learned NPC routines

An extension, not part of the course brief. The idea: every run happens in a
**new house**, generated roguelike-style, and the robot should learn how the
people in it behave instead of assuming they walk in a straight line forever.

## What is here

| file | what it does |
| --- | --- |
| `simulation/floorplan.py` | generates a connected house of `cols x rows` rooms (default 4 x 3 = 12). Doorways are a random spanning tree of the room graph plus ~30 % extra openings, so the house always connects and often loops. Furniture is placed afterwards, and only where it cannot sit on an NPC routine. Emits a normal `Scenario`, so the planner, MPC, tracker and risk model are untouched. |
| `simulation/floorplan.py` (`build_npcs`) | an NPC grammar: `commuter` (ping-pong between two rooms), `patroller` (loop through 4-5 rooms), `wanderer` (long loop, with acceleration), `loiterer` (loops with 1-2 s pauses). Routes are polylines through room centres and doorway points. |
| `experiments/floorplan_npc_learning.py` | trains on 8 houses and tests on 4 **unseen** houses: an archetype classifier and a 2 s displacement regressor, compared against the two baselines the controllers use today. |
| `tests/test_floorplan.py` | connectivity, determinism, validity of the generated scenarios, furniture-vs-route clearances. |

Run it with:

```powershell
.venv\Scripts\python.exe -m experiments.floorplan_npc_learning
```

## What it found

Held-out houses, 2 486 test samples from 4 houses the model never saw:

| regime | "it stays put" | constant velocity | learned |
| --- | --- | --- | --- |
| steady speed | 82.3 cm | 72.5 cm | **65.0 cm** |
| speed changing | 144.2 cm | 449.8 cm | **114.8 cm** |
| all | 86.7 cm | 99.7 cm | **68.6 cm** |

Archetype classification: **97.4 %** on unseen houses with all features, **38 %**
with velocity and acceleration removed (chance is 25 %). That gap is the honest
part of the result: the four archetypes differ in their speed statistics by
construction, so the classifier is mostly a speed/acceleration classifier; the
geometric features alone barely beat chance. The *prediction* result is the one
that matters, and it holds with the layout-invariant feature set only.

The constant-velocity column is the point of this table: on NPCs that change speed
it degrades to 4.5 m of error, while a model that has learned the routine stays at
1.1 m. This is a different measurement from the guide-map study in
`results/prediction_under_acceleration.md`, and the two disagree in an instructive
way - there, constant velocity keeps a x1.21 edge on an accelerating target and
only loses when the target stops in the robot's path. The difference is the data:
these NPCs turn at doorways, loop back through rooms and pause, so a straight-line
rollout is wrong far more often than on a corridor target. A learned routine prior
is what replaces that failure mode; on the corridor targets it would buy much
less.

## Honest limits

* Perfect tracking: the study records the NPC's true trajectory, not the LiDAR
  track. The tracker's own error is 2-4 cm (`results/phase3` in the sibling
  implementation), small compared to the 70-100 cm prediction errors here, but it
  is not zero and it is not modelled.
* Two seconds is the MPC horizon; the learned model is a regressor on that fixed
  horizon, not a receding trajectory predictor.
* The lives here are scripted archetypes. Real behaviour would be messier, and
  the "learning" would have to run online rather than on a pre-collected dataset.
* The house is still treated as a *known* map (the project's standing
  assumption). Learning the map itself would be a different, much larger feature
  (SLAM).

## How to wire it into the controller (not done here)

The seam is one function. `simulation/simulator.py` builds the obstacle rollouts
in `_obstacle_steps()` from `track.pos` and `track.vel` (constant velocity).
Replacing that with `model.predict(features(track, world))` would make method D:

1. save the fitted models with `joblib.dump` from
   `experiments/floorplan_npc_learning.py`;
2. add a `D` entry to `configs/methods.yaml` with `predictor: learned` and the
   model path;
3. in `_obstacle_steps`, branch on that profile and call the regressor instead of
   `pos + vel * dt * k`;
4. re-run `experiments/benchmark.py` with method D.

That is a two-hour change, but it changes the controller, so it should be a
separate decision with its own benchmark, not bundled into this study.
