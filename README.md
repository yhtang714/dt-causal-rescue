# Digital Twin-Empowered Causal Decision-Making and Execution for Rescue Robot Debris Removal

Code and demonstration videos of the paper. A simulated UR5 arm with a Robotiq 2F-85 gripper removes debris from a
collapsed pile until a buried target is exposed. At every step the method builds the feasible picks and pushes, ranks
them with a candidate-set Transformer trained on the measured consequences of actions, simulates the top-ranked actions
in a digital twin of the pile, and executes the first choice unless the twin shows that it is harmful or clearly worse
than another checked action.

## Demonstrations

The four scenes are the example rescues shown in the paper, one per benchmark group. The full videos are in
`media/`; the previews below show the last action of each rescue.

### Digital twin

The digital twin checks the candidate actions and also carries out the selected action with its simplified pick and
push, as in the benchmark of the paper. The left column lists the checked actions in the order of the ranker with
their measured delivery; the executed action is yellow, a harmful action (trap) is orange.

| 30 cubes, scene 101 | 50 cubes, scene 108 |
|---|---|
| ![30 cubes](media/twin/twin_30cubes_scene101.gif) | ![50 cubes](media/twin/twin_50cubes_scene108.gif) |
| [video](media/twin/twin_30cubes_scene101.mp4), 4 actions | [video](media/twin/twin_50cubes_scene108.mp4), 8 actions |

| 50 mixed pieces, scene 100 | 80 mixed pieces, scene 102 |
|---|---|
| ![50 mixed](media/twin/twin_50mixed_scene100.gif) | ![80 mixed](media/twin/twin_80mixed_scene102.gif) |
| [video](media/twin/twin_50mixed_scene100.mp4), 7 actions | [video](media/twin/twin_80mixed_scene102.mp4), 22 actions |

These videos replay the stored runs of the paper (`records/`): every decision and every pile state between two
actions are the stored ones; the motion of each action is simulated again from the stored state and ends in the next
stored state.

### UR5 arm

The decisions are made in the same way, and the simulated UR5 arm executes them: a pick grasps the piece and places
it in the drop tote, a push moves the piece with the closed jaws. The arm does not move a piece exactly as the
simplified push of the twin does, so a rescue takes a different number of actions. Each decision is shown as the
digital twin sees it, then the arm acts. These are live runs of the code in this repository.

| 30 cubes, scene 101 | 50 cubes, scene 108 |
|---|---|
| ![30 cubes](media/arm/arm_30cubes_scene101.gif) | ![50 cubes](media/arm/arm_50cubes_scene108.gif) |
| [video](media/arm/arm_30cubes_scene101.mp4), 8 actions | [video](media/arm/arm_50cubes_scene108.mp4), 18 actions |

| 50 mixed pieces, scene 100 | 80 mixed pieces, scene 102 |
|---|---|
| ![50 mixed](media/arm/arm_50mixed_scene100.gif) | ![80 mixed](media/arm/arm_80mixed_scene102.gif) |
| [video](media/arm/arm_50mixed_scene100.mp4), 5 actions | [video](media/arm/arm_80mixed_scene102.mp4), 19 actions |

## Installation

    pip install -r requirements.txt

Python 3.10 or newer. PyBullet is built from source on recent Python versions and needs a C++ compiler. `ffmpeg` is
needed to write videos. The `ompl` package plans the transit moves of the arm.

## Running

Digital twin, as in the benchmark:

    python3 demo_twin.py --pile aval_hom30 --seed 101
    python3 demo_twin.py --pile aval_het --seeds 100-131 --no-video
    python3 demo_twin.py --replay records/aval_hom30_101.json

The first command runs one scene and writes `output/twin_<pile>_seed<seed>.mp4` with the record of the run. The second
runs a whole group without video and prints the number of rescued scenes. The third draws the video of a stored run.

Simulated arm:

    python3 demo.py --pile aval_het --seed 100
    python3 demo.py --pile aval_het --seed 100 --no-video

| Group | `--pile` | Benchmark scenes (`--seed`) | Action budget |
|---|---|---|---|
| 30 cubes | `aval_hom30` | 100 to 106 | 24 |
| 50 cubes | `aval_hom50` | 100 to 115 | 32 |
| 50 mixed pieces | `aval_het` | 100 to 131 | 24 |
| 80 mixed pieces | `aval_het80` | 100 to 111 | 32 |

A run ends when the target exposure reaches 0.90 or the action budget is spent. On one CPU core a decision takes 5 to
45 s, and a run without video takes between one minute and half an hour. Writing a video adds the time of the
software renderer, about half a second per frame.

## Training the ranker

    python3 training/train.py --csv data/labelled_actions.csv --save_dir models/cat_new

`data/labelled_actions.csv` is the data set of the paper: 542 pile states from 38 episodes with 7737 feasible actions,
each applied in the digital twin from the same state and labelled with its measured effect on the target exposure and
the burial depth. The command above trains the candidate-set Transformer on it with the settings of the paper and
stops early on a held-out tenth of the states. The shipped model is `models/cat/best.pt`.

The data can be collected again, which takes several CPU hours per group:

    python3 training/collect.py --pile aval_het   --seeds 0-11 --out data/het50.csv
    python3 training/collect.py --pile aval_hom50 --seeds 0-11 --out data/hom50.csv
    python3 training/collect.py --pile aval_het80 --seeds 0-7  --out data/het80.csv
    python3 training/collect.py --pile aval_hom30 --seeds 0-5  --out data/hom30.csv
    python3 training/merge.py data/het50.csv data/hom50.csv data/het80.csv data/hom30.csv --out data/new.csv

## Layout

| Path | Content |
|---|---|
| `demo_twin.py`, `demo.py` | entry points of the two demonstrations |
| `robot_demo/twin.py` | decision loop with the digital twin executing the actions, and its video |
| `robot_demo/coordinator.py`, `robot_demo/arm.py` | decision loop with the arm, and its video |
| `robot_demo/scenes.py`, `sim.py`, `rubble_generator.py` | workcell, collapse piles, debris pieces |
| `causal_core/verify.py` | confirm-or-correct check of the top-ranked actions in the digital twin |
| `causal_core/actions.py` | action space, simplified pick and push of the digital twin |
| `causal_core/` (other files) | feasibility gates and action features |
| `perception/state_analyzer.py` | target exposure, burial depth, occluders |
| `decision/` | candidate-set Transformer and its loader |
| `production_robot_controller.py`, `robot_geometry.py` | grasp, push and motion planning of the arm |
| `training/` | data collection, merging and training |
| `models/cat/best.pt` | ranker of the paper |
| `scenes/` | settled piles of the benchmark and training scenes |
| `records/` | stored runs of the four example rescues |
| `assets/` | robot, gripper, tote and object models |

## Reproducibility

A run is deterministic on one machine: repeating a command gives the same actions. The contact dynamics of a pile are
sensitive, however, and PyBullet builds on different machines can differ in the last digits. A single scene may
therefore need a different number of actions than in the paper, and a scene close to the action budget may change its
outcome. The paper reports rates over 67 scenes. The files in `records/` keep the four example rescues exactly as they
were obtained for the paper, and `demo_twin.py --replay` draws them from these files.

## Assets

The UR5, Robotiq 2F-85 and tote models in `assets/` come from third-party sources and remain under their own licences.
