# K1 Single-Leg Stance (Scripted Motion)

[日本語](README.md) | English

The Booster K1 stands on its right leg, holds a pose with the left thigh raised and the knee bent for 5 seconds, then returns to standing on both legs.
The motion plays back predefined joint angles in order. Only while the robot is on one leg, the support ankle is corrected using the tilt measured by the IMU. No reinforcement learning is involved.

It is written as a task for the official [booster_deploy](https://github.com/BoosterRobotics/booster_deploy), so the same code runs in MuJoCo and on the real robot.

For the reasoning behind the design, and what was changed after falls on the real robot, see [HOW_IT_WORKS.en.md](HOW_IT_WORKS.en.md).

Code comments, `--help` text, and console messages are in Japanese.

## Which task to use

Use **`k1_juggle_pose_in30_aim4`**. This is the configuration that completed 5 out of 5 runs unassisted on the real robot on 2026-12-21.

| Task | What it does |
|---|---|
| `k1_juggle_pose_shift_in30` | Shifts the center of mass (CoM) toward the right foot and back. No foot is lifted |
| `k1_juggle_pose_low_in30_aim4` | Lifts the left foot 3 cm and puts it back down |
| `k1_juggle_pose_in30_aim4` | Goes all the way to the raised-thigh pose and back |

Other tasks are registered too, but they are for comparison or are prototypes.
In particular, tasks with `look` or `thigh_horizontal` in the name have not been tried on the real robot.

## Core logic

`inference()` in `deploy_task/juggle_pose/task.py` is called every control cycle (10 ms).

```
target angles = keyframes interpolated at the current time
tilt          = computed from the IMU orientation
if tilt exceeds 25°: safety stop
if in a single-leg segment:
    error = tilt − tilt at start − desired tilt
    support ankle += kp × error + kd × angular velocity      # limited to ±0.08 rad
return target angles
```

| Path | Contents |
|---|---|
| `deploy_task/juggle_pose/` | The booster_deploy task itself |
| `k1pose/` | Interpolation, ankle correction, keyframe I/O, etc. |
| `keyframes/` | Joint angles. The tasks above use `juggle_right_support_in30.yaml` |
| `sim_check.py`, `sim_probes.py` | Run the motion headless in MuJoCo and check for falls and torque limits |
| `solve_keyframes.py` | From inputs such as the thigh angle, solves for joint angles that put the CoM over the support foot, and writes the YAML |

`task.py` looks for `k1pose/` and `keyframes/` two folders up, so keep the folder layout as it is.
`DESIGN.md` and `REAL_TRIALS.md`, which are mentioned in code comments, are not included in this repository.

## Running in simulation

Place the three repositories side by side in the same folder.

```bash
git clone https://github.com/Hayataka-Arao/Booster-k1-single-leg-stance
git clone https://github.com/BoosterRobotics/booster_deploy
git clone https://github.com/BoosterRobotics/booster_assets
git -C booster_deploy checkout 7bb1462
pip install -e booster_assets
pip install -r booster_deploy/requirements.txt "torch<2.16"   # booster_deploy (7bb1462) does not start with torch 2.16

# Headless
cd Booster-k1-single-leg-stance
python sim_check.py --booster-deploy ../booster_deploy --keyframes keyframes/juggle_right_support_in30.yaml --balance-roll-cap 0.07

# With the viewer
ln -s "$(pwd)/deploy_task/juggle_pose" ../booster_deploy/tasks/juggle_pose
cd ../booster_deploy
python scripts/deploy.py --task k1_juggle_pose_in30_aim4 --mujoco
```

## Running on the real robot

**Always protect the robot against falls.** The official instructions require suspending it from a hoist in CUSTOM mode.
Our successful runs were on one robot (firmware 1.8.0.9) and one floor. There is no guarantee that another robot will balance the same way, or that this one will on another floor.

On the robot, clone `Booster-k1-single-leg-stance` and `booster_deploy` into your own folder, then do the same `checkout` and symlink steps as above.

```bash
source /home/booster/.booster_venv/bin/activate      # activate this before ROS 2
source /opt/booster/BoosterRos2Interface/install/setup.bash
cd <your folder>/booster_deploy
python scripts/deploy.py --task k1_juggle_pose_shift_in30      # 1. CoM shift only
python scripts/deploy.py --task k1_juggle_pose_low_in30_aim4   # 2. lift the foot slightly
python scripts/deploy.py --task k1_juggle_pose_in30_aim4       # 3. raise the thigh
```

Start from step 1, and move on only after the current step succeeds.
After launch, press `x` to enter CUSTOM mode and move to the standing pose, then press `r` to start the motion. Press Ctrl+C to stop.

- When the program ends by Ctrl+C or an error, the robot switches to prepare mode, which holds a standing pose.
- When it stops because the tilt exceeded 25°, the robot switches to damping mode and **the joints go limp**.

## Assumptions and limitations

- It only handles a flat floor and a motion that lowers the lifted foot straight back down to where it was. Steps and walking are not covered.
- Segments switch on time alone. Foot load and touchdown are not checked with sensors.
