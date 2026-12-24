# How the Single-Leg Stance Works

[日本語](HOW_IT_WORKS.md) | English

For how to run it, see [README.en.md](README.en.md). This page covers the ideas behind it and what was changed after falls on the real robot.

## 1. Approach

Keep the center of mass (CoM) over the support foot and move slowly (quasi-static motion). There are only three parts.

1. **Solve on a PC beforehand**: use the MuJoCo model to find joint angles that put the CoM over the support foot, and save them to YAML.
2. **Play back on the robot**: interpolate smoothly between the saved poses to get target joint angles.
3. **Correct errors with the ankle**: only while on one leg, move the support ankle based on the IMU tilt.

With part 2 alone, there were conditions in simulation where the robot fell when the model's CoM was off by just a few centimeters. That is why part 3 is there.
Reinforcement learning was not used because the priorities were getting to real-robot tests in a short time and being able to trace the cause of failures easily.

## 2. Solving for the poses (`k1pose/pose_solver.py`)

```
Given      : thigh, knee, and foot angles of the lifted leg; arm and head angles; support knee (0.35 rad)
Solved for : hip pitch, hip roll, ankle pitch, and ankle roll of the support leg
Conditions : the whole-body CoM is directly above the chosen point on the support sole
             the trunk has the desired tilt
→ least squares (scipy least_squares), bounded by the joint limits
```

For the foot-lifting pose (clear), the position of the lifted foot is added as a condition, so that it ends up 3 cm directly above its original position.

## 3. Motion sequence

| Segment | Duration | What happens | Ankle correction |
|---|---|---|---|
| ready | 2.0 s | Bend the knees and spread the arms | Off |
| shift | 2.5 s | Shift the CoM toward the right foot with both feet on the ground | Off |
| clear | 1.5 s | Lift the left foot 3 cm straight up | Ramps from 0 to 1 |
| lift | 2.0 s | Raise the thigh (split into 3 stages) | On |
| hold | 5.0 s | Hold the pose | On |
| lower, reclear | 2.0 s | Reverse the lift, bringing the left foot back directly above its original position | On |
| touchdown | 1.5 s | Lower the foot straight down | Ramps from 1 to 0 |
| settle | 1.0 s | Stay still in the landing pose | Off |
| unshift | 4.0 s | Bring the CoM back to the center | Off |
| stand | 2.0 s | Return to the standing pose | Off |

- **Lift the foot straight up and lower it straight down.** At first, shift was connected directly to the raised-thigh pose. In simulation the foot scraped the floor, landed out of place, and the robot fell on the way back.
- **Raise the thigh in 3 stages and rebalance the CoM at each stage.** Even if the start and end poses are balanced, the poses in between are not necessarily balanced.
- **Do not correct with the ankle while both feet are on the ground.** Moving only one ankle does not rotate the body. It just makes the two legs push against each other.

## 4. Ankle correction (`k1pose/balance.py`)

```
error      = trunk tilt − tilt at the start of the motion − desired tilt for the pose
correction = 1.0 × error + 0.05 × angular velocity        # for roll and pitch separately
clip correction to ±0.08 rad
target angle of support ankle += segment weight × correction
clip target angle of ankle roll to ±0.31 rad
```

- With the sole flat on the floor, increasing the ankle angle rotates the body in the opposite direction. So moving the ankle with the same sign as the tilt brings the body back.
- Tilt is computed in the trunk frame. In the world frame, front-back and left-right would swap depending on which way the robot is facing.

## 5. Changes made after falls on the real robot

The robot fell in reality even when it could stand in simulation. Here is what happened and what was changed.

| What happened on the real robot | What was changed |
|---|---|
| It fell toward the lifted-leg side the moment the foot left the ground. The ankle roll would not move past −0.317 rad | Moved the CoM during single-leg support to the center of the support foot. Solved the poses with the trunk leaning 0.10 rad toward the support leg, which reduced the demand on the ankle |
| It fell while returning to standing on both legs | Added a 1.0 s pause after touchdown, and extended the time for bringing the CoM back from 2.5 s to 4.0 s |
| It fell toward the support-leg side when it was about to lift the foot | Reduced the excessive CoM shift while both feet are on the ground. It now stops 30 mm short of the support foot center instead of 15 mm (`in30` in the task name) |
| It fell toward the support-leg side as the thigh reached the top | Lowered the tilt that the ankle correction aims for from 5.7° to 4.0°, leaving room to push back on overshoot (`aim4` in the task name) |

`k1_juggle_pose_in30_aim4`, which includes all of these changes, completed 5 out of 5 runs unassisted on 2026-12-21.
The causes are inferred from logs and simulation and are not confirmed.

Pausing after touchdown and bringing the CoM back slowly were inspired by another student's code that made a K1 stand on one leg. None of that code is used here.

## 6. Making your own motion

If you change the thigh angle or similar values, rebalance the CoM with `solve_keyframes.py`. The YAML for this configuration can be generated with the following commands.

```bash
python solve_keyframes.py --mjcf ../booster_assets/robots/K1/K1_22dof.xml --shift-com-inward 0.03 --out my_pose.yaml
python sim_check.py --booster-deploy ../booster_deploy --keyframes my_pose.yaml --balance-roll-cap 0.07
```

Once it passes in simulation, try it on the real robot in this order: CoM shift only, lifting the foot slightly, then raising the thigh.

If you want to use this for stair motions:

- **Likely reusable**: the method of solving poses by balancing the CoM, and the ankle correction during single-leg support.
- **Not usable as is**: the CoM shift gives the left and right legs the same angles, which assumes both feet are flat on a floor of the same height. With a foot on a step, the left and right heights differ, so the poses for both feet on the ground must be solved again. For touchdown, the only motion available is lowering the foot straight down to its original position.
- Touchdown is not checked with sensors, and the motion moves on by time. If the step height is off, the timing will no longer match.
