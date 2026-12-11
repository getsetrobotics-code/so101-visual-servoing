# cuMotion mode: GPU motion planning for the SO-101 (two cameras)

Pick-and-place for the **SO-101 follower** where the gross motion is planned by **NVIDIA cuMotion**
and the last centimetres are servoed by the project's existing **PBVS + placo** controller.

Two cameras feed it:

* **Overhead Intel F450** — the monocular metric point cloud detects the cube and the orange tray.
  They become cuboid **obstacles and task targets** in the cuMotion world.
* **Wrist Ausha camera** — closes the loop over the cube and the tray with the image Jacobian
  learned by `autonomous --setup`, so the grasp and the drop are centred even when the overhead
  estimate is a few millimetres off.

![the planned cycle](media/cycle.png)

## Where cuMotion is used, and why

| segment | planner | why |
|---|---|---|
| search → pre-grasp | **cuMotion** | a collision-free approach around the table, the cube and the tray; the straight-line servo cannot go around them |
| pre-grasp → grasp | wrist PBVS + placo IK | the gripper must *enclose* the cube, so the last centimetres are object-relative visual servo |
| grasp → lift | **cuMotion** | a vertical escape that respects the joint limits and the table, with the cube obstacle removed |
| lift → above tray | **cuMotion** | a long transfer that avoids the tray rim and the table; free tool orientation when top-down is out of reach this far out |
| above tray → drop | PBVS + placo IK | the cube has to enter the tray; the wrist camera centres it |
| release → search | **cuMotion** (joint target) | a collision-free retreat; falls back to the slow joint move if the plan fails |

**Why not plan everything?** cuMotion is good at exactly what the servo is not: a globally
collision-free, jerk-limited path for the whole arm. It has no model of the object being picked
up (the cube must stop being an obstacle the moment the jaws close) and no object-relative visual
feedback, and the 5-DOF SO-101 can hold a straight-down tool only in a small part of its
workspace. The grasp and the place need all three of those, so they stay with PBVS/placo. Every
move that must *avoid* something is cuMotion.

![who plans what](media/pipeline.png)

## How it works

### 1. The world model (`scene.py`)

* The **table** is a cuboid under the calibrated table plane (`autonomous/state/table.yaml`).
* The **cube** and the **tray** come from the overhead point cloud as oriented boxes with the
  detected cube size and the tray rim height, inflated by `cumotion.object_pad_m` (2 mm).
* The **robot** is the SO-101 XRDF: 307 collision spheres fitted to the real collision meshes
  (`generate_collision_spheres`, 8 mm max overshoot), c-space order and the joint/velocity/jerk
  limits.  Self-collision is deliberately off, because the approximate spheres flag the folded
  home pose; joint limits plus the existing safety layer cover that risk.
* Obstacles are enabled and disabled per state: the cube is an obstacle until the wrist align,
  the tray stays an obstacle during the transfer, and the arm itself is never re-added.

### 2. Planning (`planner.py`)

cuMotion's `TrajectoryOptimizer` gets the world, the robot description, the tool frame
(`gripper_frame_link`) and the start joint position, and returns an optimal-time trajectory with
velocity, acceleration and jerk limits:

* `plan_pose` for the pre-grasp, lift and transfer; the transfer is retried with a **free tool
  orientation** when the top-down pose is out of reach over the tray.
* `plan_joint` for the retreat home.
* Before starting a plan the arm must still be within `max_start_error_deg` of the planned start;
  while playing it back, a tracking error above `max_tracking_error_deg` stops and holds.
* Plans are computed in 120-190 ms on the GPU for segments of 0.5-2.8 s.

### 3. Execution (`planner.py` + `pbvs/safety.py`)

The trajectory is sampled at 30 Hz, converted from cuMotion's radians to the project's degrees and
played through the existing safety filter: joint limits, per-tick speed and acceleration, load /
temperature / voltage watch and the e-stop.  `trajectory_time_scale: 1.15` slows the plan slightly
so the Feetech bus can follow it.  A failed plan while a cube is held **stops and holds** instead
of folding the arm away.

### 4. The two cameras

![cameras](media/layout.png)

The overhead cloud is also the metric source for the table and the objects (the `--setup`
homography); the wrist camera is used at the pre-grasp and the pre-place, where the overhead view
is either too coarse or blocked by the arm.  If a camera is moved, re-run `autonomous --setup`;
cuMotion needs no extra calibration.

## The cycle as a state machine

![state machine](media/state_machine.png)

States alternate between planned moves and servoed ones.  `WATCH` locks the cube after four stable
overhead detections, `RETREAT` folds the arm away, and the loop repeats for the next cube.

## Timing

![timing](media/timeline.png)

Approximate wall time for one cycle; the plan times are the GPU times printed by `--check` and by
the run.

## Video

The animation follows the same planned cycle: blue is a cuMotion plan, orange is a PBVS-servoed
segment, the dark trail is the TCP path travelled so far.

![cycle animation](media/cycle.gif)

A higher-quality version is in [`media/cycle.mp4`](media/cycle.mp4).  Both are generated from a
real plan by `tools/make_media.py` (below); they are illustrations, not a camera recording.

## Requirements

* Ubuntu 22.04/24.04 on x86_64, NVIDIA GPU (Turing or later), driver for CUDA 12.6.
* cuMotion **1.1.0**, CUDA 12.6 build, Python 3.10-3.14.  The wheel is not on PyPI; the helper
  downloads the official release once and installs it.
* The `lerobot` conda env with the project's requirements, and one `autonomous --setup` run
  (cameras, table, jaw mask, wrist Jacobian).  **No extra calibration** for cuMotion.

```bash
conda activate lerobot
bash tools/install_cumotion.sh ~/miniconda3/envs/lerobot/bin/python
python cumotion_mode/run.py --check
```

`--check` needs no arm and no cameras: it loads the real SO-101 model, builds a synthetic
cube/tray world, plans the whole sequence and prints plan times, target errors, world-collision
counts and the PBVS reachability of the place poses.

If the cameras were moved, re-run the existing setup first:

```bash
python autonomous/run.py --setup
```

## Run

```bash
python cumotion_mode/run.py --watch   # both cameras + detections, the arm does not move
python cumotion_mode/run.py --run     # pick the cube and put it in the tray, repeat
python cumotion_mode/run.py --run --no-gui
```

E-STOP: **SPACE**, **ESC** or **q** in the terminal or the image window.  The arm holds; then
`h` = slow safe-home (releases a held cube) and exit, `c` = continue the interrupted step (a
held cube is not folded away), `x` = exit with torque on.  Ctrl-C holds first.  Only one program
may use the arm/cameras at a time (the project lock file).

## Grasp and place accuracy

Grasp and place are servoed, so their accuracy is set by the PBVS gates, not by cuMotion.  The
wrist align hovers at `auto.hover_above_m`, the exact height the wrist target pixel was taught at
during `--setup`: the wrist camera is angled, so aligning at a different height shifts the cube in
the image and the servo parks the TCP a few millimetres off (this was a real pick miss; do not
change that height without re-running `--setup`).

`cumotion.fine` tightens the inherited gates for this mode:

| gate | autonomous default | cuMotion mode |
|---|---|---|
| wrist centring | 8 px / 4 deg | 5 px / 2 deg |
| descent before closing | 4 mm | 1.5 mm, 0.5 s settle |
| pre-place / place | 8 mm | 2 mm, 0.5 s settle |
| tray target | one cloud frame | median of 5 frames, rejects a >30 mm jump |

Any residual *bias* is trimmed in the tool frame by `cumotion.calibration`: `grasp_offset_m` is
applied to the descent/lift, `place_offset_m` to the pre-place/drop.  x runs along the jaws'
closing axis, y across it.  After every place the mode prints where the overhead cloud saw the
cube land relative to the tray centre and the trim that would cancel it, e.g.

```
[place] landed [0.2311 0.0202] m, tray [0.2363 0.0172] m: error [-5.2  3. ] mm, trim [-5.2 3.0] mm (tool x/y)
```

Put that trim into `place_offset_m` (and `grasp_offset_m` if the pick is off the same way) and
rerun; the printout confirms it.  Keep the offsets small: a large value means the wrist target or
the overhead calibration, not a trim.  After these changes a hardware run placed the cube
correctly.

## Settings (`cumotion_mode/config.yaml`)

| symptom | setting |
|---|---|
| cube approached a little high/low | `auto.hover_above_m` (keep it equal to the `--setup` hover), `control.grasp_z_offset_m` |
| place too high / hits the tray | `control.place_clear_m`, `perception.drop_height_m` |
| transfer plan fails (tray far out) | `cumotion.tasks.transit_tcp_above_table_m` (lower it) |
| robot lags the plan | `cumotion.trajectory_time_scale` (1.3-1.6) |
| plan touches a detected object | `cumotion.object_pad_m` |
| overhead misses the cube | `perception.object_score_min`, `objects.object_text_queries` |
| wrist alignment oscillates | `auto.align_gain` 0.6 → 0.4 |
| tray not found | `perception.tray_score_min`, `pointcloud.tray_hsv_*` |
| gripper closes a little beside the cube | `cumotion.fine.align_tol_px`, `cumotion.fine.descend_tol_m` |
| cube lands a few mm off the tray centre | `cumotion.fine.place_tol_m`, `cumotion.calibration.place_offset_m` |

The overhead detector is the point-cloud mode (`pointcloud/config.yaml`); the wrist geometry is
from `autonomous --setup`.

## Files

| file | role |
|---|---|
| `run.py` | CLI (`--check`, `--watch`, `--run`) and the state machine |
| `perception.py` | adapter around the overhead cloud and the wrist camera |
| `scene.py` | cuMotion world: table, cube, tray, enable/disable per state |
| `planner.py` | planning and time-scaled execution through the safety layer |
| `robot.py` | calibrated URDF, XRDF, degrees/radians, FK |
| `so101.xrdf` | collision spheres for the SO-101 (307 spheres) |
| `config.yaml` | limits, time scale, task heights, accuracy gates, trims |
| `tools/make_xrdf.py` | regenerate the XRDF from the collision meshes |
| `tools/make_media.py` | regenerate the images and the video in `media/` |
| `media/` | README images and the cycle animation |

## Regenerating the media

The images and the animation are produced from a real cuMotion plan for the same table, cube and
tray geometry (no arm, no cameras):

```bash
python cumotion_mode/tools/make_media.py            # everything (about a minute)
python cumotion_mode/tools/make_media.py --no-video # just the five PNGs
```

It also validates its simplified URDF forward kinematics against cuMotion's (`< 2 mm`), so the
drawing follows the same arm model as the planner.

## Robot model

* `cumotion_mode/so101.xrdf` - collision spheres fitted to the real SO-ARM100 collision meshes
  with cuMotion's `generate_collision_spheres` (max overshoot 8 mm), c-space order, acceleration
  and jerk limits, tool frame `gripper_frame_link`.
* `config/so101_cumotion.urdf` - generated at start-up from `robot.urdf`: meshes stripped, joint
  limits intersected with the LeRobot calibration (`cumotion.calibration_id`) minus the joint
  margin, velocity limited to `joint_velocity_dps`.
* The jaw link is not part of the collision model (it moves with the opening) and **self-collision
  is not enabled**: the approximate spheres flag the folded home pose, while joint limits + the
  existing safety layer cover the real self-collision risk.  World collisions (table, cube, tray)
  are fully checked.

Regenerate the XRDF only if the URDF or the arm geometry changes:

```bash
python cumotion_mode/tools/make_xrdf.py \
  --urdf ~/Downloads/so101_vs/assets/so101_new_calib.urdf \
  --mesh-dir /tmp/so101_meshes --fetch
```

The meshes are not committed; `--fetch` downloads the missing STLs from
`TheRobotStudio/SO-ARM100`.

## Known limits

* The SO-101 is 5-DOF and can hold a straight-down tool only up to TCP z ≈ 0.08 m.  The far side
  of a tall tray may be out of reach in a *top-down* pose; the transfer is then planned with a
  free tool orientation and the PBVS pre-place turns the tool down.  If the pre-place itself is
  unreachable, lower `control.place_clear_m`.
* The held cube is not a collision obstacle during transport (it moves with the gripper), and the
  wrist-camera body is not in the sphere model.  Keep the tray transfer height conservative and
  keep the existing workspace box.
* cuMotion shares the 6 GB GPU with OWLv2 + Depth Anything V2.  If the point-cloud detector
  cannot allocate, stop other GPU programs or use a smaller detector via `perception.owlv2_model`.
* This mode assumes the overhead RGB point cloud is the metric source; it is not a RealSense
  depth fusion pipeline.
