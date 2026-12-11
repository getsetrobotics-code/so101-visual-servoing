# so101_pbvs — marker-free closed-loop PBVS pick-and-place on a real SO-101

One fixed camera above the table (eye-to-hand). No AprilTags or ArUco markers on the table, and no simulation in the
loop. The camera finds the cube and the tray; the cube pose comes from rays intersected with the table
plane plus a CAD silhouette fit. A 30 Hz position-based visual-servoing loop then drives the 5-DoF arm for
a top-down grasp (yaw from wrist roll) and places the cube in the tray.

Python = the `lerobot` conda env (LeRobot 0.5.1, placo, transformers 5.3).

```
conda activate lerobot
cd ~/so101_pbvs
```

## What is where

| file | what |
|---|---|
| `config/config.yaml` | every setting; `MEASURE` marks values you measure by hand |
| `calibrate_intrinsics.py` | checkerboard UI → `config/intrinsics.yaml` |
| `calibrate_extrinsics.py` | arm moved by hand (torque off), SPACE + click → `config/extrinsics.yaml` (`T_base_cam`) |
| `calibrate_table.py` | touch the table with the TCP → `config/table.yaml` (`table_z`, tilt) |
| `main.py` | `--calibrate`, `--dry-run`, `--hover`, `--run [--record repo/name] [--repeat]` |
| `pbvs/perception.py` | OWLv2 (text, optional image-guided) + SAM2/GrabCut, colour fallback, CAD silhouette pose, optional depth ICP, Kalman/EMA, occlusion freeze, tray |
| `pbvs/controller.py` | PBVS law + state machine + CSV log + LeRobotDataset recorder |
| `pbvs/safety.py` | workspace box, joint limits, joint speed/accel limits, load/temperature/voltage watch, keyboard e-stop, safe-home |
| `pbvs/kinematics.py` | FK/IK through LeRobot `RobotKinematics` (placo) on `so101_new_calib.urdf` |
| `tools/read_joints.py` | **read-only** live joints / TCP / gripper current (for measuring poses and gripper values) |
| `tools/hsv_picker.py`, `tools/capture_reference.py`, `tools/make_cube_stl.py` | colour ranges, `assets/cube.jpg`, `assets/cube.stl` |
| `tools/selftest.py`, `tools/statemachine_test.py` | hardware-free checks (IK, pose fit, state machine with a stand-in arm) |

## Facts checked on 2 Dec 2026 (read-only)

* The follower is on `/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00`. Its LeRobot calibration id is
  `my_follower`, and the servos hold exactly that calibration (checked again at every start; on a mismatch nothing
  starts and nothing is written). At rest it sits at about `[-3.4, -104.5, 97.6, 82.8, -1.0]`, gripper 0.5.
* The camera is the Intel **F450**: MJPG 1280×704 at 15 fps, colour only. The RealSense SDK can't see it, so
  `--use-depth` needs a different camera (a D4xx).
* **Top-down reach**: with this URDF, `wrist_flex` is limited to about ±95°. So the gripper can point straight
  down only up to TCP z ≈ 0.08 m above `base_link`. The grasp and the pre-grasp (4 cm above the cube) are strictly
  top-down. Lift, transit, place and retreat may tilt the gripper (`control.max_tilt_deg`).
* OWLv2 base (fp16) finds the cube with "a small orange cube" (score 0.46) in about 250 ms. SAM2 small masks it
  in about 185 ms. GPU memory is about 1 GB. Per-frame tracking (colour histogram + silhouette fit) takes
  about 15 ms. Image-guided OWLv2 with a 50 px cube crop fired on the wall and floor, so it is **off** by default.

## Values you must measure by hand

| # | key (config.yaml) | how |
|---|---|---|
| 1 | `calibration.board_cols/rows/square_mm` | count **inner** corners (where 4 squares meet), long × short side; measure one printed square with calipers (default 9×6, 25 mm = `~/Downloads/so101_vs/assets/checkerboard_9x6_25mm.pdf`, printed at 100 %) |
| 2 | `objects.object_mesh` | the object's STL (now `~/Downloads/cube_25mm.stl`); +z must be up as it rests on the table. Units are detected (`auto`). Everything else about the object comes from it - see "Other objects" |
| 3 | `objects.tray_height_m` | rim height of the tray above the table |
| 4 | `robot.tcp_offset_m` | correction of `gripper_frame_link` (= fixed jaw's inner face at the jaw tips) in the tool frame. Start at 0, correct it from the hover test (step 7) |
| 5 | `robot.gripper_max_width_m` | ruler between the jaw faces with the gripper at `gripper_open` |
| 6 | `robot.gripper_open`, `gripper_empty_below` | torque off, `python tools/read_joints.py`: jaws open wide enough for your widest object → `gripper_open`; jaws fully shut → `gripper_empty_below` = that reading + 5 |
| 7 | `robot.home_q_deg`, `search_q_deg` | `tools/read_joints.py` with the arm in a safe folded pose / a pose that does not hide the table from the camera |
| 8 | `safety.x_range`, `y_range` | the TCP box over your table, in the base frame (x forward from the arm, y left). The dry-run draws it as a grid; keep it on the table and away from the arm's base |
| 9 | `safety.gripper_current_limit_ma` | start at 300 mA; after the first grasps read `grip_I` in `tools/read_joints.py` output / logs and set ~1.5× the holding value |
| 10 | camera position | tape-measure the camera from the arm base; compare with what `calibrate_extrinsics.py` prints |
| 11 | `perception.object_hsv_lo/hi` | colour fallback only: `python tools/hsv_picker.py`, click the object |
| 12 | `objects.object_text_queries` | words that describe the object (default "a small orange cube"); the tray is "a black box" |

## Other objects (CAD-driven grasp)

Point `objects.object_mesh` at the new STL and change `objects.object_text_queries` (and the HSV fallback if you
use it). From the CAD, `pbvs/objectmodel.py` computes:
* **height**: the pose is solved on the plane at the object's top, and gives the pre-grasp, lift and place heights
* **footprint** (minimum-area rectangle): the jaws close across the **narrow side**
* **yaw symmetry**: 90° for a square footprint, otherwise 180° (override with `object_symmetry_deg`)
* **grasp height**: the TCP goes `grasp_height_frac` (0.5) of the height below the top, but never deeper than `max_grasp_depth_m`
* **fits?**: narrow side + `gripper_clearance_m` must be ≤ `gripper_max_width_m`, otherwise the plan is refused
* **jaw geometry**: on the SO-101 the moving jaw swings open along tool −x and closes onto the fixed jaw at
  `gripper_frame_link`. So the TCP is placed half the object width from the centre, toward the fixed-jaw side,
  and the fixed jaw just touches one face (`robot.fixed_jaw_at_tcp`)
* the silhouette fit uses the CAD's convex hull, so the pose works for any roughly convex object that rests on the table.
  The STL's +z must be "up" as the object rests.

`python main.py --dry-run` prints the object's size, grasp width and symmetry at start-up, and `WON'T GRASP: …` if
it is too wide. `python tools/selftest.py` checks the pose fit for the current STL.

## First run, step by step

The arm only moves in steps 6–8, and only after you type `go`. Keep a hand on the 12 V supply switch.
**E-stop** = SPACE, ESC or `q` (terminal or image window). The arm then **holds** where it is: `h` = safe-home,
`c` = continue (searches again), `x` = exit with torque still on. Ctrl-C = hold, then safe-home.

0. **Mount the camera** rigidly, looking down at the table (more top-down = better yaw and fewer occlusions).
   The whole tray, the cube area and the gripper must be in view. From the moment you calibrate it, the camera
   must not move; if it moves, redo step 2.
1. **Intrinsics**: `python calibrate_intrinsics.py`. Take 15–25 views: the board across the whole image,
   tilted 30–45° in every direction, and also flat on the table. `c` calibrates. Aim for RMS < 0.5 px (more than 1 px
   means recapture).
2. **Extrinsics**: `python calibrate_extrinsics.py`. Type `off` to make the arm limp, holding it. Close the
   gripper by hand so the jaw tips meet: that meeting point is `gripper_frame_link`, the point you click. For ≥ 8
   points (12–16 is better): put the closed jaw tips somewhere in view, hold still, SPACE, click the tip point. Use ≥ 2 heights
   (about 2 cm and about 10 cm over the table) and spread the points over the whole workspace. `s` solves and saves. It
   shows re-projected FK points and warns above 3 px. Check that the printed camera position matches your tape measure.
3. **Table**: `python calibrate_table.py`. Touch the table with the TCP at ≥ 4 spots. Tilt should be < 1°.
   (`python main.py --calibrate` runs 1 → 2 → 3 in that order.)
4. **Measure** items 3–9 above (the STL is already set).
5. **Dry run**: `python main.py --dry-run`. Nothing is written to the servos. Check:
   * yellow CAD outline sits on the cube, axes along its edges, `lost 0`
   * magenta tray box is on the **tray**, not on the black arm (the arm mask needs the extrinsics; if it still
     picks the arm, change `tray_text_queries` or tell me)
   * move the arm by hand (torque off): the white `tcp` marker follows the real jaw tips everywhere
   * `IK pregrasp/grasp/preplace: OK` for cube positions all over the table
6. **Hover test** (first motion): `python main.py --hover`. It goes to the search pose; you place the cube, and the
   open gripper servos to 1 cm above it, with the **fixed jaw's inner face lined up with one cube face**. Measure the
   gap under the jaw tips and how far the fixed jaw's face is from the cube face. Do this at 5 spots.
7. **Fix offsets** from the hover numbers. A constant gap error goes into `tcp_offset_m[2]` (tool z points down: real
   gap larger than 10 mm by d → subtract d from `tcp_offset_m[2]`, smaller → add it). A constant fixed-jaw offset goes
   into `tcp_offset_m[0]` (tool x points from the moving jaw toward the fixed jaw). An offset that changes from spot to
   spot = extrinsics/FK (redo step 2 with more points and heights). Repeat step 6 until it passes.
8. **Run**: `python main.py --run`. Start with `control.v_max: 0.04`; raise it slowly after clean runs. Add
   `--record yourname/so101_pbvs_pick` to save LeRobotDataset episodes (only successful episodes are kept) and
   `--repeat` for several cubes.

## Validation checklist

- [ ] intrinsics RMS < 0.5 px, image coverage > 60 %
- [ ] extrinsics RMS < 3 px with ≥ 12 points at ≥ 2 heights; printed camera position within ~2 cm of the tape
- [ ] table tilt < 1°, spread < 6 mm
- [ ] dry-run: cube outline on the cube at 5 positions incl. the workspace corners; tray box on the tray;
      `tcp` marker on the jaw tips while you move the arm by hand
- [ ] hover test at 5 spots (centre, 4 corners of the workspace): gap 10 ± 3 mm, fixed-jaw face within ± 3 mm of
      the cube face, jaws parallel to the cube faces
- [ ] e-stop test: start `--run`, press SPACE in the middle of a move → arm holds; `h` → slow safe-home
- [ ] gripper empty test: run with no cube under the gripper (cover it after planning) → "closed on nothing", retry
- [ ] 5 consecutive successful runs at `v_max 0.04` before raising speed

## How the controller works

`SEARCH → PRE_GRASP → DESCEND → GRASP → LIFT → PRE_PLACE → DESCEND_PLACE → RELEASE → RETREAT → DONE`
(on failure: open, rise, `SEARCH` again; after `control.max_retries`: safe-home)

* Every tick (30 Hz): measured joints → FK → TCP pose; `e = p − p*`; `v = −λ e` with speed and acceleration
  clamps; the commanded TCP integrates `v`, so the loop removes servo sag under gravity, with anti-windup
  (`windup_m`). Yaw works the same way. IK is top-down with yaw = wrist roll; tilt is allowed per state. Then joint
  limits (calibrated ranges ∩ URDF, minus `joint_margin_deg`) and joint speed/accel limits are applied, and
  `Goal_Position` is sent.
* The cube target updates live during `PRE_GRASP`. During the descent the cube is occluded and its pose is frozen.
  The hybrid image-space correction near the grasp needs a coloured sticker on the gripper (`gripper_marker.enabled`);
  without one (your setup) it is off and the grasp relies on the calibration plus the hover-test offsets.
* Grasp check: the gripper position after closing (`gripper_empty_below`); the gripper current stops the squeeze; and the
  camera must no longer see the cube at the grasp spot once the gripper has moved away.
* Before torque comes on, `Goal_Position` is set to the present position, so the arm never jumps to a stale goal.
  `Torque_Limit` is lowered for the run (RAM, restored on exit). On exit you're asked whether to release torque.
* Logs: `logs/run_*.csv` (state, joints, commands, TCP, target, errors, cube/tray pose, IK residual, tilt,
  perception time, hybrid correction).

## Known limits

* RGB-only: the object's height comes from `table_z` + its CAD height. An object lying on something else will be wrong.
* With a very oblique camera, the cube's silhouette depends weakly on yaw (synthetic test: mean 1.7°, worst 10°).
  For a cube that's harmless (the jaws square it up), and a more overhead camera helps.
* The F450 is a face-login camera with its own auto-exposure; if the image pumps, fix the lighting.
