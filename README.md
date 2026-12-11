# SO-101 visual servoing: marker-free pick-and-place

Closed-loop vision-guided pick-and-place for the **SO-101 follower arm** (LeRobot), on real hardware.
The robot finds a cube on the table, picks it up and puts it in a tray. If the cube is moved while
it is working, the robot follows it. No markers, no checkerboard, no simulation in the loop.

* **Top camera:** an Intel F450 used as a plain RGB camera, looking at the table from the side.
* **Wrist camera:** an Ausha USB webcam on the gripper.
* **Objects:** a 25 mm cube (any object with an STL file) and an orange tray.
* **Arm:** SO-101 follower driven through LeRobot 0.5.1 (Feetech STS3215 servos).
* **GPU:** a 6 GB laptop GPU (RTX 4050) is enough.

## Real robot demos

| Autonomous two-camera servoing | Point cloud mode |
|:---:|:---:|
| <img src="autonomous/media/autonomous_demo.gif" alt="SO-101 autonomous mode: the cube is moved by hand and the arm follows it, picks it and places it in the tray" width="260"> | <img src="pointcloud/media/pointcloud_demo.gif" alt="SO-101 point cloud mode: pick and place, ending on the live camera and point cloud view" width="260"> |
| The cube is moved by hand while the arm works; the arm follows it, picks it and drops it in the tray. 4× speed. [Full video (72 s)](autonomous/media/autonomous_demo.mp4) | Pick-and-place from the RGB point cloud; the end shows the live camera and bird's-eye cloud view. 2.5× speed. [Full video (32 s)](pointcloud/media/pointcloud_demo.mp4) |

<sub>Real hardware, recorded on a phone; the videos have no audio.</sub>

## Contents

- [Real robot demos](#real-robot-demos)
- [Four modes](#four-modes)
- [How it works](#how-it-works)
- [Install](#install)
- [Quick start](#quick-start)
- [Mode 1: Point cloud (recommended)](#mode-1-point-cloud-recommended)
- [Mode 2: Autonomous two-camera servoing](#mode-2-autonomous-two-camera-servoing)
- [Mode 3: cuMotion GPU motion planning](#mode-3-cumotion-gpu-motion-planning)
- [Mode 4: Classic calibrated PBVS](#mode-4-classic-calibrated-pbvs)
- [Tools](#tools)
- [All commands at a glance](#all-commands-at-a-glance)
- [Safety built in](#safety-built-in)
- [Repository layout](#repository-layout)
- [Known limits](#known-limits)
- [Author](#author)
- [License](#license)

## Four modes

| folder | mode | camera setup | calibration |
|---|---|---|---|
| [`pointcloud/`](pointcloud/README.md) | **Point cloud** (recommended): metric point cloud from the RGB top camera (monocular depth), arm-aware detection, grasp from the cloud | top + wrist | automatic (`autonomous --setup`) |
| [`autonomous/`](autonomous/README.md) | **Autonomous two-camera servoing**: OWLv2 on the top camera, image-based servoing on the wrist camera | top + wrist | automatic: the robot learns it using the cube |
| [`cumotion_mode/`](cumotion_mode/README.md) | **cuMotion**: NVIDIA cuMotion plans the collision-free gross motion, PBVS servos the grasp and the place | top + wrist | automatic (`autonomous --setup`), nothing extra |
| [`pbvs/`, `main.py`](docs/manual_pbvs.md) | **Classic PBVS**: one calibrated camera, CAD-silhouette pose, position-based visual servoing | top only | manual: checkerboard, hand-eye, table |

The point-cloud and cuMotion modes build on the autonomous one. All modes share the controller, the
safety layer and the kinematics in `pbvs/`.

## How it works

```
           top camera (F450, RGB)                          wrist camera (Ausha)
 OWLv2 + monocular depth -> metric point cloud        dark-blob detection of the cube
   - finds the cube and the orange tray                 - servos the cube to the pixel where it
   - removes the robot's own points (FK capsules)         sits exactly between the jaws
   - cube pose: CAD fitted to the cloud (ICP)           - squares the jaws to the cube (wrist roll)
   - keeps watching: notices when the cube moves
                     \                                  /
                      PBVS controller (30 Hz, LeRobot + placo IK, top-down grasp)
   WATCH -> APPROACH -> ALIGN -> DESCEND -> GRASP -> LIFT -> TRANSPORT -> PLACE -> back to WATCH
```

<p align="center">
  <img src="cumotion_mode/media/layout.png" alt="Camera layout: overhead F450 and wrist Ausha camera around the SO-101, cube and tray" width="520">
</p>
<p align="center"><sub>Camera layout: the overhead F450 sees the table, the cube and the tray; the wrist camera does the final centimetre.</sub></p>

**What `--setup` learns by itself** (about 5 minutes, you only hand over the cube once):
1. The table height. The closed jaw tips touch the table at several spots, and contact is detected
   from the servo lag.
2. The jaw mask of the wrist camera.
3. The robot then places the cube itself at about 8 spots. At each spot it learns where the wrist
   camera sees the cube when it sits exactly between the jaws (plus an image Jacobian from small
   probe moves) and where the top camera sees it (a homography from top-camera pixels to table x, y).

**Point cloud from an RGB camera:** Depth Anything V2 gives relative depth. The table plane and the camera
pose are known from setup, so the depth is rescaled to metres on every frame. In tests the table came
out flat to 1.4 mm and the 25 mm cube measured 26.6 mm.

## Install

```bash
conda activate lerobot          # LeRobot 0.5.1 with the feetech + kinematics (placo) extras
pip install -r requirements.txt
```

`requirements.txt` (on top of `lerobot[feetech,kinematics]`):

```
numpy>=2.0
opencv-python>=4.10
scipy>=1.13
pyyaml>=6.0
torch>=2.5
transformers>=5.3        # OWLv2, SAM2, Depth Anything V2
placo>=0.9               # used by lerobot.model.kinematics
```

The models download from Hugging Face on first use: OWLv2 base, SAM2.1 small (classic mode only) and
Depth Anything V2 small. The cuMotion mode also needs NVIDIA cuMotion 1.1.0, installed with `bash tools/install_cumotion.sh` (see [Mode 3](#mode-3-cumotion-gpu-motion-planning)).

## Quick start

1. Calibrate the follower with LeRobot:
   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=<your port> --robot.id=follower2
   ```
2. Set the follower port and calibration id, the camera devices and the object STL in
   `autonomous/config.yaml`.
3. Run setup once, and again whenever a camera moves. The table must be empty:
   ```bash
   python autonomous/run.py --setup
   ```
4. Check what the robot sees (the arm does not move):
   ```bash
   python pointcloud/run.py --watch      # s = save a .ply of the point cloud
   ```
5. Run:
   ```bash
   python pointcloud/run.py --run        # or: python autonomous/run.py --run
   ```

**E-stop:** SPACE, ESC or `q` in the terminal or the window. The arm **holds** in place; then `h` = slow home
(releases a held cube), `c` = continue, `x` = exit. Ctrl-C = hold, then home.

---

## Mode 1: Point cloud (recommended)

The autonomous pick-and-place, but the top camera's detections come from a metric point cloud built from
the single RGB image of the F450. Details: [`pointcloud/README.md`](pointcloud/README.md).

<p align="center"><img src="pointcloud/media/pointcloud_demo.gif" alt="Point cloud mode on the real SO-101" width="240"></p>
<p align="center"><sub>Point cloud mode on the real arm (2.5×). <a href="pointcloud/media/pointcloud_demo.mp4">Full video</a>.</sub></p>

```bash
python pointcloud/run.py --watch    # camera | wrist | bird's-eye cloud (colour = height, grey = arm); s = save .ply
python pointcloud/run.py --run
python pointcloud/run.py --run --no-gui
```

How the cloud is made:
1. **Depth Anything V2 (small)** predicts relative inverse depth: about 40 ms per frame on an RTX 4050.
2. **Camera pose:** `cv2.solvePnP` on the cube spots from `autonomous --setup` plus the F450 lens
   calibration (`config/intrinsics.yaml`).
3. **Metric scale:** a robust fit `1/depth = a*disp + b` over table pixels turns the network output into metres.
4. **Arm removal:** cloud points within 4.5 cm of the robot's links (from its joint angles) are dropped.
5. **Objects:** the cube is the blob whose footprint and height match the STL (pose from a planar ICP of the
   CAD surface); the tray is the orange blob, and its rim height sets the release height.
6. **Grasp from the cloud:** centre and yaw from the fit. The final centimetre is done by the wrist camera.

Settings: `pointcloud/config.yaml` (tray colour, arm radius, height bands, depth model).

## Mode 2: Autonomous two-camera servoing

OWLv2 on the top camera ("a small black cube", "an orange tray") plus image-based servoing on the wrist
camera. Nothing is measured by hand: `--setup` learns it all, using the cube.
Details: [`autonomous/README.md`](autonomous/README.md).

<p align="center"><img src="autonomous/media/autonomous_demo.gif" alt="Autonomous mode on the real SO-101, cube moved by hand" width="240"></p>
<p align="center"><sub>Autonomous mode on the real arm, cube moved by hand mid-task (4×). <a href="autonomous/media/autonomous_demo.mp4">Full video</a>.</sub></p>

```bash
conda activate lerobot
python autonomous/run.py --setup    # once, and again whenever a camera moves (~4 min)
python autonomous/run.py --watch    # optional: cameras + detections, arm does not move
python autonomous/run.py --run      # pick and place, keeps going; move the cube any time
python autonomous/run.py --run --config autonomous/config.yaml --no-gui
```

If you move the cube:
* while hovering or aligning, the wrist camera follows it; if it went further, the top camera sends the arm there
* during the descent, the top camera sees it elsewhere, so the arm goes back up and re-targets
* after a missed grasp the wrist camera re-aligns at once (after 4 misses the arm folds and watches again)

Tuning (`autonomous/config.yaml`):

| symptom | setting |
|---|---|
| grasp a little high / low | `control.grasp_z_offset_m` (- = lower; steps of 0.003) |
| wrist camera sees shadows as the cube | lower `wrist_camera.dark_threshold` (70 → 55) |
| top camera misses the cube / picks something else | `perception.object_score_min`, `objects.object_text_queries` |
| alignment oscillates | `auto.align_gain` 0.6 → 0.4 |
| too slow / too fast | `control.v_max` |

## Mode 3: cuMotion GPU motion planning

The gross motion is planned by **NVIDIA cuMotion** and the last centimetres are servoed by the
**PBVS + placo** controller. The overhead point cloud turns the cube and the tray into cuboid
obstacles in the cuMotion world; the wrist camera centres the grasp and the drop.
Details: [`cumotion_mode/README.md`](cumotion_mode/README.md).

<p align="center">
  <img src="cumotion_mode/media/cycle.gif" alt="One planned cuMotion cycle: blue segments are cuMotion plans, orange segments are PBVS-servoed" width="560">
</p>
<p align="center"><sub>One planned cycle. Blue = cuMotion plan, orange = PBVS-servoed segment, dark trail = TCP path.
Rendered from a real plan by <code>cumotion_mode/tools/make_media.py</code> (an illustration, not a camera recording).
Higher quality: <a href="cumotion_mode/media/cycle.mp4"><code>cycle.mp4</code></a>.</sub></p>

<p align="center">
  <img src="cumotion_mode/media/cycle.png" alt="The planned pick-and-place cycle" width="820">
</p>
<p align="center"><sub>The planned cycle.</sub></p>

<p align="center">
  <img src="cumotion_mode/media/pipeline.png" alt="Which segments cuMotion plans and which PBVS servos" width="820">
</p>
<p align="center"><sub>Who plans what: every move that must avoid something is cuMotion; the grasp and the place stay with PBVS.</sub></p>

| segment | planner | why |
|---|---|---|
| search → pre-grasp | **cuMotion** | a collision-free approach around the table, the cube and the tray |
| pre-grasp → grasp | wrist PBVS + placo IK | the gripper must *enclose* the cube |
| grasp → lift | **cuMotion** | a vertical escape that respects the joint limits and the table |
| lift → above tray | **cuMotion** | a long transfer that avoids the tray rim and the table |
| above tray → drop | PBVS + placo IK | the wrist camera centres the cube over the tray |
| release → search | **cuMotion** (joint target) | a collision-free retreat |

<p align="center">
  <img src="cumotion_mode/media/state_machine.png" alt="cuMotion mode state machine" width="820">
</p>
<p align="center"><sub>The cycle as a state machine: planned moves alternate with servoed ones.</sub></p>

<p align="center">
  <img src="cumotion_mode/media/timeline.png" alt="Approximate wall time of one cycle" width="760">
</p>
<p align="center"><sub>Approximate wall time for one cycle. Plans take 120-190 ms on the GPU for segments of 0.5-2.8 s.</sub></p>

Requirements: Ubuntu 22.04/24.04 on x86_64, an NVIDIA GPU (Turing or later) with a CUDA 12.6 driver,
cuMotion **1.1.0** (CUDA 12.6 build, Python 3.10-3.14), and one `autonomous --setup` run. No extra calibration.
cuMotion is not on PyPI: `tools/install_cumotion.sh` downloads the official release once
(cached in `~/.cache/so101-cumotion`) and installs the wheel. ROS / Isaac ROS is not needed.

```bash
conda activate lerobot
bash tools/install_cumotion.sh ~/miniconda3/envs/lerobot/bin/python   # once
python cumotion_mode/run.py --check            # no arm, no cameras: plans the whole sequence on a synthetic world
python cumotion_mode/run.py --watch            # both cameras + detections, the arm does not move
python cumotion_mode/run.py --run              # pick the cube and put it in the tray, repeat
python cumotion_mode/run.py --run --no-gui

# regenerate the README images and the animation from a real plan (no arm, no cameras)
python cumotion_mode/tools/make_media.py            # everything (about a minute)
python cumotion_mode/tools/make_media.py --no-video # just the five PNGs

# regenerate the collision spheres only if the URDF or the arm geometry changes
python cumotion_mode/tools/make_xrdf.py \
  --urdf ~/Downloads/so101_vs/assets/so101_new_calib.urdf \
  --mesh-dir /tmp/so101_meshes --fetch
```

Accuracy gates are tightened for this mode (`cumotion.fine`): wrist centring 5 px / 2°, descent 1.5 mm,
place 2 mm, tray target the median of 5 frames. After every place the mode prints the landing error and the
trim to put into `cumotion.calibration.place_offset_m`, for example:

```
[place] landed [0.2311 0.0202] m, tray [0.2363 0.0172] m: error [-5.2  3. ] mm, trim [-5.2 3.0] mm (tool x/y)
```

## Mode 4: Classic calibrated PBVS

One fixed camera above the table (eye-to-hand). The cube pose comes from rays intersected with the table
plane plus a CAD silhouette fit (OWLv2 + SAM2). A 30 Hz position-based visual-servoing loop drives the 5-DoF
arm for a top-down grasp. This mode needs manual calibration. Full guide: [`docs/manual_pbvs.md`](docs/manual_pbvs.md).

```bash
# calibration (checkerboard: assets/checkerboard_phone_7x5.png can be shown on a phone)
python calibrate_intrinsics.py --cols 7 --rows 5 --square-mm <measured>   # -> config/intrinsics.yaml
python calibrate_extrinsics.py            # arm moved by hand, SPACE + click  -> config/extrinsics.yaml
python calibrate_extrinsics.py --sticker  # auto-detect a colour sticker on the gripper instead of clicking
python calibrate_table.py                 # touch the table with the TCP      -> config/table.yaml
python main.py --calibrate                # all three in a row (or: intrinsics | extrinsics | table)

# run
python main.py --dry-run                  # perception + plan, the arm does not move
python main.py --hover                    # hover over the cube to check the TCP offset
python main.py --run
python main.py --run --repeat             # ask for another cube after each success
python main.py --run --record <user>/<dataset>   # record episodes as a LeRobotDataset
python main.py --run --use-depth          # depth ICP (needs a D4xx depth camera, not the F450)
```

All settings are in `config/config.yaml`; values marked `MEASURE` must be measured by hand.

<p align="center"><img src="assets/object.jpg" alt="Reference image of the orange cube" height="90"></p>
<p align="center"><sub><code>assets/object.jpg</code>: reference image of the object for the classic mode (made with <code>tools/capture_reference.py</code>).</sub></p>

<p align="center">
  <img src="assets/checkerboard_phone_7x5.png" alt="7x5 checkerboard for display on a phone" width="300">
</p>
<p align="center"><sub><code>assets/checkerboard_phone_7x5.png</code>: checkerboard for the intrinsics calibration.</sub></p>

---

## Tools

```bash
python tools/read_joints.py               # read-only live joints / TCP / gripper current (--hz 4)
python tools/hsv_picker.py                # click the object to get its HSV colour range
python tools/capture_reference.py         # capture a reference image of the object
python tools/make_cube_stl.py --size-mm 25 --out assets/cube.stl   # make a cube STL
python tools/selftest.py                  # hardware-free: IK reachability + CAD silhouette pose fit
python tools/statemachine_test.py         # hardware-free: controller state machine with a stand-in arm
bash tools/install_cumotion.sh [python]   # install NVIDIA cuMotion 1.1.0 for the cuMotion mode
```

## All commands at a glance

| command | what it does | arm moves? |
|---|---|---|
| `python autonomous/run.py --setup` | learn table, jaw mask, wrist target and top-camera mapping | yes |
| `python autonomous/run.py --watch` / `--run` | autonomous mode: view only / pick and place | no / yes |
| `python pointcloud/run.py --watch` / `--run` | point-cloud mode: view only / pick and place | no / yes |
| `python cumotion_mode/run.py --check` | plan the whole cycle on a synthetic world | no (no hardware) |
| `python cumotion_mode/run.py --watch` / `--run` | cuMotion mode: view only / pick and place | no / yes |
| `python main.py --calibrate` | classic mode: intrinsics, extrinsics, table | extrinsics/table: yes |
| `python main.py --dry-run` / `--hover` / `--run` | classic mode | no / yes / yes |
| `python tools/selftest.py`, `tools/statemachine_test.py` | hardware-free checks | no |

## Safety built in

* The calibration stored in the servos is compared with the LeRobot file at start-up; nothing runs on a mismatch.
* `Goal_Position` is set to the present position before torque comes on, so the arm never jumps to a stale goal.
* Lower `Torque_Limit`, joint-limit margins, joint speed and acceleration limits, and a workspace box with
  the table as a floor.
* Watch on load, temperature and voltage. Implausible servo readings (above the servo's own 70 °C cut-out)
  are ignored; a real overheat must persist.
* The cube is never released unless the gripper is really over the tray.
* cuMotion plans are played through the same safety filter; a tracking error above the limit stops and holds.
* Only one program can use the arm and the cameras at a time (lock file).

## Repository layout

```
pbvs/            shared: kinematics (placo), arm I/O, safety, PBVS controller, perception, CAD object model
autonomous/      self-setup + two-camera servoing      (run.py, setup_auto.py, vision.py, core.py, config.yaml, media/)
pointcloud/      monocular-depth point cloud mode       (run.py, pc_vision.py, config.yaml, media/)
cumotion_mode/   cuMotion planning + PBVS servoing      (run.py, perception.py, scene.py, planner.py, robot.py,
                                                         so101.xrdf, config.yaml, tools/, media/)
main.py, calibrate_*.py   classic calibrated PBVS (docs/manual_pbvs.md)
tools/           read-only joint readout, HSV picker, cube STL maker, hardware-free self-tests, cuMotion installer
config/          base configuration; intrinsics.yaml = F450 lens calibration (1280x704)
assets/          object reference image, phone checkerboard
docs/            classic PBVS guide
```
Generated files are not committed: `*/state/` (setup results), `*/logs/` (CSV logs, point clouds),
`config/so101_kin.urdf` (mesh-free URDF copy) and `config/so101_cumotion.urdf`.

## Known limits

* The SO-101 can point straight down only up to about 8 cm above its base (wrist_flex limit). Grasps are
  top-down; transport may tilt the gripper.
* Monocular depth is only metric because the table plane is known. Objects resting on other objects
  get less accurate heights.
* The servos move stick-slip at low speed; the table-contact detector accounts for that.
* In cuMotion mode the held cube and the wrist-camera body are not in the collision model, self-collision
  is off (joint limits and the safety layer cover it), and cuMotion shares the 6 GB GPU with OWLv2 and
  Depth Anything V2.

## Author

**Arun M.**
Head of AI Robotics & Developer Relations — GetSetRobotics

## License

MIT - see [LICENSE](LICENSE). `cumotion_mode/so101.xrdf` is derived from the SO-101 model in
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and stays under Apache-2.0 -
see [NOTICE.md](NOTICE.md).
