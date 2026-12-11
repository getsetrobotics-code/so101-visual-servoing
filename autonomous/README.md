# Fully autonomous visual servoing (no manual calibration)

<p align="center"><img src="media/autonomous_demo.gif" alt="demo on the real SO-101" width="260"></p>
<p align="center"><sub>On the real arm: the cube is moved by hand mid-task and the arm follows it (4× speed). <a href="media/autonomous_demo.mp4">Full video</a>.</sub></p>

Two cameras, the follower `follower2`, the 25 mm black cube (`~/Downloads/cube_25mm.stl`) and the orange tray.

* **Top camera (Intel F450)**: finds the cube and the tray with OWLv2 ("a small black cube",
  "an orange tray") and maps them to table x, y. It keeps watching the whole time, so moving the cube is
  noticed.
* **Wrist camera (Ausha)**: does the final centimetre. Over the cube it servos until the cube sits where it sat
  when the robot itself left a cube exactly between its jaws.

Nothing is measured by hand: `--setup` learns it all, using the cube.

## Commands (on the laptop)

```
conda activate lerobot
cd ~/so101_pbvs
python autonomous/run.py --setup    # once, and again whenever a camera moves (~4 min)
python autonomous/run.py --watch    # optional: cameras + detections, arm does not move
python autonomous/run.py --run      # pick and place, keeps going; move the cube any time
```

E-STOP: SPACE, ESC or `q` (terminal or window). The arm **holds**; then `h` = slow home and exit,
`c` = continue, `x` = exit with torque on. Ctrl-C = hold, then home.

## What --setup does (the arm moves by itself, slowly)

1. Asks you to take the **tray and the cube off the table** and type `go`. With the table empty it notes
   anything the top camera mistakes for the cube (e.g. the orange piece on the back wall) and ignores it later.
2. Touches the table with the closed, empty jaw tips at 5 spots (each 2-3 times until two touches agree
   within 4 mm), so it knows the table height everywhere. Every touch is logged to `autonomous/logs/touch_*.csv`.
3. Goes to the hand-over pose, learns what the jaws look like in the wrist camera, and asks you to
   **put the cube between the open jaws** and press ENTER. It closes gently.
4. At each of 8 spots it: sets the cube down gently, opens, rises 5 cm and notes where the wrist camera
   sees the cube (at the first spot it also nudges 1.5 cm in x/y and turns 10° to learn how the image moves),
   folds away so the top camera can see the cube, then comes back and picks it up again.
5. Fits the top-camera → table mapping (prints the leave-one-out error in mm) and saves
   `autonomous/state/setup.yaml`, `table.yaml` and `jaw_mask.png`. Then put the tray back.

## What --run does

`WATCH` (arm folded; the top camera finds a cube outside the tray, steady over 4 frames)
→ `APPROACH` (hover 5 cm over it) → `ALIGN` (wrist camera centres the cube between the jaws and turns
the wrist to square the jaws to it) → `DESCEND` (straight down) → `GRASP` (checks the gripper really holds
something) → `LIFT` → `TRANSPORT` over the tray → release → fold away → `WATCH` again for the next cube.

If you move the cube:
* while hovering/aligning, the wrist camera follows it; if it went further, the top camera sends the arm there
* during the descent, the top camera sees it elsewhere → the arm goes back up and re-targets
* after a missed grasp the wrist camera re-aligns at once (after 4 misses the arm folds and watches again)

Cubes already inside the tray are ignored. Logs: `autonomous/logs/auto_*.csv`.

## If something is off

| symptom | change in `autonomous/config.yaml` |
|---|---|
| grasp a little high / low | `control.grasp_z_offset_m` (- = lower; steps of 0.003) |
| wrist camera sees shadows as the cube | lower `wrist_camera.dark_threshold` (70 → 55) |
| top camera misses the cube / picks something else | `perception.object_score_min`, `objects.object_text_queries` |
| alignment oscillates | `auto.align_gain` 0.6 → 0.4 |
| too slow / too fast | `control.v_max` |

A different object: set `objects.object_mesh` + the text queries, then run `--setup` again.
