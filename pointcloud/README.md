# Point-cloud mode (RGB camera -> metric point cloud)

<p align="center"><img src="media/pointcloud_demo.gif" alt="demo on the real SO-101" width="260"></p>
<p align="center"><sub>On the real arm, ending on the live camera and point cloud view (2.5× speed). <a href="media/pointcloud_demo.mp4">Full video</a>.</sub></p>

The autonomous pick-and-place, but the top camera's detections come from a metric point cloud built from
the single RGB image of the F450.

## How the cloud is made
1. **Depth Anything V2 (small)** predicts relative inverse depth: about 40 ms per frame on an RTX 4050.
2. **Camera pose:** `cv2.solvePnP` on the cube spots from `autonomous --setup` plus the F450 lens
   calibration (`config/intrinsics.yaml`). No extra calibration.
3. **Metric scale:** the table plane is known, so every table pixel has a known true depth. A robust fit
   `1/depth = a*disp + b` over table pixels turns the network output into metres on every frame
   (table flat to 1.4 mm, 25 mm cube measured 26.6 mm).
4. **Arm removal:** cloud points within 4.5 cm of the robot's links (from its joint angles) are the arm,
   so the cube is still found when the gripper is right next to it.
5. **Objects:** points 6 mm to 12 cm above the table form blobs.
   * **cube** = the blob whose footprint and height match the STL. Its pose comes from a planar ICP of
     the CAD surface onto the blob.
   * **tray** = the orange blob (high saturation separates it from the wooden table) of at least 6 cm.
     Its rim height is measured, so the release height adapts.
   * OWLv2 labels confirm the cube about every 1.5 s.
6. **Grasp from the cloud:** centre and yaw from the fit; the measured height is used instead of the
   CAD height when they differ by more than 8 mm.

The final centimetre is still done by the wrist camera (see `../autonomous/README.md`).

## Run
```bash
python pointcloud/run.py --watch    # camera | wrist | bird's-eye cloud (colour = height, grey = arm); s = save .ply
python pointcloud/run.py --run
```
Settings: `pointcloud/config.yaml` (tray colour, arm radius, height bands, depth model).
