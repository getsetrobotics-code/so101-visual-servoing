# Third-party notices

The project code is MIT-licensed (see [LICENSE](LICENSE)). These parts come from, or are derived from,
other projects and stay under their own licences:

| file | derived from | licence |
|---|---|---|
| `cumotion_mode/so101.xrdf` | collision spheres fitted to the SO-101 collision meshes and joint limits of [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) | Apache-2.0 |

Not included in this repository, but downloaded or installed when you use it:

* the SO-101 URDF and meshes (`so101_new_calib.urdf`, `--fetch` in `cumotion_mode/tools/make_xrdf.py`) from
  [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), Apache-2.0
* [LeRobot](https://github.com/huggingface/lerobot), Apache-2.0
* NVIDIA cuMotion (`tools/install_cumotion.sh`), under NVIDIA's own licence terms
* model weights from Hugging Face (OWLv2, SAM 2.1, Depth Anything V2), each under its model card's licence
