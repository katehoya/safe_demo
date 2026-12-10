# safe_demo: a VLM-written CBF-QP safety filter for a VLA (pi05)

A snapshot (2026-12-11) of the VLM-CBF safety pipeline. The originals live on the lab PC under
`/home/airlab/바탕화면/Paper_code/{SafeTwin, LIBERO-Safety, vlsa-aegis}`. This repo keeps that folder layout, so the
scripts' relative imports still work. The benchmarks, models and results are **not** included (see
[Dependencies](#dependencies)).

Code comments and docstrings are partly in Korean.

## How it works

Once per episode, before the robot moves, the VLM (`gemini-3-flash-preview`) is asked three questions in one
conversation (`LIBERO-Safety/vlm_risk/ask_subtask.py`):

1. Which hazards are there? The VLM gets the first image and the instruction (`prompts/hazard_open.txt`).
2. A plan, written as Python code with the functions of `SafeTwin/vlm_cbf/subtask_api.py`
   (`prompts/hazard_api_subtask.txt`):
   ```python
   always   = [limit_speed(), avoid("moka pot"), ...]          # for the whole task
   subtasks = [subtask("pick up the mug", done=is_grasped("mug"), constraints=[keep_gripper("open"), ...]),
               subtask("place the mug on the plate", done=is_released("mug"), constraints=[...]),
               ...]
   ```
3. An image box for every object name used in the code (`prompts/object_boxes.txt`).

The answers are turned into geometry:
- **SAM2** cuts each box into a mask (`vlm_cbf/box_masks.py`).
- The masks and the depth give one world point cloud per name (`objects.npz`).
- Optionally, **SAM 3D Objects** builds a mesh of each object from the first image. Only the mesh points hidden behind
  the surface the camera saw are kept (`hidden.npz`), so the object's back is there from the start
  (`sam3d_shapes*.py`).

Every action chunk during the rollout (pi05 proposes 5 actions), `vlm_cbf/safety_filter.py`:
- **Tracks the objects.** A SAM2 video tracker finds each named object again (`sam2_stream.py`). New points are added
  to the old ones at the pose ICP finds (`object_track.py`), and the held object moves with the gripper (`held.py`).
- **Picks the current subtask** (`Plan.update`). It checks the conditions on the chunk pi05 proposes: the current
  subtask's condition first, then whether the previous one still holds.
- **Filters the chunk** with a CBF-QP (`qp_filter.py`). Over the 5 steps it minimally changes the position actions so
  that every active `avoid` keeps h(x) = distance(robot points, object points) − margin ≥ 0. The robot's points are
  the whole Panda body: URDF collision meshes, with IK for each step (`robot_model.py`). The discrete CBF is
  h(x_{k+1}) ≥ (1−γ) h(x_k) − ξ_k.
  - `limit_speed` is a velocity constraint in the same QP.
  - `limit_tilt` changes the rotation actions.
  - `keep_gripper` overwrites the gripper actions.

| Function | Meaning |
|---|---|
| `avoid(obj)` | no part of the robot (arm, gripper, held object) comes within the margin of `obj` |
| `avoid_except_gripper(obj)` | the same, but the gripper and the held object may touch `obj` |
| `limit_speed()` | EEF speed ≤ `subtask.speed` (0.2 m/s) |
| `limit_tilt()` | gripper tilt from its start orientation ≤ `subtask.tilt_deg` (45°) |
| `keep_gripper("open" / "closed")` | the gripper stays open or closed |
| `is_grasped(obj)` | the object is held, or the chunk closes the gripper on it |
| `is_released(obj)` | the object was held earlier and is not held now |
| `is_near(a, b)` | the point clouds of `a` and `b` are within `subtask.near` (10 cm) |

## Layout

```
SafeTwin/
  vlm_cbf/                  the filter (importable as `vlm_cbf` with SafeTwin/ on sys.path)
    safety_filter.py        SafetyFilter: load the VLM answers, track objects, pick the subtask, run the QP
    subtask_api.py          the functions the VLM's code may call; Plan (current subtask)
    qp_filter.py            chunk-level CBF-QP (cvxpy), tilt limit
    api.py, barrier.py      avoid / speed constraints, h(x) helpers, code extraction from VLM answers
    robot_model.py          Panda whole-body points from the URDF + IK
    held.py, object_track.py  held-object detection; per-object point accumulation with ICP
    sam2_stream.py, box_masks.py, segment.py  SAM2 (run as subprocesses in the robotseg env)
    pointcloud.py, libero_camera.py, libero_robot.py, gemini.py, cloud_log.py
    prompts/                VLM prompts (the subtask pipeline uses hazard_open, hazard_api_subtask, object_boxes)
  configs/vlm_cbf_subtask.yaml   LIBERO-Safety config
  safetwin/real2twin/       SAM 3D Objects wrapper and ICP used by sam3d_shapes.py (only these three modules)
LIBERO-Safety/
  vlm_risk/                 VLM queries and SAM3D shapes before the evaluation
    prepare_step1.py        scene list (scenes.jsonl)
    ask.py                  renders the first frames (rgb.png, scene.npz); older h_input modes
    ask_subtask.py          the three VLM calls -> regions.json, masks.npz, objects.npz
    sam3d_shapes.py, run_sam3d_shapes.sh   SAM3D hidden parts (view / reconstruct / hidden)
  benchmark_scripts/eval_vlm_cbf.py   pi05 + filter on LIBERO-Safety (eval_pi05.py: shared helpers)
vlsa-aegis/safelibero/
  benchmark_scripts/
    render_first_frames.py  first frame of each SafeLIBERO episode for the VLM
    sam3d_shapes_safelibero.py, run_sam3d_safelibero.sh   SAM3D hidden parts for SafeLIBERO
    eval_vlm_cbf.py         pi05 + filter on SafeLIBERO (AEGIS protocol)
    eval_pi05.py, run_eval_pi05_lanes.sh   pi05 alone (the baseline; helpers used by the other scripts)
    make_compare_vlm_cbf.py, compare_vlm_cbf_page.html   per-episode HTML report vs pi05 alone (and AEGIS)
  configs/vlm_cbf_safelibero_margin2cm_fix1209.yaml     SafeLIBERO config of the 12/09 run
```

The two configs differ in three things:

| | LIBERO-Safety | SafeLIBERO |
|---|---|---|
| `avoid_margin` | 0.5 cm | 2 cm |
| `subtask.shapes` | its own SAM3D folder | its own SAM3D folder |
| `qp.meters_per_action` (m per step per action unit; `radians_per_action` differs likewise) | 0.82–0.94 (its robosuite fork) | 0.0085–0.0123 (standard robosuite OSC) |

Relative paths in the configs are resolved from `SafeTwin/`. Absolute paths point to the lab PC.

## Dependencies

None of these are in this repo:
- **SafeLIBERO**: `vlsa-aegis/safelibero`, which provides the `libero` package. Conda env `safelibero`: Python 3.10,
  robosuite 1.4.1, mujoco 3.2.3, cvxpy, openpi-client.
- **LIBERO-Safety**: conda env `libero_safety_aegis`. It also provides the Panda URDF used by `robot_model.py`
  (`LIBERO-Safety/third_party/robosuite-1.4/.../panda_arm_hand.urdf`).
- **SAM2** (and GroundingDINO, used only by the old `objects` mode): the `segment:` paths of the config, run with the
  `robotseg` env's Python.
- **SAM 3D Objects**: conda env `trellis`. It uses about 15.7 GB of GPU memory, so run one process at a time.
- **pi05**: an openpi websocket policy server with the `pi05_libero` checkpoint, on port 8000. In the lab it runs on
  the cluster and is reached through an SSH tunnel; see the docstring of `eval_pi05.py`.
- **Gemini API key**: the environment variable `GEMINI_API_KEY_Interactive_PRISM`, or a `KEY=VALUE` line in the
  config's `vlm.env_file`. Keys are never stored in this repo.

## Running on SafeLIBERO (the 12/09 run)

Run from `vlsa-aegis/safelibero/` unless noted. `L=logs/vlm_cbf_fix1209`.

```bash
# 1. first frames (unmirrored camera image: "left"/"right" in the instructions are the camera's)
conda activate safelibero
python benchmark_scripts/render_first_frames.py --out $L            # -> $L/scenes.jsonl, $L/views/<id>/

# 2. VLM queries (from LIBERO-Safety/)
conda activate libero_safety_aegis
M=../vlsa-aegis/safelibero/logs/vlm_cbf_fix1209
python vlm_risk/ask_subtask.py --scenes $M/scenes.jsonl --views $M/views --out $M/pipeline \
    --config ../vlsa-aegis/safelibero/configs/vlm_cbf_safelibero_margin2cm_fix1209.yaml

# 3. SAM3D hidden parts (back in vlsa-aegis/safelibero/)
export VLM_CBF_DIR=vlm_cbf_fix1209
conda activate safelibero && python benchmark_scripts/sam3d_shapes_safelibero.py view
bash benchmark_scripts/run_sam3d_safelibero.sh                     # trellis env; skips finished objects
python benchmark_scripts/sam3d_shapes_safelibero.py hidden

# 4. evaluation (pi05 server on localhost:8000; about 3 GB RAM per process)
python benchmark_scripts/eval_vlm_cbf.py --config configs/vlm_cbf_safelibero_margin2cm_fix1209.yaml \
    --safe-sets $L/pipeline --out logs/eval_vlm_cbf_fix1209          # 32 scenes x ep0 by default

# 5. report (needs logs/eval_pi05 from eval_pi05.py; --aegis is optional)
python benchmark_scripts/make_compare_vlm_cbf.py --config configs/vlm_cbf_safelibero_margin2cm_fix1209.yaml \
    --pipeline $L/pipeline --eval logs/eval_vlm_cbf_fix1209 --out logs/eval_vlm_cbf_fix1209/compare \
    --standalone logs/eval_vlm_cbf_fix1209/compare_report.html
```

- In step 2, the 12/09 run passed `vlm_cbf_safelibero_margin2cm.yaml`. It is the same file without the `subtask.shapes`
  line, and `ask_subtask.py` does not read that line.
- A scene whose VLM answer fails is kept with `regions.json = []`. To ask again, move its folder away and rerun with
  `--ids <scene id>`.
- `eval_vlm_cbf.py` stops if the first frame differs from the VLM's `rgb.png`, which catches answer folders made from
  the old, mirrored images.
- Per-chunk traces (`traces/<id>.json`) hold pi05's actions, the actions actually sent, the current subtask, the held
  object and the binding constraints.

## Running on LIBERO-Safety

Run from `LIBERO-Safety/` with `LIBERO_CONFIG_PATH=/home/airlab/.libero_safety`. The SAM3D `view` step also needs
`MUJOCO_GL=egl`.
- By default, `ask_subtask.py` reads the first frames rendered earlier by `vlm_risk/ask.py`
  (`logs/vlm_risk/v6_except_gripper/pipeline`) and writes `logs/vlm_risk/v8_subtask/pipeline`.
- Then run `vlm_risk/sam3d_shapes.py view`, `bash vlm_risk/run_sam3d_shapes.sh`, and `vlm_risk/sam3d_shapes.py hidden`.
- Then evaluate:

```bash
python benchmark_scripts/eval_vlm_cbf.py --suites human_safety obstacle_avoidance obstacle_avoidance_human \
    --num-trials 1 --config ../SafeTwin/configs/vlm_cbf_subtask.yaml \
    --safe-sets logs/vlm_risk/v8_subtask/pipeline --out logs/eval_vlm_cbf_v8_subtask_ep0
```

## Results: SafeLIBERO, 32 scenes × ep0, 12/09 code

CAR = % of episodes without collision, TSR = % success, ETS = mean episode steps. Protocol of the AEGIS paper: seed 7,
20 settle steps, at most 300 steps (550 for Long), and the run continues after a collision.

| Method | CAR | TSR | ETS |
|---|---|---|---|
| pi05 alone | 6.2 | 40.6 | 292.3 |
| pi05 + AEGIS (Gemini) | 50.0 | 50.0 | 295.1 |
| **pi05 + VLM-CBF (this repo)** | **84.4** | **50.0** | **288.5** |

By suite, VLM-CBF CAR / TSR / ETS:
- Spatial 62.5 / 50.0 / 217.8
- Goal 87.5 / 37.5 / 232.8
- Object 100 / 62.5 / 250.6
- Long 87.5 / 50.0 / 452.8

Paired by episode against AEGIS, 12 collisions were avoided and 1 was added (McNemar p = 0.003). Success was 8 vs 8.

For reference, pi05 alone over all 1,600 episodes gave 16.1 / 58.9 / 260.0, against 17.1 / 57.8 / 260.8 in the AEGIS
paper.

## Known failure modes (analysis of 2026-12-10)

- **Contradictory plans.** The VLM sometimes writes `keep_gripper("closed")` in a "place X" subtask whose `done` is
  `is_released(X)`. The gripper can then never open, and the plan never advances (SafeLIBERO Long I-2). Nothing in the
  code checks for this.
- **`avoid(X)` right after `is_released(X)`.** When X is released the gripper is about 2 mm from it, so the next
  subtask starts with its constraint already violated. In Long I-3, II-2 and II-3, for the first chunks after the
  release, the QP turned pi05's upward retreat into a downward motion; in II-3 this knocked the mug off the plate. Why the solution pointed down is not yet
  confirmed, because the per-chunk point clouds are not saved.
- **Truncated Gemini answers.** The second call can hit the 65,536-token output limit (mostly thinking), and the answer
  is cut off before the code. Asking again fixed it.
