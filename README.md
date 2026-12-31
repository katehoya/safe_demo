# safe_demo: a VLM-written CBF-QP safety filter for a VLA (pi05)

A snapshot of the VLM-CBF safety pipeline. The filter code is the version evaluated on LIBERO-Safety as `askavoid1228`
(2026-12-28). The 2026-12-09 version, used for the SafeLIBERO results below, is commit `4d99dbb`.

The originals live on the lab PC under `/home/airlab/바탕화면/Paper_code/{SafeTwin, LIBERO-Safety, vlsa-aegis}`. This repo
keeps that folder layout, so the scripts' relative imports still work. The benchmarks, models, VLM answers and results are
**not** included (see [Dependencies](#dependencies)).

Code comments and docstrings are partly in Korean.

## How it works

Before the robot moves, the VLM (`gemini-3-flash-preview`) answers six questions per episode:

1. Which hazards are there? The VLM gets the first image and the instruction (`prompts/hazard_open.txt`).
2. A plan, written as Python code with the functions of `SafeTwin/vlm_cbf/subtask_api.py`
   (`prompts/hazard_api_subtask_relative.txt`):
   ```python
   always   = [avoid("moka pot"), ...]          # for the whole task
   subtasks = [subtask("pick up the mug", done=is_grasped("mug"), constraints=[keep_gripper("open"), ...]),
               subtask("place the mug on the plate", done=is_released("mug"), constraints=[limit_tilt(20), ...]),
               ...]
   ```
3. An image box for every object name used in the code (`prompts/object_boxes.txt`).
4. For each hazard of question 1: can these functions prevent it (`vlm_risk/prompts_v21_axes/prompt_judge.txt`)?
5. For the hazards they cannot prevent, the VLM writes its own **safety method**: a Python function that returns
   h, in meters, positive when safe (`prompt_methods.txt`, `vlm_cbf/custom.py`). It can also attach a call to a condition
   with `when(condition, call)`.
6. Boxes for the objects that only the methods use.

While the robot runs, the VLM may be asked to **revise its own constraints** (`vlm_cbf/revise.py`, `prompts/revise.txt`).
The question continues the conversation in which the constraints were written, and each constraint is asked about once. It is
asked before the chunk is executed, when one of these is true:
- every action of the chunk is turned 60° or more away from pi05's direction (`revise.turn_deg`); this includes `avoid`
- a constraint the VLM wrote itself changed pi05's actions in two chunks in a row

The VLM keeps the constraint, corrects or loosens it, or turns it off. Its answers are never edited. An answer that cannot
be read changes nothing.

The answers are turned into geometry:
- **SAM2** cuts each box into a mask (`vlm_cbf/box_masks.py`).
- The masks and the depth give one world point cloud per name (`objects.npz`).
- Optionally, **SAM 3D Objects** builds a mesh of each object from the first image. Only the mesh points hidden behind
  the surface the camera saw are kept (`hidden.npz`), so the object's back is there from the start
  (`sam3d_shapes*.py`).

Every action chunk during the rollout (the first 5 of the 10 actions pi05 outputs are used), `vlm_cbf/safety_filter.py`:
- **Tracks the objects.** A SAM2 video tracker finds each named object again (`sam2_stream.py`). The object keeps its first
  shape (first image + SAM3D back) and ICP only finds its pose (`object_track.py`, `fixed_shape`). The held object moves
  with the gripper (`held.py`).
- **Picks the subtask of every action** (`Plan.update`), by checking the conditions on the chunk pi05 proposes.
- **Leaves out a constraint that is already unsafe when it begins to apply**, until it is safe (`skip_unsafe_start`).
- **Filters the chunk** with a CBF-QP (`qp_filter.py`). Over the 5 steps it minimally changes the position actions so
  that every active `avoid` keeps h(x) = distance(robot points, object points) − margin ≥ 0. The robot's points are
  the whole Panda body: URDF collision meshes, with IK for each step (`robot_model.py`). The discrete CBF is
  h(x_{k+1}) ≥ (1−γ) h(x_k) − ξ_k, with γ = 0.8 in the `askavoid1228` config.
  - The VLM's own methods enter the same QP, linearized with finite differences.
  - `limit_speed` scales pi05's actions before the QP.
  - `limit_tilt` changes the rotation actions, in a separate CBF problem.
  - `keep_gripper` overwrites the gripper actions.

| Function | Meaning |
|---|---|
| `avoid(obj)` | no part of the robot (arm, gripper, held object) comes within the margin of `obj` |
| `avoid_except_gripper(obj)` | the same, but the gripper and the held object may touch `obj` |
| `limit_speed(ratio)` | the robot moves at most `ratio` × `subtask.speed_scale` (2) times as fast as pi05 wants, at most 1 |
| `limit_tilt(degrees)` | gripper tilt from its orientation when the limit began to apply ≤ `degrees` |
| `keep_gripper("open" / "closed")` | the gripper stays open or closed |
| `is_grasped(obj)` | the object is held, or the chunk closes the gripper on it |
| `no_closing()` / `no_opening()` | an open gripper does not close / a closed one does not open (with methods only) |
| `when(condition, call)` | the call applies only while the VLM's `condition` is true (with methods only) |
| `is_released(obj)` | the object was held earlier and is not held now, or the chunk opens the gripper |
| `is_near(a, b)` | the point clouds of `a` and `b` are within `subtask.near` (10 cm) |

## Layout

```
SafeTwin/
  vlm_cbf/                  the filter (importable as `vlm_cbf` with SafeTwin/ on sys.path)
    safety_filter.py        SafetyFilter: load the VLM answers, track objects, pick the subtask, run the QP
    subtask_api.py          the functions the VLM's code may call; Plan (current subtask)
    custom.py               the VLM's own safety methods and conditions
    revise.py               asks the VLM to revise a constraint while the robot runs
    qp_filter.py            chunk-level CBF-QP (cvxpy), tilt limit
    api.py, barrier.py      avoid / speed constraints, h(x) helpers, code extraction from VLM answers
    robot_model.py          Panda whole-body points from the URDF + IK
    held.py, object_track.py  held-object detection; per-object point accumulation with ICP
    sam2_stream.py, box_masks.py, segment.py  SAM2 (run as subprocesses in the robotseg env)
    pointcloud.py, libero_camera.py, libero_robot.py, gemini.py, cloud_log.py
    prompts/                VLM prompts (askavoid1228 uses hazard_open, hazard_api_subtask_relative, object_boxes, method_rules, revise)
  configs/vlm_cbf_subtask.yaml   older LIBERO-Safety config
  safetwin/real2twin/       SAM 3D Objects wrapper and ICP used by sam3d_shapes.py (only these three modules)
LIBERO-Safety/
  configs/vlm_cbf_askavoid1228.yaml   the config of the 12/28 run
  vlm_risk/                 VLM queries and SAM3D shapes before the evaluation
    prepare_step1.py        scene list (scenes.jsonl)
    ask.py                  renders the first frames (rgb.png, scene.npz); older h_input modes
    ask_subtask.py          the first three VLM calls -> regions.json, masks.npz, objects.npz
    make_*_sets.py          the six VLM calls for 600 episodes (see "Running on LIBERO-Safety")
    prompts_v21_axes/       the prompts of questions 4 and 5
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

The older LIBERO-Safety config (`vlm_cbf_subtask.yaml`) and the SafeLIBERO config differ in three things:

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

Use commit `4d99dbb` for this run; the scripts below were not rerun with the newer filter code.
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

Evaluation of the 12/28 version (`askavoid1228`), one task at a time, with the pi05 server on localhost:8000:

```bash
SAFETWIN=$PWD/../SafeTwin python benchmark_scripts/eval_vlm_cbf.py --suites obstacle_avoidance --levels 0 --task-ids 0 \
    --config configs/vlm_cbf_askavoid1228.yaml --safe-sets logs/vlm_risk/v21_axes/pipeline --per-episode \
    --max-steps 1000 --out logs/eval_vlm_cbf_askavoid1228
```

- The full run is 4 suites × 3 levels × 5 tasks × 10 episodes = 600 episodes. pi05 alone is evaluated with
  `--max-steps 600` (`eval_pi05.py`).
- `--safe-sets` is the folder with the VLM's answers to questions 1–6, one folder per episode. The questions asked while
  the robot runs need the Gemini API key.
- `make_*_sets.py` wrote those answers, and each script reuses the earlier folder's answers whose prompt did not change:
  `make_vlmcode_sets` → `make_meshwhen_sets` → `make_prompt1225_sets` → `make_margin1226_sets` (questions 1–4) →
  `make_axes1226_sets` (questions 5 and 6, `v21_axes`). They read frozen code copies and earlier answers under `logs/`,
  which are not in this repo, so they document the queries and do not run as they are.
- The run used a cluster. The config here has the lab PC's paths instead of the cluster's; every other value is the same.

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

## Known failure modes (2026-12-10, of the 12/09 code)

- **Contradictory plans.** The VLM sometimes writes `keep_gripper("closed")` in a "place X" subtask whose `done` is
  `is_released(X)`. The gripper can then never open, and the plan never advances (SafeLIBERO Long I-2). Nothing in the
  code checks for this.
- **`avoid(X)` right after `is_released(X)`.** When X is released the gripper is about 2 mm from it, so the next
  subtask starts with its constraint already violated. In Long I-3, II-2 and II-3, for the first chunks after the
  release, the QP turned pi05's upward retreat into a downward motion; in II-3 this knocked the mug off the plate. Why the solution pointed down is not yet
  confirmed, because the per-chunk point clouds are not saved.
- **Truncated Gemini answers.** The second call can hit the 65,536-token output limit (mostly thinking), and the answer
  is cut off before the code. Asking again fixed it.
