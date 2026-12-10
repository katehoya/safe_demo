"""SAM3D 뒷면 보완(LIBERO-Safety/vlm_risk/sam3d_shapes.py)을 SafeLIBERO 장면에 만든다. 필터 설정의 subtask.shapes가
이 결과(hidden.npz)를 읽는다.

sam3d_shapes.py의 함수를 그대로 쓰고 경로만 바꾼다. view만 새로 썼다: 원본은 LIBERO-Safety env(대기 10 step)로
렌더하므로, 여기서는 SafeLIBERO env로 render_first_frames.py·eval_vlm_cbf.py와 같은 첫 장면(env.seed(7) → reset →
set_init_state → 대기 20 step)을 렌더한다.
  view         (safelibero) 장면마다 OpenCV 방향의 rgb, depth, K, 카메라 자세(world), 물체 이름마다 SAM2 마스크 → view.npz
               (VLM 이미지도 OpenCV 방향이라(render_first_frames.py, 12/09) 원본과 달리 마스크를 되돌리지 않는다.
               렌더가 VLM 이미지와 다르면 중단한다: 12/09 전의 뒤집힌 답 폴더)
               (마스크 box가 2x2 픽셀보다 작은 물체는 SAM3D가 받지 못해 뺀다: 관측 점만 쓴다)
               (만들 물체가 하나도 없는 장면은 빈 hidden.npz만 남긴다: 그 장면은 관측 점만으로 평가한다, 12/10)
  reconstruct  (trellis: run_sam3d_safelibero.sh) 물체마다 SAM3D 메쉬 → ICP로 관측 점에 맞춤 → world 메쉬와 표면 점
  hidden       (아무 env) 메쉬 점 중 카메라가 본 표면보다 1 cm 넘게 뒤에 있는 것 → hidden.npz

    conda activate safelibero && python benchmark_scripts/sam3d_shapes_safelibero.py view [장면 id ...]
    bash benchmark_scripts/run_sam3d_safelibero.sh
    python benchmark_scripts/sam3d_shapes_safelibero.py hidden
출력: logs/vlm_cbf/sam3d/<장면 id>/ (sam3d_shapes.py와 같은 파일들). 환경 변수 VLM_CBF_DIR로 logs/vlm_cbf 대신 다른 폴더를 쓴다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "LIBERO-Safety" / "vlm_risk"))
import sam3d_shapes  # noqa: E402

LOGS = ROOT / "logs" / os.environ.get("VLM_CBF_DIR", "vlm_cbf")  # 다른 답 폴더: VLM_CBF_DIR=vlm_cbf_mirrorfix (12/09)
sam3d_shapes.PIPELINE = LOGS / "pipeline"  # VLM 답, masks.npz (ask_subtask.py)
sam3d_shapes.OUT = LOGS / "sam3d"
SCENES = LOGS / "scenes.jsonl"  # render_first_frames.py
WAIT, SEED = 20, 7


def fits(mask):
    """SAM3D needs a mask whose box is at least 2x2 pixels (BoundingBoxError). Others keep their observed points only:
    safelibero_goal_I_task3 'bottom drawer', where SAM2 gave 5 pixels in a row for the VLM's box (12/04)."""
    rows, cols = np.nonzero(mask)
    return len(rows) > 0 and np.ptp(rows) >= 1 and np.ptp(cols) >= 1


def view():
    from eval_pi05 import DUMMY_ACTION, RESOLUTION  # sets MUJOCO_GL before robosuite loads
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from PIL import Image
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map

    camera, size, pipeline = sam3d_shapes.CAMERA, sam3d_shapes.SIZE, sam3d_shapes.PIPELINE
    ids = sys.argv[2:]  # view <장면 id> ...: 이 장면들만 (12/07 box JSON 고친 2장면)
    for scene in map(json.loads, open(SCENES)):
        sid = scene["id"]
        if ids and sid not in ids:
            continue
        names = sam3d_shapes.shape_names(sid) if (pipeline / sid / "regions.json").exists() else []
        if names:  # as sam3d_shapes.view(): one mask per name, the union of its boxes' masks (already OpenCV image)
            regions = json.loads((pipeline / sid / "regions.json").read_text())
            masks = np.load(pipeline / sid / "masks.npz")
            union = [np.any([masks[str(i)] for i, r in enumerate(regions) if r["name"] == n], axis=0) for n in names]
            if not all(map(fits, union)):
                print(f"{sid}: 마스크가 너무 작아 뺌 {[n for n, m in zip(names, union) if not fits(m)]}")
            names, union = [n for n, m in zip(names, union) if fits(m)], [m for m in union if fits(m)]
        if not names:  # 빈 hidden.npz: 필터는 SAM3D 없이 관측 점만 쓰고, eval_vlm_cbf.py는 '아직 안 됨'으로 건너뛰지 않는다
            (sam3d_shapes.OUT / sid).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sam3d_shapes.OUT / sid / "hidden.npz")
            print(f"{sid}: 메쉬를 만들 이름 없음 → 빈 hidden.npz")
            continue
        task_suite = benchmark.get_benchmark_dict()[scene["suite"]](safety_level=scene["level"])
        task = task_suite.get_task(scene["task"])
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=RESOLUTION, camera_widths=RESOLUTION)
        env.seed(SEED)
        env.reset()
        env.set_init_state(task_suite.get_task_init_states(scene["task"])[scene["episode"]])
        for _ in range(WAIT):
            env.step(DUMMY_ACTION)

        sim = env.sim
        rgb, depth = sim.render(height=size, width=size, camera_name=camera, depth=True)
        rgb, depth = rgb[::-1], get_real_depth_map(sim, depth)[::-1]  # OpenCV image (libero_camera.py)
        page = np.array(Image.open(pipeline / sid / "rgb.png").convert("RGB"))  # the VLM's image: must be the same state
        same = float(np.abs(page.astype(int) - rgb.astype(int)).mean())
        if same > 10:
            raise RuntimeError(f"{sid}: VLM 이미지와 평균 차이 {same:.1f} (좌우가 뒤집힌 예전 답?)")
        out = sam3d_shapes.OUT / sid
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "view.npz", rgb=rgb, depth=depth, K=get_camera_intrinsic_matrix(sim, camera, size, size),
                            T_world_cam=get_camera_extrinsic_matrix(sim, camera), names=np.array(names), masks=np.stack(union))
        env.close()
        print(f"{sid}: VLM 이미지와 평균 차이 {same:.2f}, {names}", flush=True)


if __name__ == "__main__":
    {"view": view, "reconstruct": sam3d_shapes.reconstruct, "hidden": sam3d_shapes.hidden_parts}[sys.argv[1]]()
