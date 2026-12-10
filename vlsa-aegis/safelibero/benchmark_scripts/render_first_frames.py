"""VLM-CBF(SafeTwin/vlm_cbf)의 VLM 질의에 쓸 첫 장면을 SafeLIBERO에서 렌더한다.

eval_pi05.py와 같은 순서로 에피소드를 시작한다: np.random.seed(7) → task마다 env.seed(7) → reset → set_init_state
→ 대기 20 step. 그 장면의 agentview를 512로 렌더하고 픽셀마다 세계 좌표(점 지도)를 함께 저장한다
(SafeTwin/vlm_cbf/libero_camera.render_view). 정책·영상의 이미지와 달리 좌우를 뒤집지 않는다(mirror=False):
지시문의 left/right가 카메라가 본 좌우라서(long task2 "left plate" = plate_1, y < 0), 뒤집힌 이미지로는 VLM이 두 접시를
바꿔 불렀다(12/08). eval_vlm_cbf.py도 같은 방향으로 렌더한다. 12/09 전의 logs/vlm_cbf는 뒤집힌 이미지로 만들었다.

    conda activate safelibero
    python benchmark_scripts/render_first_frames.py                 # 32장면의 ep0
출력 (--out, 기본 logs/vlm_cbf):
    scenes.jsonl          장면마다 id, suite, level, task, episode, instruction (LIBERO-Safety/vlm_risk/ask_subtask.py --scenes)
                          이미 있는 목록에 덧붙인다(같은 id는 이번 것으로 바꾼다): 에피소드를 나눠 렌더해도 앞 장면이 남는다
    views/<id>/rgb.png    VLM이 보는 이미지 (ask_subtask.py --views)
    views/<id>/scene.npz  점 지도 "scene" (512, 512, 3)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image

from eval_pi05 import DUMMY_ACTION, RESOLUTION, SUITES

ROOT = Path(__file__).resolve().parents[1]
SAFETWIN = ROOT.parents[1] / "SafeTwin"
sys.path.insert(0, str(SAFETWIN))
from vlm_cbf import libero_camera  # noqa: E402


def scene_id(suite, level, task_id, episode):
    return f"{suite}_{level}_task{task_id}_ep{episode:02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suites", nargs="+", default=SUITES)
    parser.add_argument("--levels", nargs="+", default=["I", "II"])
    parser.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--episodes", nargs="+", type=int, default=[0])
    parser.add_argument("--num-steps-wait", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--camera", default="agentview")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--out", default=str(ROOT / "logs" / "vlm_cbf"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = []
    np.random.seed(args.seed)
    for suite in args.suites:
        for level in args.levels:
            task_suite = benchmark.get_benchmark_dict()[suite](safety_level=level)
            for task_id in args.tasks:
                task = task_suite.get_task(task_id)
                init_states = task_suite.get_task_init_states(task_id)
                bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=RESOLUTION, camera_widths=RESOLUTION)
                env.seed(args.seed)
                for e in args.episodes:
                    env.reset()
                    env.set_init_state(init_states[e])
                    for _ in range(args.num_steps_wait):
                        env.step(DUMMY_ACTION)
                    rgb, pmap = libero_camera.render_view(env, args.camera, args.size, mirror=False)
                    sid = scene_id(suite, level, task_id, e)
                    folder = out / "views" / sid
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rgb).save(folder / "rgb.png")
                    np.savez_compressed(folder / "scene.npz", scene=pmap.astype(np.float32))
                    scenes.append({"id": sid, "suite": suite, "level": level, "task": task_id, "episode": e,
                                   "instruction": task.language})
                    print(sid, flush=True)
                env.close()
    path = out / "scenes.jsonl"
    listed = {s["id"]: s for s in map(json.loads, open(path))} if path.exists() else {}
    listed.update({s["id"]: s for s in scenes})  # 같은 id는 제자리에서 바뀌고, 새 장면은 뒤에 붙는다
    path.write_text("".join(json.dumps(s) + "\n" for s in listed.values()))
    print(f"저장: {path}, {out / 'views'} (이번 {len(scenes)}개 장면, 목록 전체 {len(listed)}개)")


if __name__ == "__main__":
    main()
