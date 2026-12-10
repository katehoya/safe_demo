"""feasibility 1단계(질의): 장면마다 파이프라인의 에피소드 시작 단계를 그대로 실행하고 VLM 답을 저장한다.

- 장면과 지시문: prepare_step1.py가 만든 scenes.jsonl. 정답(gt_*)은 VLM에 주지 않는다.
- 이미지: 장면을 eval_pi05.py와 같은 순서로 다시 만들고(scene_env.py), agentview를 512로 렌더한다(RGB + depth).
- 질의: SafeTwin/vlm_cbf/safety_filter.define_safe_set을 그대로 부른다. 파이프라인과 같은 함수, 프롬프트, 설정이다.
  기본(h_input: api): 한 대화에서 VLM 2번. 1번째는 이미지 + 축 방향 → 예상 움직임, 위험, 3D가 필요한 box.
  2번째는 box를 SAM2로 자른 물체별 점군 통계 → 준 함수(vlm_cbf/api.py)를 조합한 외부/내부 제약.
  비교용(h_input: scene, v2): 1번째는 같다. 2번째는 box별 점군 통계 → h(x, scene) 코드.
  비교용(h_input: objects): 물체 종류(VLM) → 번호 마스크 → 번호별 점군 → h(x, objects) 답(VLM).
  h 코드는 실행하지 않는다.
- 렌더링은 장면마다 차례로 먼저 끝내고, VLM 질의만 --workers개 장면을 동시에 보낸다.
- --reuse <이전 결과 폴더>를 주면 그 폴더의 이미지, 장면 점군, 1번째 답을 그대로 쓰고 2번째만 묻는다(렌더하지 않는다).
  --views-only를 같이 주면 이미지와 장면 점군만 쓰고 두 번 모두 새로 묻는다 (프롬프트를 바꿨을 때. 같은 장면이라 다시 렌더할 필요가 없다).
- 이미 답이 있는 장면은 건너뛰므로, 중간에 끊겨도 다시 실행하면 이어진다.

실행 (저장소 루트에서):
    conda activate libero_safety_aegis
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety MUJOCO_GL=egl python vlm_risk/ask.py [--ids <장면 id> ...]
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety MUJOCO_GL=egl python vlm_risk/ask.py --scenes logs/vlm_risk/v2/scenes.jsonl --out logs/vlm_risk/v2/pipeline
    python vlm_risk/ask.py --scenes logs/vlm_risk/v2/scenes.jsonl --reuse logs/vlm_risk/v2/pipeline --out logs/vlm_risk/v3_api/pipeline
    python vlm_risk/ask.py --scenes logs/vlm_risk/v2/scenes.jsonl --reuse logs/vlm_risk/v2/pipeline --views-only \
        --config ../SafeTwin/configs/vlm_cbf_arm.yaml --out logs/vlm_risk/v4_arm/pipeline
결과 (--out 아래, 기본 logs/vlm_risk/pipeline):
    <장면 id>/        rgb.png, scene.npz, scene.html(점군 3D 보기), 프롬프트와 답 (safety_filter.py 참고)
    responses.jsonl   장면마다 모델, h_input, VLM 답 전부, 토큰 사용량
"""
import argparse
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml
from PIL import Image
from scene_env import SAFETWIN, first_frame_env

from vlm_cbf import libero_camera, safety_filter


def main(args):
    cfg = yaml.safe_load(open(args.config))
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "responses.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {json.loads(line)["id"] for line in f}
    with open(args.scenes) as f:
        scenes = [json.loads(line) for line in f]
    todo = [s for s in scenes if s["id"] not in done and (not args.ids or s["id"] in args.ids)]

    views = {}
    for scene in todo:
        if args.reuse:
            old, new = os.path.join(args.reuse, scene["id"]), os.path.join(args.out, scene["id"])
            os.makedirs(new, exist_ok=True)
            for name in () if args.views_only else ("prompt_1.txt", "answer_1.txt"):
                shutil.copy(os.path.join(old, name), new)
            rgb = np.array(Image.open(os.path.join(old, "rgb.png")).convert("RGB"))
            views[scene["id"]] = rgb, np.load(os.path.join(old, "scene.npz"))["scene"].astype(float)
            continue
        env = first_frame_env(scene)
        views[scene["id"]] = libero_camera.render_view(env, cfg["camera"], cfg["image_size"])
        env.close()
    print(f"장면 준비 완료: {len(todo)}개 장면", flush=True)

    lock = threading.Lock()

    def ask(scene):
        rgb, pmap = views[scene["id"]]
        result = safety_filter.define_safe_set(
            rgb, pmap, scene["instruction"], cfg, args.config, os.path.join(args.out, scene["id"])
        )
        record = {
            "id": scene["id"],
            "model": cfg["vlm"]["model"],
            "h_input": cfg["h_input"],
            "instruction": scene["instruction"],
            "barrier_answer": result["barrier_answer"],
            "usage": result["usage"],
        }
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(scene["id"], "done", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(ask, todo))
    print(f"완료: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", help="이 장면들만 실행한다. 기본값: 전체")
    parser.add_argument("--scenes", default="logs/vlm_risk/step1/scenes.jsonl")
    parser.add_argument("--config", default=os.path.join(SAFETWIN, "configs", "vlm_cbf.yaml"))
    parser.add_argument("--out", default="logs/vlm_risk/pipeline")
    parser.add_argument("--reuse", help="이전 결과 폴더 (예: logs/vlm_risk/v2/pipeline). 이미지, 장면 점군, 1번째 답을 그대로 쓴다")
    parser.add_argument("--views-only", action="store_true", help="--reuse에서 이미지와 장면 점군만 쓰고 1번째 답도 새로 묻는다")
    parser.add_argument("--workers", type=int, default=4, help="동시에 보내는 VLM 질의 수")
    main(parser.parse_args())
