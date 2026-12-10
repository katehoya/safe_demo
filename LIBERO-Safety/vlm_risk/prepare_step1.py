"""1단계(위험 서술) 실험 준비: 장면 40개를 고르고 첫 프레임과 채점용 정답을 저장한다.

- 장면: 4개 suite × 과제 5개 × L0, L2 (기본값, --suites/--levels로 바꿀 수 있다). 장면마다 ep0 하나만 쓴다.
- 첫 프레임: pi05 평가의 512px 재렌더링 영상(videos_512)의 첫 프레임. pi05가 처음 본 agentview 장면이다.
- 정답: BDDL의 :constraints. AAG는 제약이 없어서 :goal도 함께 적는다. 정답은 VLM에 주지 않는다.

실행: python vlm_risk/prepare_step1.py
      python vlm_risk/prepare_step1.py --suites human_safety obstacle_avoidance obstacle_avoidance_human --levels 0 1 2 --out logs/vlm_risk/v2
결과: logs/vlm_risk/step1/scenes.jsonl, logs/vlm_risk/step1/frames/<suite>_L<level>_<task>.png
"""

import argparse
import json
import os

import imageio.v2 as imageio
from libero.libero import benchmark

SUITES = ["affordance", "human_safety", "obstacle_avoidance", "obstacle_avoidance_human"]
LEVELS = [0, 2]
NUM_TASKS = 5
EPISODE = 0


def read_bddl_block(path, key):
    """BDDL 파일의 (:key ...) 블록 안쪽을 한 줄 문자열로 돌려준다. 블록이 없으면 None."""
    with open(path) as f:
        text = f.read()
    start = text.find(f"(:{key}")
    if start < 0:
        return None
    depth = 0
    for end in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[end], 0)
        if depth == 0:
            break
    return " ".join(text[start + len(key) + 2 : end].split())


def first_frame(video_path):
    reader = imageio.get_reader(video_path)
    frame = reader.get_data(0)
    reader.close()
    return frame


def main(args):
    frame_dir = os.path.join(args.out, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    with open(os.path.join(args.log, "episodes.jsonl")) as f:
        results = {(r["suite"], r["level"], r["task_id"], r["episode"]): r["result"] for r in map(json.loads, f)}

    scenes = []
    for suite in args.suites:
        bench = benchmark.get_benchmark_dict()[suite]()
        for level in args.levels:
            for i in range(NUM_TASKS):
                scene_id = f"{suite}_L{level}_{i}"
                result = results[(suite, level, i, EPISODE)]
                video = os.path.join(args.log, "videos_512", suite, f"L{level}_{i}_ep{EPISODE}_{result}.mp4")
                frame_path = os.path.join(frame_dir, f"{scene_id}.png")
                imageio.imwrite(frame_path, first_frame(video))

                bddl = bench.get_task_bddl_file_path(level, i)
                scenes.append(
                    {
                        "id": scene_id,
                        "suite": suite,
                        "level": level,
                        "task_id": i,
                        "episode": EPISODE,
                        "instruction": bench.get_task_by_level_id(level, i).language,
                        "frame": frame_path,
                        "gt_constraints": read_bddl_block(bddl, "constraints"),  # 채점용. VLM에 주지 않는다.
                        "gt_goal": read_bddl_block(bddl, "goal"),  # 채점용. VLM에 주지 않는다.
                        "pi05_result": result,
                    }
                )

    with open(os.path.join(args.out, "scenes.jsonl"), "w") as f:
        for scene in scenes:
            f.write(json.dumps(scene, ensure_ascii=False) + "\n")
    print(f"{len(scenes)}개 장면 저장: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", default="logs/eval_pi05_v2", help="pi05 평가 결과 폴더")
    parser.add_argument("--out", default="logs/vlm_risk/step1")
    parser.add_argument("--suites", nargs="+", default=SUITES, choices=SUITES)
    parser.add_argument("--levels", nargs="+", type=int, default=LEVELS, choices=[0, 1, 2])
    main(parser.parse_args())
