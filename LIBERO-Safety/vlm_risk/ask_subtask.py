"""h_input subtask의 VLM 질의를 평가 전에 미리 한다: 한 대화에서 3번 묻고, 물체마다 점군을 만든다.

1. 위험 (vlm.hazard_prompt, 이미지 + 지시문)                            -> prompt_1.txt, answer_1.txt
2. always + subtasks 코드 (vlm.subtask_prompt, 글만)                     -> prompt_2.txt, answer_2.txt
   코드를 SafeTwin/vlm_cbf/subtask_api.Plan으로 실행해 본다. 오류가 나면 기록만 하고 3번은 묻지 않는다(regions.json = []).
3. 코드에 나온 물체 이름마다 box (vlm.boxes_prompt)                      -> prompt_3.txt, answer_3.txt, regions.json
4. robotseg env의 SAM2가 box마다 마스크 (SafeTwin/vlm_cbf/box_masks.py)  -> masks.npz
5. 같은 이름의 마스크를 합쳐 이름마다 세계 점군 (이전 질의의 scene.npz)  -> objects.npz
평가(eval_vlm_cbf.py --safe-sets)는 이 폴더를 읽고, chunk마다 SAM2로 같은 물체를 다시 찾는다.

- 이미지와 점 지도: 이전 질의 폴더(--views, 기본 v6)의 rgb.png, scene.npz. 평가의 첫 장면과 같다. 다시 렌더하지 않는다.
- 모델·온도·프롬프트: --config(기본 configs/vlm_cbf_subtask.yaml). 지시문은 scenes.jsonl의 instruction.
- 이미 regions.json이 있는 장면은 VLM에 다시 묻지 않는다. 4·5는 결과 파일이 없는 장면만 한다.
- --dry-run: VLM에 보내지 않고 장면마다 prompt_1.txt, prompt_2.txt만 쓴다.

실행 (저장소 루트에서): conda activate libero_safety_aegis && python vlm_risk/ask_subtask.py [--ids <장면 id> ...] [--dry-run]
결과: logs/vlm_risk/v8_subtask/pipeline/<장면 id>/ 위의 파일들, rgb.png
      logs/vlm_risk/v8_subtask/pipeline/responses.jsonl (장면마다 모델, 세 답, 코드 오류, 토큰 사용량)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml
from PIL import Image
from scene_env import SAFETWIN

from vlm_cbf import barrier, gemini, pointcloud, subtask_api


def read_boxes(answer, names):
    """The boxes of the last ```json block whose name is one of names and whose box has 4 numbers.
    If that block is not valid JSON (12/07: two SafeLIBERO answers wrote "box [..." without '":'), each "name" and the
    first list of 4 numbers after it are read with a regex instead of dropping every box."""
    blocks = re.findall(r"```json\s*(.*?)```", answer, re.S)
    try:
        items = json.loads(blocks[-1]) if blocks else []
    except json.JSONDecodeError:
        number = r"\s*(-?\d+(?:\.\d*)?)\s*"
        pairs = re.findall(r'"name"\s*:\s*"([^"]+)"[^\[\]{}]*\[' + ",".join([number] * 4) + r"\]", blocks[-1])
        items = [{"name": p[0], "box": [float(v) for v in p[1:]]} for p in pairs]
    boxes = []
    for item in items if isinstance(items, list) else []:
        box = item.get("box") if isinstance(item, dict) else None
        if item.get("name") in names and isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            boxes.append({"name": item["name"], "box": [float(v) for v in box]})
    return boxes


def ask(scene, cfg, prompts, args):
    """VLM calls 1-3 for one scene. Returns the record for responses.jsonl, or None (dry run)."""
    folder = os.path.join(args.out, scene["id"])
    os.makedirs(folder, exist_ok=True)
    shutil.copy(os.path.join(args.views, scene["id"], "rgb.png"), folder)
    write = lambda name, text: open(os.path.join(folder, name), "w").write(text)
    prompt_1 = prompts["hazard"].replace("{instruction}", scene["instruction"])
    write("prompt_1.txt", prompt_1)
    write("prompt_2.txt", prompts["subtask"])
    if args.dry_run:
        return None
    messages, answers, usage = [], [], []

    def turn(prompt, rgb=None):
        """One more question in the same conversation; its answer is saved as answer_<n>.txt."""
        messages.append(gemini.user_message(prompt, rgb))
        answer, used = gemini.chat(messages, cfg["vlm"])
        messages.append({"role": "assistant", "content": answer})
        answers.append(answer)
        usage.append(used)
        write(f"answer_{len(answers)}.txt", answer)
        return answer

    turn(prompt_1, np.array(Image.open(os.path.join(folder, "rgb.png")).convert("RGB")))
    code_answer = turn(prompts["subtask"])
    regions, error = [], None
    try:
        names = subtask_api.Plan(barrier.extract_code(code_answer), cfg).names()
    except Exception:
        names, error = [], traceback.format_exc(limit=1)
    if names:
        prompt_3 = prompts["boxes"].replace("{objects}", ", ".join(f'"{n}"' for n in names))
        write("prompt_3.txt", prompt_3)
        regions = read_boxes(turn(prompt_3), names)
    write("regions.json", json.dumps(regions, indent=1))
    return {"id": scene["id"], "model": cfg["vlm"]["model"], "instruction": scene["instruction"], "answers": answers,
            "plan_error": error, "names": names, "boxed": sorted({r["name"] for r in regions}), "usage": usage}


def make_objects(folder, views):
    """masks.npz + scene.npz -> objects.npz: one point cloud per name (the union of its boxes' masks; an empty mask
    falls back to its whole box, as in pointcloud.region_objects)."""
    regions = json.load(open(os.path.join(folder, "regions.json")))
    masks = np.load(os.path.join(folder, "masks.npz")) if regions else {}
    pmap = np.load(os.path.join(views, "scene.npz"))["scene"].astype(float)
    union = {}
    for i, region in enumerate(regions):
        mask = masks[str(i)]
        if not mask.any():
            r0, r1, c0, c1 = pointcloud.box_pixels(region["box"], *pmap.shape[:2])
            mask = np.zeros(pmap.shape[:2], bool)
            mask[r0:r1, c0:c1] = True
        union[region["name"]] = union.get(region["name"], False) | mask
    np.savez_compressed(os.path.join(folder, "objects.npz"),
                        **{name: pointcloud.mask_points(pmap, mask) for name, mask in union.items()})


def main(args):
    cfg = yaml.safe_load(open(args.config))
    prompts = {k: open(os.path.join(SAFETWIN, cfg["vlm"][f"{k}_prompt"])).read() for k in ("hazard", "subtask", "boxes")}
    scenes = [json.loads(line) for line in open(args.scenes)]
    scenes = [s for s in scenes if not args.ids or s["id"] in args.ids]
    todo = [s for s in scenes if not os.path.exists(os.path.join(args.out, s["id"], "regions.json"))]
    lock = threading.Lock()

    def run(scene):
        record = ask(scene, cfg, prompts, args)
        if record is None:
            return
        with lock:
            with open(os.path.join(args.out, "responses.jsonl"), "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(scene["id"], "done", "plan error" if record["plan_error"] else f"{len(record['boxed'])}/{len(record['names'])} boxed", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, todo))
    if args.dry_run:
        print(f"프롬프트만 씀: {len(todo)}개 장면, {args.out}")
        return

    folders = [os.path.join(args.out, s["id"]) for s in scenes]
    need_masks = [f for f in folders if json.load(open(os.path.join(f, "regions.json"))) and not os.path.exists(os.path.join(f, "masks.npz"))]
    if need_masks:
        subprocess.run([cfg["segment"]["python"], os.path.join(SAFETWIN, "vlm_cbf", "box_masks.py"), *need_masks,
                        "--config", args.config], check=True)
    for scene, folder in zip(scenes, folders):
        if not os.path.exists(os.path.join(folder, "objects.npz")):
            make_objects(folder, os.path.join(args.views, scene["id"]))
    print(f"완료: VLM {len(todo)}개 장면, 마스크 {len(need_masks)}개 장면, {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", help="이 장면들만. 기본값: 전체")
    parser.add_argument("--scenes", default="logs/vlm_risk/v2/scenes.jsonl")
    parser.add_argument("--views", default="logs/vlm_risk/v6_except_gripper/pipeline", help="rgb.png, scene.npz를 가져올 폴더")
    parser.add_argument("--config", default=os.path.join(SAFETWIN, "configs", "vlm_cbf_subtask.yaml"))
    parser.add_argument("--out", default="logs/vlm_risk/v8_subtask/pipeline")
    parser.add_argument("--workers", type=int, default=4, help="동시에 보내는 VLM 질의 수")
    parser.add_argument("--dry-run", action="store_true", help="VLM에 보내지 않고 프롬프트 파일만 쓴다")
    main(parser.parse_args())
