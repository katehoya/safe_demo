"""12/25 사용자 결정: 1번 프롬프트(white robot, 아직 아무것도 쥐지 않음)와 2번 프롬프트(avoid_except_gripper 삭제, 만져야 할 단계에는 avoid 금지)를 바꿔 600장면의 답을 모두 새로 만든다. 답은 고치지 않는다.
  plan   질의 1 위험, 2 계획, 3 계획에 나온 물체의 box (75장면 시험 때 받은 94장면의 1·2번 답은 그대로 쓴다)
  ask    plan에 이어 질의 4 판단, 5 메서드, 6 메서드에만 나오는 물체의 box
  masks, view, sam3d   make_vlmcode_sets.py와 같다
  match  마스크 IoU가 0.7 이상인 물체가 v15에 있으면 그 SAM3D 뒷면을, 없으면 v12의 것을 쓴다. 나머지만 새로 만든다
  merge  위의 뒷면을 모은다 (설정의 subtask.shapes)      check  600장면을 평가와 같은 방법으로 읽어 본다
    conda activate libero_safety_aegis && python vlm_risk/make_prompt1225_sets.py plan [장면 id ...]
출력: logs/vlm_risk/v16_prompt1225/. 코드는 고정 복사본 logs/prompt1225_code를 쓴다."""
import collections
import json
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

import make_meshwhen_sets as W

M, ROOT, read = W.M, W.ROOT, W.read
V12, V15, OUT = M.OLD, ROOT / "logs/vlm_risk/v15_meshwhen", ROOT / "logs/vlm_risk/v16_prompt1225"
M.CODE, M.OUT, M.CONFIG = ROOT / "logs/prompt1225_code/SafeTwin", OUT, ROOT / "configs/vlm_cbf_prompt1225.yaml"
W.V13, W.OUT = V15, OUT  # match, check: 지난번 답 폴더와 새 답 폴더
TEXT = {json.loads(line)["id"]: json.loads(line)["instruction"] for line in open(V12 / "scenes.jsonl")}


def ask(ids, whole=True):
    sys.path.insert(0, str(M.CODE))
    from vlm_cbf import barrier, gemini, subtask_api  # 고정 복사본. ask_subtask보다 먼저
    from ask_subtask import read_boxes
    from PIL import Image
    assert str(M.CODE) in subtask_api.__file__

    cfg, lock = yaml.safe_load(M.CONFIG.read_text()), threading.Lock()
    cfg["vlm"]["timeout"] = 900  # s, 긴 답은 300초를 넘는다
    hazard, plan_prompt, box_prompt = ((M.CODE / cfg["vlm"][f"{k}_prompt"]).read_text() for k in ("hazard", "subtask", "boxes"))
    judge_prompt, methods_prompt = ((OUT / f"prompt_{k}.txt").read_text() if whole else "" for k in ("judge", "methods"))
    quoted = lambda names: ", ".join(f'"{n}"' for n in names)

    def scene(sid):
        folder = OUT / "pipeline" / sid
        if (folder / "status.json").exists():
            return
        (folder / "new").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(V15 / "pipeline" / sid / "rgb.png", folder / "rgb.png")

        def turn(messages, name, prompt, rgb=None):
            """대화에 질문 하나를 더한다. 저장된 답이 있으면 다시 묻지 않는다."""
            path = folder / f"{name}.txt"
            messages.append(gemini.user_message(prompt, rgb))
            if not path.exists():
                t = time.time()
                answer, usage = gemini.chat(messages, cfg["vlm"])
                path.with_name(f"prompt_{path.name.removeprefix('answer_')}").write_text(prompt)
                path.write_text(answer)
                with lock, open(OUT / "responses.jsonl", "a") as f:
                    f.write(json.dumps({"id": sid, "step": path.stem, "seconds": round(time.time() - t, 1), **usage}) + "\n")
            messages.append({"role": "assistant", "content": path.read_text()})
            return path.read_text()

        status = {"plan_error": None, "names": [], "no": [], "methods": 0, "calls": 0, "whens": 0, "new_names": [], "methods_error": None}
        regions, plan, error = [], None, lambda: traceback.format_exc(limit=-1)
        try:
            hazards = []
            turn(hazards, "answer_1", hazard.replace("{instruction}", TEXT[sid]), np.array(Image.open(folder / "rgb.png").convert("RGB")))
            talk = list(hazards)
            answer = turn(talk, "answer_2", plan_prompt)
            try:
                code = barrier.extract_code(answer)
                plan = subtask_api.Plan(code, cfg)
            except Exception:
                status["plan_error"] = error()
            if plan is not None:
                known = status["names"] = plan.names()
                if known:
                    regions += read_boxes(turn(talk, "answer_3", box_prompt.replace("{objects}", quoted(known))), known)
                if not whole:
                    return print(sid, "1-3번", flush=True)
                listed = lambda: plan.always + [c for s in plan.subtasks for c in s.constraints]
                own, talk = {id(c) for c in listed()}, list(hazards)
                try:
                    judged = json.loads(turn(talk, "judge", judge_prompt.replace("{outcomes}", M.outcomes(folder))).split("```json")[-1].split("```")[0])
                    status["no"] = [o["outcome"] for o in judged if o["api"] == "no"]
                    if status["no"]:
                        answer = turn(talk, "methods", methods_prompt.replace("{numbers}", ", ".join(map(str, status["no"]))).replace("{plan}", code.strip()))
                        new = [n for n in plan.add(barrier.extract_code(answer)) if n not in known]
                        added = {subtask_api.text(c): c for c in listed() if id(c) not in own}.values()
                        for key, kind in (("methods", subtask_api.custom.Custom), ("calls", subtask_api.ADDED), ("whens", subtask_api.When)):
                            status[key] = sum(isinstance(c, kind) for c in added)
                        status["new_names"] = new
                        if new:
                            regions += read_boxes(turn(talk, "new/answer_boxes", box_prompt.replace("{objects}", quoted(new))), new)
                except OSError:
                    raise
                except Exception:
                    status["methods_error"] = error()
            elif not whole:
                return print(sid, "1-2번, 계획 오류", flush=True)
        except Exception as e:  # 통신 오류나 읽을 수 없는 box 답: 적지 않는다. 다시 돌리면 이 장면부터 이어서 한다
            return print(sid, "질의 실패", repr(e)[:200], flush=True)
        status["boxed"] = sorted({r["name"] for r in regions})
        (folder / "regions.json").write_text(json.dumps(regions, indent=1))
        (folder / "status.json").write_text(json.dumps(status, indent=1, ensure_ascii=False))
        print(sid, "계획 오류" if plan is None else f"no {len(status['no'])} 메서드 {status['methods']} 호출 {status['calls']} when {status['whens']}", "메서드 오류" if status["methods_error"] else "", flush=True)

    with ThreadPoolExecutor(20) as pool:  # 기다리는 시간이 대부분이라 컴퓨터 부하는 거의 없다
        list(pool.map(scene, ids))
    done = "status.json" if whole else "answer_2.txt"
    left = [s for s in ids if not (OUT / "pipeline" / s / done).exists()]
    print("답", len(ids) - len(left), "/", len(ids), left)
    sys.exit(bool(left))


def merge(ids):
    matches, count = read(OUT / "match.json"), collections.Counter()
    for sid in ids:
        files = {V15.name: V15 / "shapes" / sid, V12.name: V12 / "sam3d" / sid, None: OUT / "sam3d" / sid}
        have = {k: dict(np.load(f / "hidden.npz")) if (f / "hidden.npz").exists() else {} for k, f in files.items()}
        parts = {name: have[m["from"]].get(m["same"] or name, np.empty((0, 3))) for name, m in matches[sid].items()}
        for name, m in matches[sid].items():
            count["뒷면 없음" if not len(parts[name]) else m["from"] or "새 형상"] += 1
        (OUT / "shapes" / sid).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "shapes" / sid / "hidden.npz", **parts)
    print("장면", len(ids), "| 물체마다 쓰는 뒷면", dict(count))


if __name__ == "__main__":
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "sam3d":
        M.sam3d(rest[0])
    else:
        {"plan": lambda i: ask(i, False), "ask": ask, "masks": M.masks, "match": W.match, "view": M.view, "merge": merge, "check": W.check}[step](rest or M.SCENES)
