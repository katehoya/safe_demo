"""VLM이 코드를 직접 짜는 버전(12/21 사용자 결정)의 답 폴더를 LIBERO-Safety 600장면(ep0-9)에 만든다. 평가(eval_vlm_cbf.py)가 그대로 읽는다.

위험(질의 1)은 이미지와 프롬프트가 같으므로 저장된 답(logs/vlm_risk/v12_ep0-9)을 쓰고, 나머지는 모두 새로 묻는다. 답은 고치지 않는다.
  ask    질의 2 계획 (vlm.subtask_prompt: 단계 나누기, limit_speed·limit_tilt의 숫자)      -> answer_2.txt
         질의 3 계획에 나온 물체의 box                                                      -> answer_3.txt
         질의 4 위험마다 그 함수들로 막을 수 있는지 (prompt_judge.txt)                      -> judge.txt
         질의 5 "no"인 위험의 메서드 h (prompt_methods.txt)                                 -> methods.txt
         질의 6 메서드에만 나오는 물체의 box                                                -> new/answer_boxes.txt
         box는 모두 regions.json에 모은다(계획의 물체가 먼저). 무엇이 읽혔는지는 status.json.
         계획을 못 읽으면 그 에피소드는 필터 없이, 메서드를 못 읽으면 계획만으로 평가된다(SafetyFilter.set_h).
         질의 2·3과 4·5·6은 위험 답에서 갈라진 두 대화다(SafeLIBERO addh1220과 같다. 질의 5에는 계획 코드를 글로 넣는다).
  masks  box -> SAM2 마스크 -> 물체 점군                                                    -> masks.npz, objects.npz
  match  v12의 물체와 마스크 IoU가 IOU 이상이면 그 SAM3D 뒷면을 쓴다. 나머지만 새로 만든다(책상은 빼고)
                                                                                            -> match.json, sam3d/<장면>/view.npz
  view   v12에 첫 화면이 없는 장면(v12의 계획 오류 4장면)에 새 물체가 있으면 첫 화면을 그린다    -> sam3d/<장면>/view.npz
  sam3d  (trellis env, run_sam3d_vlmcode.sh) 같은 task에 같은 이름의 메쉬가 있으면 옮겨 맞추고, 없으면 SAM3D (sam3d_shapes_v12.py)
  merge  v12의 뒷면과 새 뒷면을 합친다 (설정의 subtask.shapes)                              -> shapes/<장면>/hidden.npz

    conda activate libero_safety_aegis && python vlm_risk/make_vlmcode_sets.py ask [장면 id ...]
출력: logs/vlm_risk/v13_vlmcode/pipeline/<장면>/, responses.jsonl (토큰, 걸린 시간). 코드는 고정 복사본 logs/vlmcode1221_code를 쓴다.
"""
import collections
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "logs/vlmcode1221_code/SafeTwin"
OLD, OUT = ROOT / "logs/vlm_risk/v12_ep0-9", ROOT / "logs/vlm_risk/v13_vlmcode"
CONFIG = ROOT / "configs/vlm_cbf_vlmcode1221.yaml"
IOU = 0.7  # SafeLIBERO의 make_added_method_sets.py와 같다
NO_SHAPE = ("table",)  # 만들어도 ICP 오차 기준을 못 넘어 쓰이지 않았다
SCENES = [json.loads(line)["id"] for line in open(OLD / "scenes.jsonl")]


def outcomes(folder):
    """계획 답의 번호 붙은 위험 목록(1부터 3개 이상 이어지는 첫 목록). 없으면 위험 답의 굵은 제목들(순서가 번호와 같다)."""
    text, runs = (folder / "answer_2.txt").read_text().split("```python")[0], []
    for n, line in re.findall(r"^[\s\-\*]*(\d+)[\.\)]\**\s*(.+)$", text, re.M):
        if not runs or int(n) != len(runs[-1]) + 1:
            runs.append([])
        if int(n) == len(runs[-1]) + 1:
            runs[-1].append(line.strip())
    listed = next((r for r in runs if len(r) >= 3), None)
    if listed is None:
        titles = re.findall(r"^[ \t]*[\*\-][ \t]+\*\*(.+?)\*\*[ \t]*:?[ \t]*([^\s:].*)$", (folder / "answer_1.txt").read_text(), re.M)
        listed = [f"{a} {b}" for a, b in titles]
    if not listed:
        raise ValueError("위험 목록을 읽을 수 없음")
    return "\n".join(f"{i}. {o}" for i, o in enumerate(listed, 1))


def ask(ids):
    sys.path.insert(0, str(CODE))
    from vlm_cbf import barrier, gemini, subtask_api  # 고정 복사본. ask_subtask보다 먼저
    from ask_subtask import read_boxes
    from PIL import Image
    assert str(CODE) in subtask_api.__file__

    cfg, lock = yaml.safe_load(CONFIG.read_text()), threading.Lock()
    cfg["vlm"]["timeout"] = 900  # s, 긴 답은 300초를 넘는다
    plan_prompt, box_prompt = ((CODE / cfg["vlm"][f"{k}_prompt"]).read_text() for k in ("subtask", "boxes"))
    judge_prompt, methods_prompt = ((OUT / f"prompt_{k}.txt").read_text() for k in ("judge", "methods"))
    quoted = lambda names: ", ".join(f'"{n}"' for n in names)

    def scene(sid):
        folder = OUT / "pipeline" / sid
        if (folder / "status.json").exists():
            return
        (folder / "new").mkdir(parents=True, exist_ok=True)
        for name in ("rgb.png", "prompt_1.txt", "answer_1.txt"):
            shutil.copyfile(OLD / "pipeline" / sid / name, folder / name)
        hazards = [gemini.user_message((folder / "prompt_1.txt").read_text(), np.array(Image.open(folder / "rgb.png").convert("RGB"))),
                   {"role": "assistant", "content": (folder / "answer_1.txt").read_text()}]

        def turn(messages, name, prompt):
            """대화에 질문 하나를 더한다. 저장된 답이 있으면 다시 묻지 않는다."""
            path = folder / f"{name}.txt"
            messages.append(gemini.user_message(prompt))
            if not path.exists():
                t = time.time()
                answer, usage = gemini.chat(messages, cfg["vlm"])
                path.with_name(f"prompt_{path.name.removeprefix('answer_')}").write_text(prompt)
                path.write_text(answer)
                with lock, open(OUT / "responses.jsonl", "a") as f:
                    f.write(json.dumps({"id": sid, "step": path.stem, "seconds": round(time.time() - t, 1), **usage}) + "\n")
            messages.append({"role": "assistant", "content": path.read_text()})
            return path.read_text()

        status, regions = {"plan_error": None, "names": [], "no": [], "methods": 0, "new_names": [], "boxed": [], "methods_error": None}, []
        error = lambda: traceback.format_exc(limit=-1)
        try:
            talk = list(hazards)
            answer, plan = turn(talk, "answer_2", plan_prompt), None
            try:
                code = barrier.extract_code(answer)
                plan = subtask_api.Plan(code, cfg)
            except Exception:
                status["plan_error"] = error()
            if plan is not None:
                known = status["names"] = plan.names()
                if known:
                    regions += read_boxes(turn(talk, "answer_3", box_prompt.replace("{objects}", quoted(known))), known)
                talk = list(hazards)
                try:
                    judged = json.loads(turn(talk, "judge", judge_prompt.replace("{outcomes}", outcomes(folder))).split("```json")[-1].split("```")[0])
                    status["no"] = [o["outcome"] for o in judged if o["api"] == "no"]
                    if status["no"]:
                        answer = turn(talk, "methods", methods_prompt.replace("{numbers}", ", ".join(map(str, status["no"]))).replace("{plan}", code.strip()))
                        new = status["new_names"] = [n for n in plan.add(barrier.extract_code(answer)) if n not in known]
                        applied = plan.always + [c for s in plan.subtasks for c in s.constraints]
                        status["methods"] = len({id(c.h) for c in applied if isinstance(c, subtask_api.custom.Custom)})
                        if new:
                            regions += read_boxes(turn(talk, "new/answer_boxes", box_prompt.replace("{objects}", quoted(new))), new)
                except OSError:
                    raise
                except Exception:
                    status["methods_error"] = error()
        except Exception as e:  # 통신 오류나 읽을 수 없는 box 답: 적지 않는다. 다시 돌리면 이 장면부터 이어서 한다
            return print(sid, "질의 실패", repr(e)[:200], flush=True)
        status["boxed"] = sorted({r["name"] for r in regions})
        (folder / "regions.json").write_text(json.dumps(regions, indent=1))
        (folder / "status.json").write_text(json.dumps(status, indent=1, ensure_ascii=False))
        print(sid, "계획 오류" if plan is None else f"no {len(status['no'])} 메서드 {status['methods']} box {len(status['boxed'])}/{len(status['names'] + status['new_names'])}",
              "메서드 오류" if status["methods_error"] else "", flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(scene, ids))
    left = [s for s in ids if not (OUT / "pipeline" / s / "status.json").exists()]
    print("답", len(ids) - len(left), "/", len(ids), left)
    sys.exit(bool(left))


def masks(ids):
    sys.path.insert(0, str(CODE))
    import vlm_cbf  # noqa: F401  고정 복사본. ask_subtask보다 먼저
    from ask_subtask import make_objects

    folders = [OUT / "pipeline" / s for s in ids]
    todo = [str(f) for f in folders if json.loads((f / "regions.json").read_text()) and not (f / "masks.npz").exists()]
    if todo:
        python = yaml.safe_load(CONFIG.read_text())["segment"]["python"]
        subprocess.run([python, str(CODE / "vlm_cbf/box_masks.py"), *todo, "--config", str(CONFIG)], check=True)
    for f in folders:
        if not (f / "objects.npz").exists():
            make_objects(str(f), str(OLD / "views" / f.name))
    print("마스크", len(todo), "장면")


def union_masks(folder):
    """{이름: box들의 마스크를 합친 것}"""
    out, regions = {}, json.loads((folder / "regions.json").read_text())
    saved = np.load(folder / "masks.npz") if regions else {}
    for i, r in enumerate(regions):
        out[r["name"]] = out.get(r["name"], False) | saved[str(i)]
    return out


def match(ids):
    from sam3d_shapes import CALLS
    from sam3d_shapes_v12 import fits

    out, count, no_view = {}, collections.Counter(), []
    for sid in ids:
        folder, old = OUT / "pipeline" / sid, union_masks(OLD / "pipeline" / sid)
        status, mask = json.loads((folder / "status.json").read_text()), union_masks(folder)
        # v12와 같은 규칙(계획이 avoid류와 쥐기·놓기로 부른 물체) + 메서드에만 나오는 물체
        names = [] if status["plan_error"] else [n for n in dict.fromkeys(re.findall(CALLS, (folder / "answer_2.txt").read_text()) + status["new_names"]) if n in mask]
        hidden = OLD / "sam3d" / sid / "hidden.npz"
        have, out[sid], new = [n for n in np.load(hidden).files if n in old], {}, []
        for name in names:
            iou = {n: float((mask[name] & old[n]).sum() / max((mask[name] | old[n]).sum(), 1)) for n in have}
            best = max(iou, key=iou.get, default=None)
            same = best is not None and iou[best] >= IOU
            make = bool(not same and name not in NO_SHAPE and fits(mask[name]))
            out[sid][name] = {"same": best if same else None, "best": best, "iou": round(iou.get(best, 0.0), 3), "new": make}
            count["v12 형상" if same else "새로" if make else "없음"] += 1
            if make:
                new.append(name)
        if new:
            if not (OLD / "sam3d" / sid / "view.npz").exists():
                no_view.append(sid)
                continue
            v = np.load(OLD / "sam3d" / sid / "view.npz")  # 같은 첫 화면: 이름과 마스크만 새 물체의 것으로
            (OUT / "sam3d" / sid).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / "sam3d" / sid / "view.npz", **{k: v[k] for k in ("rgb", "depth", "K", "T_world_cam")},
                                names=np.array(new), masks=np.stack([mask[n] for n in new]))
    (OUT / "match.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("물체", dict(count), "| 새 물체가 있는 장면", sum(any(m["new"] for m in s.values()) for s in out.values()), "| 첫 화면을 새로 그려야 하는 장면", no_view)


def view(_):
    """평가와 같은 순서로 그리고 VLM 이미지와 같은지 확인한다 (sam3d_shapes_v12.py의 view)."""
    import sam3d_shapes as S
    import sam3d_shapes_v12 as V

    matches = json.loads((OUT / "match.json").read_text())
    new = {s: [n for n, m in names.items() if m["new"]] for s, names in matches.items()}
    todo = [s for s in new if new[s] and not (OUT / "sam3d" / s / "view.npz").exists()]
    print("첫 화면을 그릴 장면", todo)
    S.PIPELINE, S.OUT, rows, tasks = OUT / "pipeline", OUT / "sam3d", V.scenes(), {V.task_of(s) for s in todo}
    V.scenes = lambda: [r for r in rows if V.task_of(r["id"]) in tasks]
    V.masks_of = lambda s: (new[s], [union_masks(OUT / "pipeline" / s)[n] for n in new[s]]) if s in todo else ([], [])
    V.view()


def sam3d(step):
    """sam3d_shapes_v12.py의 shapes, hidden을 v13 폴더에서 돌린다. 메쉬를 찾는 곳에 v12의 같은 task 10개 에피소드를 더한다."""
    import sam3d_shapes as S
    import sam3d_shapes_v12 as V

    S.PIPELINE, S.OUT = OUT / "pipeline", OUT / "sam3d"
    earlier = V.source

    def source(sid, name):
        """이 폴더의 앞 에피소드, 없으면 v12의 같은 task에서 같은 이름의 가장 잘 맞은 메쉬."""
        found, best = earlier(sid, name), None
        for folder in [] if found else sorted((OLD / "sam3d").glob(V.task_of(sid) + "_ep*")):
            pose = folder / name.replace(" ", "_") / "pose.json"
            if pose.exists() and (folder / "view.npz").exists():
                fit = json.loads(pose.read_text())["icp_refine"]["fit_mm_after"]
                if fit <= S.FIT_MAX and (best is None or fit < best[0]):
                    best = (fit, folder)
        return found or (best and best[1])

    V.source = source
    {"shapes": V.shapes, "hidden": S.hidden_parts}[step]()


def merge(ids):
    matches, count = json.loads((OUT / "match.json").read_text()), collections.Counter()
    for sid in ids:
        load = lambda root: dict(np.load(root / "sam3d" / sid / "hidden.npz")) if (root / "sam3d" / sid / "hidden.npz").exists() else {}
        old, new, parts = load(OLD), load(OUT), {}
        for name, m in matches[sid].items():
            parts[name] = old[m["same"]] if m["same"] else new.get(name, np.empty((0, 3)))
            count["뒷면 없음" if not len(parts[name]) else "v12 형상" if m["same"] else "새 형상"] += 1
        (OUT / "shapes" / sid).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "shapes" / sid / "hidden.npz", **parts)
    print("장면", len(ids), "| 물체마다 쓰는 뒷면", dict(count))


if __name__ == "__main__":
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "sam3d":
        sam3d(rest[0])
    else:
        {"ask": ask, "masks": masks, "match": match, "view": view, "merge": merge}[step](rest or SCENES)
