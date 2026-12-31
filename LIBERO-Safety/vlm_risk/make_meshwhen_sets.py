"""메쉬 추적 + 세 종류 제약(when)의 답 폴더를 LIBERO-Safety 600장면에 만든다 (12/23 사용자 결정: 프롬프트는 v14_interaction 그대로).

질의 1-4는 v13_vlmcode의 답을 그대로 쓰고, 질의 5(메서드)와 6(메서드에만 나오는 물체의 box)만 새로 묻는다. 답은 고치지 않는다.
  ask    v13에 메서드 질의가 없던 29장면은 v13 그대로, 이미 물은 105장면은 v14_interaction의 답 그대로, 나머지 466장면만 묻는다
  masks  box -> SAM2 마스크 -> 물체 점군                          (make_vlmcode_sets.py와 같다)
  match  마스크 IoU가 0.7 이상인 물체가 v13에 있으면 그 SAM3D 뒷면을, 없으면 v12의 것을 쓴다. 나머지만 새로 만든다
  view, sam3d                                                      (make_vlmcode_sets.py와 같다)
  merge  위의 뒷면을 모은다 (설정의 subtask.shapes)               -> shapes/<장면>/hidden.npz
  check  600장면을 평가와 같은 방법으로 읽어 본다. 읽지 못한 답은 status.json의 기록과 같아야 한다

    conda activate libero_safety_aegis && python vlm_risk/make_meshwhen_sets.py ask [장면 id ...]
출력: logs/vlm_risk/v15_meshwhen/. 코드는 고정 복사본 logs/meshwhen1223_code를 쓴다."""
import collections
import json
import re
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

import make_vlmcode_sets as M

ROOT = M.ROOT
V12, V13, V14, OUT = M.OLD, M.OUT, ROOT / "logs/vlm_risk/v14_interaction", ROOT / "logs/vlm_risk/v15_meshwhen"
M.CODE, M.OUT, M.CONFIG = ROOT / "logs/meshwhen1223_code/SafeTwin", OUT, ROOT / "configs/vlm_cbf_meshwhen1223.yaml"
ASKED = ("rgb.png", "prompt_1.txt", "answer_1.txt", "prompt_2.txt", "answer_2.txt", "prompt_3.txt", "answer_3.txt", "prompt_judge.txt", "judge.txt")
read = lambda f: json.loads(f.read_text())


def ask(ids):
    sys.path.insert(0, str(M.CODE))
    from vlm_cbf import barrier, gemini, subtask_api  # 고정 복사본. ask_subtask보다 먼저
    from ask_subtask import read_boxes
    from PIL import Image
    assert str(M.CODE) in subtask_api.__file__

    cfg, lock = yaml.safe_load(M.CONFIG.read_text()), threading.Lock()
    cfg["vlm"]["timeout"] = 900  # s, 긴 답은 300초를 넘는다
    methods_prompt, box_prompt = (OUT / "prompt_methods.txt").read_text(), (M.CODE / cfg["vlm"]["boxes_prompt"]).read_text()
    assert methods_prompt == (V14 / "prompt_methods.txt").read_text()

    def scene(sid):
        old, folder = V13 / "pipeline" / sid, OUT / "pipeline" / sid
        if (folder / "status.json").exists():
            return
        for source in [V14 / "pipeline" / sid] + ([] if (old / "methods.txt").exists() else [old]):
            if (source / "status.json").exists():
                return shutil.copytree(source, folder, dirs_exist_ok=True)
        (folder / "new").mkdir(parents=True, exist_ok=True)
        for f in ASKED:
            if (old / f).exists():
                shutil.copyfile(old / f, folder / f)
        text = lambda f: (folder / f).read_text()
        talk = [gemini.user_message(text("prompt_1.txt"), np.array(Image.open(folder / "rgb.png").convert("RGB"))), {"role": "assistant", "content": text("answer_1.txt")},
                gemini.user_message(text("prompt_judge.txt")), {"role": "assistant", "content": text("judge.txt")}]

        def turn(name, prompt):
            """대화에 질문 하나를 더한다. 저장된 답이 있으면 다시 묻지 않는다."""
            path = folder / f"{name}.txt"
            talk.append(gemini.user_message(prompt))
            if not path.exists():
                t = time.time()
                answer, usage = gemini.chat(talk, cfg["vlm"])
                path.with_name(f"prompt_{path.name.removeprefix('answer_')}").write_text(prompt)
                path.write_text(answer)
                with lock, open(OUT / "responses.jsonl", "a") as f:
                    f.write(json.dumps({"id": sid, "step": path.stem, "seconds": round(time.time() - t, 1), **usage}) + "\n")
            talk.append({"role": "assistant", "content": path.read_text()})
            return path.read_text()

        before = read(old / "status.json")
        status = {"plan_error": None, "names": before["names"], "no": before["no"], "methods": 0, "calls": 0, "whens": 0, "new_names": [], "methods_error": None}
        regions, new = [r for r in read(old / "regions.json") if r["name"] in before["names"]], []
        try:
            code = barrier.extract_code(text("answer_2.txt"))
            plan = subtask_api.Plan(code, cfg)
            listed = lambda: plan.always + [c for s in plan.subtasks for c in s.constraints]
            own = {id(c) for c in listed()}
            answer = turn("methods", methods_prompt.replace("{numbers}", ", ".join(map(str, before["no"]))).replace("{plan}", code.strip()))
            try:
                new = status["new_names"] = [n for n in plan.add(barrier.extract_code(answer)) if n not in before["names"]]
                added = {subtask_api.text(c): c for c in listed() if id(c) not in own}.values()
                for key, kind in (("methods", subtask_api.custom.Custom), ("calls", subtask_api.ADDED), ("whens", subtask_api.When)):
                    status[key] = sum(isinstance(c, kind) for c in added)
            except Exception:
                status["methods_error"] = traceback.format_exc(limit=-1)
            if new:
                regions += read_boxes(turn("new/answer_boxes", box_prompt.replace("{objects}", ", ".join(f'"{n}"' for n in new))), new)
        except Exception as e:  # 통신 오류나 읽을 수 없는 box 답: 적지 않는다. 다시 돌리면 이 장면부터 이어서 한다
            return print(sid, "질의 실패", repr(e)[:200], flush=True)
        status["boxed"] = sorted({r["name"] for r in regions})
        (folder / "regions.json").write_text(json.dumps(regions, indent=1))
        (folder / "status.json").write_text(json.dumps(status, indent=1, ensure_ascii=False))
        print(sid, f"메서드 {status['methods']} 호출 {status['calls']} when {status['whens']} 새 물체 {len(new)}", "메서드 오류" if status["methods_error"] else "", flush=True)

    with ThreadPoolExecutor(20) as pool:  # 기다리는 시간이 대부분이라 컴퓨터 부하는 거의 없다
        list(pool.map(scene, ids))
    left = [s for s in ids if not (OUT / "pipeline" / s / "status.json").exists()]
    print("답", len(ids) - len(left), "/", len(ids), left)
    sys.exit(bool(left))


def match(ids):
    from sam3d_shapes import CALLS
    from sam3d_shapes_v12 import fits

    out, count, no_view = {}, collections.Counter(), []
    for sid in ids:
        folder = OUT / "pipeline" / sid
        status, mask = read(folder / "status.json"), M.union_masks(folder)
        names = [] if status.get("plan_error") else [n for n in dict.fromkeys(re.findall(CALLS, (folder / "answer_2.txt").read_text()) + status["new_names"]) if n in mask]
        earlier, out[sid], new = {}, {}, []
        for root, hidden in ((V13, V13 / "shapes" / sid / "hidden.npz"), (V12, V12 / "sam3d" / sid / "hidden.npz")):
            masks = M.union_masks(root / "pipeline" / sid) if hidden.exists() else {}
            earlier[root.name] = {n: masks[n] for n in (np.load(hidden).files if hidden.exists() else []) if n in masks}
        for name in names:
            found = None
            for root, masks in earlier.items():  # v13 먼저
                iou = {n: float((mask[name] & m).sum() / max((mask[name] | m).sum(), 1)) for n, m in masks.items()}
                best = max(iou, key=iou.get, default=None)
                if found is None and best is not None and iou[best] >= M.IOU:
                    found = {"from": root, "same": best, "iou": round(iou[best], 3), "new": False}
            make = found is None and name not in M.NO_SHAPE and bool(fits(mask[name]))
            out[sid][name] = found or {"from": None, "same": None, "iou": 0.0, "new": make}
            count[found["from"] if found else "새로" if make else "없음"] += 1
            new += [name] if make else []
        if new:
            if not (V12 / "sam3d" / sid / "view.npz").exists():
                no_view.append(sid)
                continue
            v = np.load(V12 / "sam3d" / sid / "view.npz")  # 같은 첫 화면: 이름과 마스크만 새 물체의 것으로
            (OUT / "sam3d" / sid).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / "sam3d" / sid / "view.npz", **{k: v[k] for k in ("rgb", "depth", "K", "T_world_cam")},
                                names=np.array(new), masks=np.stack([mask[n] for n in new]))
    (OUT / "match.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("물체", dict(count), "| 새 물체가 있는 장면", sum(any(m["new"] for m in s.values()) for s in out.values()), "| 첫 화면을 새로 그려야 하는 장면", no_view)


def merge(ids):
    matches, count = read(OUT / "match.json"), collections.Counter()
    for sid in ids:
        files = {"v13_vlmcode": V13 / "shapes" / sid, V12.name: V12 / "sam3d" / sid, None: OUT / "sam3d" / sid}
        have = {k: dict(np.load(f / "hidden.npz")) if (f / "hidden.npz").exists() else {} for k, f in files.items()}
        parts = {name: have[m["from"]].get(m["same"] or name, np.empty((0, 3))) for name, m in matches[sid].items()}
        for name, m in matches[sid].items():
            count["뒷면 없음" if not len(parts[name]) else m["from"] or "새 형상"] += 1
        (OUT / "shapes" / sid).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "shapes" / sid / "hidden.npz", **parts)
    print("장면", len(ids), "| 물체마다 쓰는 뒷면", dict(count))


def check(ids):
    sys.path.insert(0, str(M.CODE))
    from vlm_cbf import safety_filter
    assert str(M.CODE) in safety_filter.__file__
    cfg, bad, count = yaml.safe_load(M.CONFIG.read_text()), [], collections.Counter()
    filt = safety_filter.SafetyFilter(cfg, None)
    filt.tracks = False  # SAM2는 띄우지 않는다
    for sid in ids:
        folder, status = OUT / "pipeline" / sid, read(OUT / "pipeline" / sid / "status.json")
        filt.load(folder)
        failed, known = {e["where"] for e in filt.errors}, bool(status.get("plan_error") or (status["methods_error"] and (folder / "methods.txt").exists()))  # 위험 목록을 못 읽어 메서드를 묻지 못한 장면은 계획만 읽힌다
        count["읽지 못한 답" if failed else "읽힘"] += 1
        regions = read(folder / "regions.json")
        whole = (OUT / "shapes" / sid / "hidden.npz").exists() and (not regions or len(np.load(folder / "masks.npz").files) == len(regions))
        if bool(failed) != known or not whole:
            bad.append((sid, sorted(failed), known, whole))
    print("장면", len(ids), dict(count), "| 기록과 다른 장면", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "sam3d":
        M.sam3d(rest[0])
    else:
        {"ask": ask, "masks": M.masks, "match": match, "view": M.view, "merge": merge, "check": check}[step](rest or M.SCENES)
