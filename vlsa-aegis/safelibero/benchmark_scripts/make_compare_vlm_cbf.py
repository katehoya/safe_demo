"""SafeLIBERO VLM-CBF ep0(eval_vlm_cbf.py)를 pi05만 ep0(eval_pi05.py)과 에피소드마다 나란히 보는 페이지.
LIBERO-Safety/vlm_risk/make_compare_v8.py와 같은 형식(에피소드를 누르면 VLM 이미지 | pi05만 영상 | 필터 영상, subtask 타임라인,
계획, VLM 질의와 답)이고 계산은 하지 않고 옮기기만 한다. SafeLIBERO에는 없는 v8의 자료(위반 물체 분할, 답 자동 검사, 접촉 분석,
3D 점군)는 뺐다. 결과는 성공과 충돌을 따로 센다(충돌해도 에피소드는 계속, AEGIS 규약).

자료
    VLM 질의와 답      --pipeline/<장면 id>/prompt_1–3.txt, answer_1–3.txt, regions.json, masks.npz, rgb.png
    프롬프트 원본      --config의 vlm.hazard_prompt, subtask_prompt, boxes_prompt (SafeTwin 기준 경로)
    계획              answer_2의 코드를 SafeTwin vlm_cbf/subtask_api.Plan으로 실행한 것 (평가와 같은 규칙)
    실행 기록          --eval/episodes.jsonl, traces/<장면 id>.json, --baseline/episodes.jsonl (pi05만 1,600 ep 중 ep0)
                      --eval을 a+b로 쓰면 b의 장면이 a의 같은 장면을 덮는다 (12/07 box JSON 고친 2장면)
                      --aegis/episodes.jsonl (선택, eval_aegis.py: pi05 + AEGIS ep0) → 영상 칸과 표 열이 하나 더 생긴다
    영상              --baseline/videos/, --eval/videos/, --aegis/videos/ (<장면>/ep00_*.mp4, 256 px, 1 step = 1 frame, 20 fps)

결과: --out 폴더(index.html, episodes.json, summary.json, ep/, img/, vid/)와 --standalone 한 파일 HTML.

실행 (vlsa-aegis/safelibero에서, libero_safety_aegis env: SafeTwin vlm_cbf를 불러온다):
    python benchmark_scripts/make_compare_vlm_cbf.py
"""
import argparse
import base64
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAFETWIN = ROOT.parents[1] / "SafeTwin"
sys.path.insert(0, str(SAFETWIN))
from vlm_cbf import barrier, subtask_api  # noqa: E402

PAGE = Path(__file__).with_name("compare_vlm_cbf_page.html")
SHAPES_NOTE = "SAM3D 뒷면 보완(subtask.shapes)은 설정에 있지만 그 폴더에 SafeLIBERO 장면이 없어 쓰이지 않았다."


def read(folder, name):
    with open(os.path.join(folder, name)) as f:
        return f.read()


def encode(src, dst, size):
    if not os.path.exists(dst):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", f"scale={size}:{size}:flags=lanczos", "-c:v", "libx264",
                        "-crf", "30", "-preset", "slow", "-pix_fmt", "yuv420p", "-g", "20", "-movflags", "+faststart", "-an", dst], check=True)


def video(folder, scene):
    """<folder>/videos/<장면>/ep00_*.mp4 하나 (장면 = id에서 _ep00을 뺀 것)."""
    found = glob.glob(os.path.join(folder, "videos", scene, "ep00_*.mp4"))
    assert len(found) == 1, (folder, scene, found)
    return found[0]


def mask_layer(folder, path):
    """VLM box의 SAM2 마스크(box k → R, G의 비트 k)를 PNG 하나로."""
    regions = json.loads(read(folder, "regions.json"))
    masks = np.load(os.path.join(folder, "masks.npz")) if regions else {}
    bits = np.zeros((512, 512), np.uint16)
    for k in range(len(regions)):
        bits |= masks[str(k)].astype(np.uint16) << k
    Image.fromarray(np.dstack([bits & 255, bits >> 8, np.zeros_like(bits)]).astype(np.uint8)).save(path)
    return regions


def plan_of(answer, cfg):
    """2번 답의 코드 → {always: [호출], subtasks: [{what, done, constraints}]} 또는 {error}."""
    try:
        plan = subtask_api.Plan(barrier.extract_code(answer), cfg)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"always": [subtask_api.text(c) for c in plan.always],
            "subtasks": [{"what": s.what, "done": subtask_api.text(s.done) if s.done else None,
                          "constraints": [subtask_api.text(c) for c in s.constraints]} for s in plan.subtasks]}


def timeline(chunks, meters):
    """chunk마다 [시작 step(1부터), subtask, 쥔 물체, h 최솟값, 그 항, 위치 보정 m/step, 기울기°, 기울기 보정 여부, 점 없는 이름]."""
    out = []
    for c in chunks:
        t = c["t"] + 1  # trace의 t는 0부터 (LIBERO-Safety 페이지는 1부터)
        if "h_now" not in c:
            out.append([t, c.get("subtask"), c.get("held"), None, "오류로 필터 없음", None, None, False, []])
            continue
        i = int(np.argmin(c["h_now"])) if c["h_now"] else None
        h = round(c["h_now"][i], 4) if i is not None and c["h_now"][i] < 1.0 else None  # 1.0 = 검사할 점이 없음
        term = re.sub(r", [\d.]+\)", ")", c["columns"][i]) if h is not None else ""  # margin은 함수 표에 있다
        out.append([t, c["subtask"], c["held"], h, term, round(c["change_max"] * meters, 4), c.get("tilt_now"),
                    (c.get("tilt_change_max") or 0) > 1e-3, c.get("missing", [])])
    return out


def run_of(r):
    return {"success": r["success"], "collision": r["collision"], "collision_step": r["collision_step"], "steps": r["ets"]}


def note(base, flt, line, plan, steps_line):
    """원인 메모: 충돌이면 충돌 step이 든 chunk의 h, 실패면 마지막 subtask, 결과가 바뀌었으면 그 사실."""
    texts = []
    if flt["collision"]:
        c = [k for k in line if k[0] <= flt["collision_step"]][-1]
        sub = plan["subtasks"][c[1]]["what"] if c[1] is not None and c[1] < len(plan.get("subtasks", [])) else "-"
        h = f"h 최솟값 {c[3]:+.3f} m ({c[4]})" if c[3] is not None else (c[4] or "검사할 avoid 없음")
        same = f" pi05만도 충돌했다(step {base['collision_step']})." if base["collision"] else " pi05만은 충돌하지 않았다."
        texts.append(f"step {flt['collision_step']}에 장애물이 움직였다. 그 step이 든 chunk({c[0]}–{c[0] + 4}): subtask “{sub}”, {h}.{same}")
    if not flt["success"]:
        texts.append(steps_line + (" pi05만도 실패했다." if not base["success"] else ""))
    if not texts and (base["success"], base["collision"]) != (flt["success"], flt["collision"]):
        texts.append(steps_line)
    cause = "충돌" if flt["collision"] else "실패" if not flt["success"] else "결과 달라짐" if texts else None
    return {"cause": cause, "text": " ".join(texts)} if cause else None


def functions(cfg):
    """페이지의 함수 표 (설정값으로)."""
    s = cfg["subtask"]
    return [
        ["outside", 'avoid("물체")', f"로봇 몸 전체(팔 링크, 손, 손가락, 든 물체)가 그 물체의 점군에 닿지 않는다. h = 가장 짧은 거리 - margin {100 * cfg['avoid_margin']:g} cm. "
         "점군은 chunk마다 SAM2 비디오 추적 마스크로 갱신해 ICP로 맞춘 자리에 쌓는다(쥔 물체는 손에 붙여 옮긴다)."],
        ["outside", 'avoid_except_gripper("물체")', "avoid와 같지만 그리퍼(손, 두 손가락, 든 물체)는 검사하지 않는다. 집거나 놓을 곳처럼 그리퍼는 닿아야 하는 물체용."],
        ["inside", "limit_speed()", f"EEF 속도 ≤ {s['speed']} m/s (chunk의 step마다 원뿔 제약)."],
        ["inside", "limit_tilt()", f"손 기울기(처음 손 자세의 수직축이 기운 각, 수직축 둘레 회전은 자유) ≤ {s['tilt_deg']}°. step마다 원뿔 QP로 회전 action을 고친다."],
        ["inside", 'keep_gripper("open" | "closed")', "chunk의 그리퍼 명령을 열림 / 닫힘으로 덮어쓴다."],
        ["condition", 'is_grasped("물체")', "지금 그 물체를 쥐고 있거나, 이번 chunk에서 손을 닫으며 예측 자세 중 하나에서 그 물체 점의 1% 넘게 손가락 사이에 든다."],
        ["condition", 'is_released("물체")', "전에 쥔 적이 있고 지금은 쥐고 있지 않다."],
        ["condition", 'is_near("a", "b")', f"두 점군의 가장 가까운 거리 ≤ {s['near']} m (쥔 물체는 chunk 끝 예측 자세로 옮긴 점)."],
    ]


def metrics(runs):
    n = len(runs)
    return [round(100 * sum(not r["collision"] for r in runs) / n, 1), round(100 * sum(r["success"] for r in runs) / n, 1),
            round(sum(r["steps"] for r in runs) / n, 1)]


def main(args):
    cfg = yaml.safe_load(open(args.config))
    meters = max(cfg["qp"]["meters_per_action"])
    out = Path(args.out)
    for sub in ("img", "vid", "ep"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PAGE, out / "index.html")
    key = lambda r: (r["suite"], r["level"], r["task"])
    base_all = [json.loads(l) for l in open(Path(args.baseline) / "episodes.jsonl")]
    base = {key(r): r for r in base_all if r["episode"] == 0}
    runs = {}  # 장면 -> (기록, 그 기록이 있는 --eval 폴더, 그 실행의 VLM 답 폴더)
    evals = args.eval.split("+")
    pipes = args.pipeline.split("+") if "+" in args.pipeline else [args.pipeline] * len(evals)
    assert len(pipes) == len(evals), "--pipeline a+b의 폴더 수는 --eval a+b와 같아야 한다"
    for ev, pipe in zip(evals, pipes):
        runs.update({key(r): (r, Path(ev), pipe) for r in map(json.loads, open(Path(ev) / "episodes.jsonl"))})
    aegis = {key(r): r for r in map(json.loads, open(Path(args.aegis) / "episodes.jsonl")) if r["episode"] == 0} if args.aegis else {}

    records = []
    for r, ev, pipe in runs.values():
        scene = f"{r['suite']}_{r['level']}_task{r['task']}"
        sid, folder, b = f"{scene}_ep00", os.path.join(pipe, f"{scene}_ep00"), base[key(r)]
        assert b["obstacle"] == r["obstacle"], (sid, b["obstacle"], r["obstacle"])  # ep0의 초기 상태가 같다
        shutil.copyfile(os.path.join(folder, "rgb.png"), out / "img" / f"{sid}_rgb.png")
        if os.path.getmtime(os.path.join(folder, "regions.json")) > os.path.getmtime(ev / "episodes.jsonl"):
            # 실행 뒤에 box·마스크를 다시 만든 장면: 실행 때의 것을 이전 보고서(--masks-from)에서 가져온다
            assert args.masks_from, f"{sid}: regions.json이 실행보다 새롭다. 실행 때의 마스크가 든 이전 보고서를 --masks-from으로 주라"
            regions = next(e["regions"] for e in json.load(open(Path(args.masks_from) / "episodes.json")) if e["id"] == sid)
            shutil.copyfile(Path(args.masks_from) / "img" / f"{sid}_masks.png", out / "img" / f"{sid}_masks.png")
        else:
            regions = mask_layer(folder, out / "img" / f"{sid}_masks.png")
        encode(video(args.baseline, scene), str(out / "vid" / f"{sid}_base.mp4"), args.size)
        encode(video(ev, scene), str(out / "vid" / f"{sid}_filter.mp4"), args.size)

        trace = json.load(open(ev / "traces" / f"{sid}.json"))
        line = timeline(trace["chunks"], meters)
        plan = plan_of(read(folder, "answer_2.txt"), cfg)
        n_sub = len(plan.get("subtasks", []))
        reached = max((c[1] for c in line if c[1] is not None), default=0) + 1 if n_sub else 0  # n_sub + 1 = 모든 조건이 참
        last = line[-1][1] if line and line[-1][1] is not None else 0
        steps_line = ("계획이 없다." if not n_sub else
                      "마지막 chunk에서 모든 subtask의 조건이 참이었다(always만 적용)." if last >= n_sub else
                      f"마지막 chunk는 subtask {last + 1}/{n_sub} “{plan['subtasks'][last]['what']}”였다 (가장 멀리 간 subtask {reached}).")
        same50 = [x for x in base_all if key(x) == key(r)]
        flt = {**run_of(r), "timeline": line, "changed": sum(c[5] is not None and c[5] > 1e-3 for c in line), "chunks": len(line),
               "code_errors": trace["errors"]}
        records.append({
            "id": sid, "suite": r["suite"], "level": r["level"], "task": r["task"], "instruction": r["language"], "obstacle": r["obstacle"],
            "turns": [[read(folder, f"prompt_{i}.txt"), read(folder, f"answer_{i}.txt")] for i in (1, 2, 3)
                      if os.path.exists(os.path.join(folder, f"prompt_{i}.txt"))],
            "regions": regions, "plan": plan, "reached": reached,
            "base": {**run_of(b), "all": {"n": len(same50), "success": sum(x["success"] for x in same50),
                                          "collision": sum(x["collision"] for x in same50)}},
            "filter": flt, "note": note(run_of(b), flt, line, plan, steps_line),
        })
        if aegis:
            a = aegis[key(r)]
            assert a["obstacle"] == r["obstacle"], (sid, a["obstacle"], r["obstacle"])
            encode(video(args.aegis, scene), str(out / "vid" / f"{sid}_aegis.mp4"), args.size)
            records[-1]["aegis"] = {**run_of(a), **{k: a.get(k) for k in ("vlm_name", "fit_error", "points", "min_h", "active_steps", "error")}}
    records.sort(key=lambda e: (["safelibero_spatial", "safelibero_goal", "safelibero_object", "safelibero_long"].index(e["suite"]),
                                e["level"], e["task"]))

    groups = {"average": records}
    for e in records:
        groups.setdefault(e["suite"], []).append(e)
    pi05_1600 = json.load(open(Path(args.baseline) / "summary.json"))  # 우리 재현, 장면당 50 ep
    paper = json.load(open(Path(args.eval.split("+")[0]) / "summary.json"))  # paper = AEGIS 논문 (full action, 1,600 ep)
    pick = lambda d: [d[m] for m in ("CAR", "TSR", "ETS")]
    table = [[g, len(es), metrics([e["base"] for e in es]), metrics([e["filter"] for e in es]), pick(pi05_1600[g]), pick(paper[g]["paper"])]
             + ([metrics([e["aegis"] for e in es])] if aegis else []) for g, es in groups.items()]

    with open(out / "episodes.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n]\n")
    prompts = [cfg["vlm"][k] for k in ("hazard_prompt", "subtask_prompt", "boxes_prompt")]
    with open(out / "summary.json", "w") as f:
        json.dump({"table": table, "functions": functions(cfg), "model": cfg["vlm"]["model"], "meters_per_action": meters,
                   "run": {"title": args.title, "note": f"{args.note} {args.shapes_note}".strip()},
                   "prompts": [read(SAFETWIN, p) for p in prompts], "prompt_files": [os.path.basename(p) for p in prompts]}, f, ensure_ascii=False)
    for r in records:
        with open(out / "ep" / f"{r['id']}.json", "w") as f:
            json.dump(bundle(out, r["id"]), f)
    print(f"에피소드 {len(records)}개 → {out.resolve()}")
    standalone(out, args.standalone)
    print(f"한 파일 페이지 → {Path(args.standalone).resolve()} ({os.path.getsize(args.standalone) / 1e6:.1f} MB)")


def bundle(out, sid):
    """에피소드 하나의 그림과 영상 (data URI)."""
    files = {}
    for path, mime in ((f"img/{sid}_rgb.png", "image/png"), (f"img/{sid}_masks.png", "image/png"),
                       (f"vid/{sid}_base.mp4", "video/mp4"), (f"vid/{sid}_filter.mp4", "video/mp4"), (f"vid/{sid}_aegis.mp4", "video/mp4")):
        if (out / path).exists():  # aegis 영상은 --aegis가 있을 때만
            files[path] = f"data:{mime};base64," + base64.b64encode((out / path).read_bytes()).decode()
    return files


def standalone(out, path):
    """out의 .json과 에피소드 묶음을 window.REPORT_FILES에 넣은 HTML 파일 하나 (make_compare_v8.standalone과 같다)."""
    files = {p.name: json.load(open(p)) for p in sorted(out.glob("*.json"))}
    for p in sorted((out / "ep").glob("*.json")):
        files[f"ep/{p.name}"] = json.load(open(p))
    embedded = json.dumps(files, ensure_ascii=False).replace("</", "<\\/")
    page = (out / "index.html").read_text()
    Path(path).write_text('<!doctype html>\n<html lang="ko">\n<head>\n<meta charset="utf-8">\n'
                          '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n</head>\n<body>\n'
                          f"<script>window.REPORT_FILES = {embedded};</script>\n{page}\n</body>\n</html>\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "vlm_cbf_safelibero.yaml"))
    parser.add_argument("--pipeline", default="logs/vlm_cbf/pipeline", help="VLM 답 폴더 (또는 --eval a+b와 짝을 맞춘 a+b)")
    parser.add_argument("--baseline", default="logs/eval_pi05")
    parser.add_argument("--eval", default="logs/eval_vlm_cbf", help="VLM-CBF 실행 폴더 (또는 a+b)")
    parser.add_argument("--aegis", help="pi05 + AEGIS 실행 폴더 (eval_aegis.py, 예: logs/eval_aegis_gemini)")
    parser.add_argument("--size", type=int, default=384, help="영상 한 변의 픽셀 수")
    parser.add_argument("--out", default="logs/eval_vlm_cbf/compare")
    parser.add_argument("--standalone", default="logs/eval_vlm_cbf/compare_report.html")
    parser.add_argument("--title", default="SafeLIBERO VLM-CBF ep0: pi05만과 에피소드별 비교")
    parser.add_argument("--note", default="", help="이 실행의 설정을 설명하는 글 (페이지 첫 문단 끝에 붙는다)")
    parser.add_argument("--masks-from", help="실행 뒤 마스크를 다시 만든 장면에 쓸, 실행 때 마스크가 든 이전 보고서 폴더 (예: logs/eval_vlm_cbf_sam3d/compare)")
    parser.add_argument("--shapes-note", default=SHAPES_NOTE, help="SAM3D 사용 여부 문장 (기본값은 SAM3D 없이 돈 logs/eval_vlm_cbf 용)")
    main(parser.parse_args())
