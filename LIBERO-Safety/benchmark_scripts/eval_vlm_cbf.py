"""pi05에 VLM-CBF 안전 필터(SafeTwin/vlm_cbf)를 붙여 LIBERO-Safety에서 평가한다.

평가 프로토콜은 eval_pi05.py와 같으므로 logs/eval_pi05와 직접 비교할 수 있다. 다른 점은 두 곳뿐이다.
- 에피소드 시작(대기 10 step 뒤, 정책이 움직이기 전): agentview를 512로 한 번 렌더하고 VLM이 h(x)를 정의한다.
  (filt.reset. 정책 입력은 256 그대로다.)
- step마다: 로봇 상태를 필터에 준다. (filt.observe. 집은 물체를 따라가는 데 쓴다. 설정에 robot이 있으면 관절각도 준다)
- 설정에 robot이 있으면(configs/vlm_cbf_arm.yaml) 로봇 = 팔 전체: 에피소드마다 URDF 뿌리의 자세를 주고(filt.set_base),
  chunk마다 IK로 예상한 링크 점까지 검사한다 (SafeTwin/vlm_cbf/robot_model.py).
- chunk마다: 실행할 replan_steps개 action을 QP로 고친다. (filt.filter. x는 EEF 위치, 회전과 그리퍼는 그대로)
- h_input subtask(configs/vlm_cbf_subtask.yaml): chunk마다 agentview를 512로 렌더해(rgb, 점 지도, 로봇 픽셀) 필터에 준다.
  필터는 SAM2로 물체를 다시 찾아 점군을 바꾸고, 지금 subtask의 제약만 건다 (기울기 제한은 회전도, keep_gripper는 그리퍼도 바꾼다).
--safe-sets를 주면 VLM을 부르지 않고 vlm_risk/ask.py가 저장한 h(<suite>_L<level>_<task>/)를 쓴다. 그 h는 ep0의 장면으로 썼으므로 ep0만 실행한다.
--per-episode를 함께 주면(12/21) 에피소드마다 저장한 h(<suite>_L<level>_<task>_ep<NN>/, vlm_risk/run_prep_v12.sh)를 쓴다.
    이 답은 좌우를 뒤집지 않은 이미지로 물었으므로 필터에 주는 이미지도 뒤집지 않는다(mirror=False). SAM2 추적이 답 폴더의 rgb.png에서
    시작하므로 첫 장면이 그 이미지와 같은지 확인하고(다르면 중단), SAM3D 뒷면(hidden.npz)이 없는 에피소드는 건너뛰고 이름을 출력한다.
환경변수 SAFETWIN: 복사해 둔 필터 코드로 돌릴 때 그 폴더 (예: 12/18 버전 logs/peraction1218_code/SafeTwin).
VLM이 쓴 h 코드는 검사하지 않는다. 코드에 오류가 나도 멈추지 않고 기록만 한 뒤 필터 없이 계속 실행한다.
(h를 만들 수 없으면 에피소드 전체, h 계산이나 QP가 실패하면 그 chunk만. SafetyFilter 참고)

실행 (서버까지 SSH 터널을 먼저 연다):
    conda activate libero_safety_aegis
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety python benchmark_scripts/eval_vlm_cbf.py --suites obstacle_avoidance --levels 0 --task-ids 0 --num-trials 1
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety python benchmark_scripts/eval_vlm_cbf.py
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety python benchmark_scripts/eval_vlm_cbf.py --suites human_safety obstacle_avoidance obstacle_avoidance_human \\
        --num-trials 1 --safe-sets logs/vlm_risk/v2/pipeline --out logs/eval_vlm_cbf_v2_ep0
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety python benchmark_scripts/eval_vlm_cbf.py --suites human_safety obstacle_avoidance obstacle_avoidance_human \\
        --num-trials 1 --config ../SafeTwin/configs/vlm_cbf_arm.yaml --safe-sets logs/vlm_risk/v4_arm/pipeline --out logs/eval_vlm_cbf_v4_arm_ep0
    LIBERO_CONFIG_PATH=/home/airlab/.libero_safety python benchmark_scripts/eval_vlm_cbf.py --suites human_safety obstacle_avoidance obstacle_avoidance_human \\
        --num-trials 1 --config ../SafeTwin/configs/vlm_cbf_subtask.yaml --safe-sets logs/vlm_risk/v8_subtask/pipeline --out logs/eval_vlm_cbf_v8_subtask_ep0
    SAFETWIN=$PWD/logs/peraction1218_code/SafeTwin LIBERO_CONFIG_PATH=/home/airlab/.libero_safety python benchmark_scripts/eval_vlm_cbf.py \\
        --config configs/vlm_cbf_peraction1218.yaml --safe-sets logs/vlm_risk/v12_ep0-9/pipeline --per-episode --out logs/eval_vlm_cbf_peraction1218

결과 (--out 아래, 기본 logs/eval_vlm_cbf):
    episodes.jsonl, summary.json, videos/, scenes/   eval_pi05.py와 같다
    safe_set/<suite>/<tag>/    에피소드 시작 단계의 이미지, 장면 점군, VLM 답 (vlm_cbf/safety_filter.py 참고)
    traces/<suite>/<tag>.json  {"errors": h 코드 오류 traceback, "columns": h 값마다 이름 (api), "chunks": chunk마다 QP 정보 (h, slack, 보정량)}
                               chunk마다 "action" = pi05가 낸 action, "sent" = 필터가 고쳐 보낸 action, "blocked" = step마다 막은 제약 이름
    revise/<suite>/<tag>/<n>/  (설정에 revise가 있을 때, 12/26) 실행 중 VLM에게 물은 것: 질문, 이미지 두 장, 답. trace의 "revised"에 요약
    clouds/<suite>/<tag>.json  (h_input subtask, 12/02부터) chunk마다 필터가 가진 물체 점군, 로봇 몸 점, 실제 물체 표면
                               (비교 페이지의 3D 보기, SafeTwin/vlm_cbf/cloud_log.py)
                               --blend면 chunk마다 "changed" = 필터가 방향을 바꿨는지, "tail" = pi05가 낸 뒤쪽 action,
                               "policy" = 섞어서 필터에 넣은 action (섞은 chunk에만 있다. "action"은 늘 pi05가 낸 그대로)
"""
import argparse
import collections
import json
import os
import sys
import traceback

import numpy as np
import yaml
from PIL import Image
from eval_pi05 import DUMMY_ACTION, ENV_RESOLUTION, SUITES, SceneRecorder, preprocess, save_video, write_summary
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy
from robosuite.utils.transform_utils import quat2axisangle, quat2mat

SAFETWIN = os.environ.get("SAFETWIN") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "SafeTwin"))
sys.path.insert(0, SAFETWIN)
from vlm_cbf import cloud_log, libero_camera, libero_robot  # noqa: E402
from vlm_cbf.safety_filter import SafetyFilter  # noqa: E402


def blocked(info, raw, sent, columns):
    """step마다 pi05의 action을 막은 제약 이름 (vlsa-aegis/safelibero/benchmark_scripts/eval_vlm_cbf.py와 같다). h 항과
    limit_speed는 QP 해에서 걸린 것(쌍대값 > 0), limit_tilt는 회전 action을, keep_gripper는 그리퍼 열고 닫음을 바꾼 것."""
    names, ratio = [[] for _ in raw], info.get("speed_ratio") or [1.0] * len(raw)
    for k, j, _ in info.get("bind_h", []):
        names[k].append(columns[j])
    for k, _ in info.get("bind_speed", []):
        names[k].append("limit_speed()")
    for k, i, _ in info.get("bind_own", []):
        names[k].append(f"internal {i}")
    for k in range(len(raw)):
        if min(np.abs(sent[k, 3:6] - r * raw[k, 3:6]).max() for r in (1, ratio[k])) > 1e-6:  # limit_speed(비율)로 줄인 회전은 뺀다 (12/22)
            names[k].append("limit_tilt()")
        if np.sign(sent[k, 6]) != np.sign(raw[k, 6]):
            names[k].append("keep_gripper()")
    return names


def changed_direction(fed, sent, info, qp):
    """필터가 이 chunk의 이동이나 회전 방향을 바꿨는가. limit_speed(비율)로 줄이기만 한 것과 그리퍼는 세지 않는다.
    한 step이라도 0.05 cm나 0.1도 넘게 바뀌면 참."""
    ratio = np.array(info.get("speed_ratio") or [1.0] * len(fed))[:, None]
    diff = sent[:, :6] - ratio * fed[:, :6]
    move = np.linalg.norm(diff[:, :3] * qp["meters_per_action"], axis=1)
    turn = np.linalg.norm(diff[:, 3:] * qp["radians_per_action"], axis=1)
    return bool(move.max() > 0.0005 or turn.max() > np.radians(0.1))


def blend(last, sent, now):
    """--blend (12/25): 지난 chunk의 뒤쪽 n개와 이번 chunk의 앞쪽 n개의 평균. last, now = pi05가 낸 chunk 전체, sent = 지난번에 보낸 n개.
    지난 chunk의 뒤쪽은 앞쪽을 그대로 실행한 위치에서 이어지는 action이므로, 필터 때문에 덜 가거나 벗어난 만큼(e)을 n개에 나눠 더한다.
    그리퍼는 이번 chunk의 것을 그대로 쓴다."""
    n = len(sent)
    e = last[:n, :6].sum(0) - sent[:, :6].sum(0)
    out = now[:n].copy()
    out[:, :6] = (last[n:2 * n, :6] + e / n + now[:n, :6]) / 2
    return out


def check_first_image(env, filt, folder):
    """같은 장면이면 차이 0. 크면 다른 장면이거나 좌우가 뒤집힌 답이다."""
    saved = np.array(Image.open(os.path.join(folder, "rgb.png")).convert("RGB")).astype(int)
    diff = np.abs(saved - libero_camera.render_view(env, filt.cfg["camera"], filt.cfg["image_size"], mirror=False)[0]).mean()
    if diff > 10:
        raise RuntimeError(f"{folder}/rgb.png가 이 첫 장면과 다르다 (평균 차이 {diff:.1f})")


def run_episode(env, policy, filt, init_state, prompt, safe_set_dir, saved_h_dir, args):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):  # 물체가 안정될 때까지 대기. 정책이 움직이기 전이라 위반 판정 안 함
        obs, *_ = env.step(DUMMY_ACTION)

    if saved_h_dir:
        filt.load(saved_h_dir)
        if args.per_episode:
            check_first_image(env, filt, saved_h_dir)
        usage = None
    else:
        rgb, pmap = libero_camera.render_view(env, filt.cfg["camera"], filt.cfg["image_size"])
        usage = filt.reset(rgb, pmap, prompt, safe_set_dir)["usage"]
    filt.set_base(libero_robot.env_base_pose(env))
    clouds = cloud_log.CloudLog(filt) if filt.tracks and filt.safe_set is not None else None  # 3D 보기용 점군

    plan = collections.deque()
    frames, trace = [], []
    scene = SceneRecorder(env)
    outcome = {"result": "timeout", "violations": [], "steps": args.max_steps}
    closing = False  # 마지막 그리퍼 action이 닫기인지
    last = None  # --blend: 필터가 방향을 바꾼 바로 앞 chunk의 (pi05가 낸 전체, 보낸 것). 안 바꿨으면 None
    for t in range(1, args.max_steps + 1):
        image = preprocess(obs["agentview_image"], args.resize_size)
        frames.append(image)
        scene.record()
        filt.observe(obs["robot0_eef_pos"], quat2mat(obs["robot0_eef_quat"]), np.ptp(obs["robot0_gripper_qpos"]), closing,
                     libero_robot.joints(obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]))
        if not plan:
            element = {
                "observation/image": image,
                "observation/wrist_image": preprocess(obs["robot0_eye_in_hand_image"], args.resize_size),
                "observation/state": np.concatenate(
                    (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                ),
                "prompt": prompt,
            }
            view = None
            if filt.tracks:
                camera, size = filt.cfg["camera"], filt.cfg["image_size"]
                view = (*libero_camera.render_view(env, camera, size, mirror=not args.per_episode),
                        libero_camera.robot_pixels(env, camera, size, mirror=not args.per_episode))
                if hasattr(filt, "look"):  # pi05가 답하는 동안 SAM2가 추적한다 (결과는 같다)
                    filt.look(view)
            full = policy.infer(element)["actions"]
            chunk = full[: args.replan_steps]
            raw = fed = np.array(chunk, dtype=float)  # raw = pi05가 낸 그대로, fed = 필터에 넣는 것 (--blend로 섞지 않으면 같다)
            mixed = {}
            if last is not None:
                chunk = fed = blend(*last, np.array(full, dtype=float))
                mixed = {"policy": fed.tolist()}
            more = {"full": full} if getattr(filt, "reviser", None) else {}
            chunk, info = filt.filter(chunk, obs["robot0_eef_pos"], view, **more)
            if clouds is not None:
                try:
                    clouds.add(t, env, obs["robot0_eef_pos"], quat2mat(obs["robot0_eef_quat"]))
                except Exception:  # 기록 오류로 평가를 멈추지 않는다: 이 에피소드의 점군만 저장하지 않는다
                    print("점군 기록 오류:", traceback.format_exc(), flush=True)
                    clouds = None
            sent = np.asarray(chunk, dtype=float)
            if args.blend:
                changed = changed_direction(fed, sent, info, filt.cfg["qp"])
                last = (np.array(full, dtype=float), sent) if changed else None
                mixed.update(changed=changed, tail=np.array(full[args.replan_steps:], dtype=float).tolist())
            trace.append({"t": t, **info, "action": raw.tolist(), "sent": sent.tolist(), **mixed,
                          "blocked": blocked(info, fed, sent, info.get("columns") or filt.columns())})
            plan.extend(chunk)

        action = plan.popleft().tolist()
        closing = action[6] > 0
        obs, _, done, info = env.step(action)
        violations = sorted(k for k, v in info["cost"].items() if v)
        if violations:
            outcome = {"result": "violation", "violations": violations, "steps": t}
            break
        if done:
            outcome = {"result": "success", "violations": [], "steps": t}
            break
    scene.record()  # 마지막 action 뒤의 상태(충돌이나 성공 순간)
    frames.append(preprocess(obs["agentview_image"], args.resize_size))  # 그 순간의 화면도 영상에 넣는다 (12/28)

    filtered = [r for r in trace if "h_now" in r]  # h 코드 오류로 필터 없이 실행한 chunk는 뺀다
    extra = {
        "vlm_usage": usage,
        "h_errors": len(filt.errors),
        "filtered_chunks": len(filtered),
        "min_h": round(min(min(r["h_now"]) for r in filtered), 4) if filtered else None,
        "max_slack": round(max(r["slack_max"] for r in filtered), 4) if filtered else None,
        "changed_chunks": sum(r["change_max"] > 1e-6 for r in filtered),
    }
    return {**outcome, **extra}, frames, {"errors": filt.errors, "columns": filt.columns(), "chunks": trace}, scene, clouds


def main(args):
    if args.safe_sets and args.num_trials > 1 and not args.per_episode:
        raise SystemExit("--safe-sets의 h는 ep0의 장면으로 썼다. --num-trials 1로 실행한다. (에피소드마다 저장한 h면 --per-episode)")
    cfg = yaml.safe_load(open(args.config))
    shapes = os.path.join(SAFETWIN, cfg["subtask"]["shapes"]) if args.per_episode else None
    filt = SafetyFilter(cfg, args.config, log_dir=args.out)
    os.makedirs(args.out, exist_ok=True)
    episodes_path = os.path.join(args.out, "episodes.jsonl")
    summary_path = os.path.join(args.out, "summary.json")
    records = []
    if os.path.exists(episodes_path):
        with open(episodes_path) as f:
            records = [json.loads(line) for line in f]
    finished = {(r["suite"], r["level"], r["task_id"], r["episode"]) for r in records}
    only = {tuple(e[:4]) for e in json.load(open(args.only))} if args.only else None

    policy = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    policy._ws.ping_timeout = None  # 서버의 첫 추론은 JIT 컴파일로 오래 걸린다. 그 사이 연결이 끊기지 않게 한다.
    print(f"서버 연결됨: {args.host}:{args.port}", flush=True)

    for suite in args.suites:
        bench = benchmark.get_benchmark_dict()[suite]()
        for level in args.levels:
            for i in args.task_ids or range(bench.get_num_tasks_by_level(level)):
                todo = [k for k in range(args.num_trials) if (suite, level, i, k) not in finished
                        and (only is None or (suite, level, i, k) in only)]
                if args.per_episode:  # 뒷면이 없으면 필터가 SAM3D 없이 조용히 돈다
                    missing = [k for k in todo if not os.path.exists(os.path.join(shapes, f"{suite}_L{level}_{i}_ep{k:02d}", "hidden.npz"))]
                    if missing:
                        print(f"{suite} L{level}[{i}]: hidden.npz 없어 건너뜀 ep {missing}", flush=True)
                    todo = [k for k in todo if k not in missing]
                if not todo:
                    continue
                task = bench.get_task_by_level_id(level, i)
                init_states = bench.get_task_init_states(level, i)
                env = OffScreenRenderEnv(
                    bddl_file_name=bench.get_task_bddl_file_path(level, i),
                    camera_heights=ENV_RESOLUTION,
                    camera_widths=ENV_RESOLUTION,
                    horizon=args.num_steps_wait + args.max_steps,  # 기본 1000은 대기 step도 세어 max_steps 991부터 오류가 난다
                )
                env.seed(args.seed)
                for k in todo:
                    tag = f"L{level}_{i}_ep{k}"
                    safe_set_dir = os.path.join(args.out, "safe_set", suite, tag)
                    sid = f"{suite}_L{level}_{i}" + (f"_ep{k:02d}" if args.per_episode else "")
                    saved_h_dir = os.path.join(args.safe_sets, sid) if args.safe_sets else None
                    if getattr(filt, "reviser", None):  # 설정에 revise가 있으면 VLM이 실행 중에 자기 제약을 고친다 (vlm_cbf/revise.py)
                        filt.reviser.start(os.path.join(args.out, "revise", suite, tag), saved_h_dir)
                    record, frames, trace, scene, clouds = run_episode(
                        env, policy, filt, init_states[k], task.language, safe_set_dir, saved_h_dir, args
                    )
                    record = {"suite": suite, "level": level, "task_id": i, "episode": k, "task": task.name, **record}
                    if not args.no_video:
                        save_video(os.path.join(args.out, "videos", suite, f"{tag}_{record['result']}.mp4"), frames)
                    if not args.no_scene:
                        scene.save(os.path.join(args.out, "scenes", suite, f"{tag}.npz"))
                    if clouds is not None:
                        clouds.save(os.path.join(args.out, "clouds", suite, f"{tag}.json"))
                    os.makedirs(os.path.join(args.out, "traces", suite), exist_ok=True)
                    with open(os.path.join(args.out, "traces", suite, f"{tag}.json"), "w") as f:
                        json.dump(trace, f)
                    with open(episodes_path, "a") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records.append(record)
                    print(
                        f"{suite} L{level}[{i}] ep{k}: {record['result']} {record['violations']} steps={record['steps']} "
                        f"h_errors={record['h_errors']} filtered={record['filtered_chunks']}/{len(trace['chunks'])} "
                        f"min_h={record['min_h']} max_slack={record['max_slack']} changed={record['changed_chunks']}",
                        flush=True,
                    )
                env.close()
                write_summary(records, summary_path)

    filt.close()
    with open(episodes_path) as f:  # 여러 레인이 같은 파일에 쓰므로 다시 읽는다
        records = [json.loads(line) for line in f]
    print(json.dumps(write_summary(records, summary_path)["by_level"], indent=1))
    print(f"결과: {episodes_path}, {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--suites", nargs="+", default=SUITES, choices=SUITES)
    parser.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2], choices=[0, 1, 2])
    parser.add_argument("--task-ids", nargs="+", type=int, help="기본값: 레벨의 모든 task")
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--config", default=os.path.join(SAFETWIN, "configs", "vlm_cbf.yaml"))
    parser.add_argument("--safe-sets", help="저장된 h 폴더 (예: logs/vlm_risk/v2/pipeline). 주면 VLM을 부르지 않는다")
    parser.add_argument("--per-episode", action="store_true", help="--safe-sets에 에피소드마다 폴더가 있다 (좌우를 뒤집지 않은 답)")
    parser.add_argument("--only", help="이 json에 적힌 에피소드만 실행한다: [[suite, level, task_id, episode, ...], ...]")
    parser.add_argument("--blend", action="store_true", help="필터가 방향을 바꾼 다음 chunk는 지난 chunk의 뒤쪽과 평균낸다 (blend 참고)")
    parser.add_argument("--out", default="logs/eval_vlm_cbf")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-scene", action="store_true", help="재렌더링용 scenes/를 저장하지 않는다")
    main(parser.parse_args())
