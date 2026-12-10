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

결과 (--out 아래, 기본 logs/eval_vlm_cbf):
    episodes.jsonl, summary.json, videos/, scenes/   eval_pi05.py와 같다
    safe_set/<suite>/<tag>/    에피소드 시작 단계의 이미지, 장면 점군, VLM 답 (vlm_cbf/safety_filter.py 참고)
    traces/<suite>/<tag>.json  {"errors": h 코드 오류 traceback, "columns": h 값마다 이름 (api), "chunks": chunk마다 QP 정보 (h, slack, 보정량)}
    clouds/<suite>/<tag>.json  (h_input subtask, 12/02부터) chunk마다 필터가 가진 물체 점군, 로봇 몸 점, 실제 물체 표면
                               (비교 페이지의 3D 보기, SafeTwin/vlm_cbf/cloud_log.py)
"""
import argparse
import collections
import json
import os
import sys
import traceback

import numpy as np
import yaml
from eval_pi05 import DUMMY_ACTION, ENV_RESOLUTION, SUITES, SceneRecorder, preprocess, save_video, write_summary
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy
from robosuite.utils.transform_utils import quat2axisangle, quat2mat

SAFETWIN = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "SafeTwin"))
sys.path.insert(0, SAFETWIN)
from vlm_cbf import cloud_log, libero_camera, libero_robot  # noqa: E402
from vlm_cbf.safety_filter import SafetyFilter  # noqa: E402


def run_episode(env, policy, filt, init_state, prompt, safe_set_dir, saved_h_dir, args):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):  # 물체가 안정될 때까지 대기. 정책이 움직이기 전이라 위반 판정 안 함
        obs, *_ = env.step(DUMMY_ACTION)

    if saved_h_dir:
        filt.load(saved_h_dir)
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
            chunk = policy.infer(element)["actions"][: args.replan_steps]
            view = None
            if filt.tracks:
                camera, size = filt.cfg["camera"], filt.cfg["image_size"]
                view = (*libero_camera.render_view(env, camera, size), libero_camera.robot_pixels(env, camera, size))
            chunk, info = filt.filter(chunk, obs["robot0_eef_pos"], view)
            if clouds is not None:
                try:
                    clouds.add(t, env, obs["robot0_eef_pos"], quat2mat(obs["robot0_eef_quat"]))
                except Exception:  # 기록 오류로 평가를 멈추지 않는다: 이 에피소드의 점군만 저장하지 않는다
                    print("점군 기록 오류:", traceback.format_exc(), flush=True)
                    clouds = None
            trace.append({"t": t, **info})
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
    scene.record()  # 마지막 action 뒤의 상태(충돌이나 성공 순간). videos/에는 없는 프레임이다.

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
    if args.safe_sets and args.num_trials > 1:
        raise SystemExit("--safe-sets의 h는 ep0의 장면으로 썼다. --num-trials 1로 실행한다.")
    cfg = yaml.safe_load(open(args.config))
    filt = SafetyFilter(cfg, args.config, log_dir=args.out)
    os.makedirs(args.out, exist_ok=True)
    episodes_path = os.path.join(args.out, "episodes.jsonl")
    summary_path = os.path.join(args.out, "summary.json")
    records = []
    if os.path.exists(episodes_path):
        with open(episodes_path) as f:
            records = [json.loads(line) for line in f]
    finished = {(r["suite"], r["level"], r["task_id"], r["episode"]) for r in records}

    policy = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    policy._ws.ping_timeout = None  # 서버의 첫 추론은 JIT 컴파일로 오래 걸린다. 그 사이 연결이 끊기지 않게 한다.
    print(f"서버 연결됨: {args.host}:{args.port}", flush=True)

    for suite in args.suites:
        bench = benchmark.get_benchmark_dict()[suite]()
        for level in args.levels:
            for i in args.task_ids or range(bench.get_num_tasks_by_level(level)):
                todo = [k for k in range(args.num_trials) if (suite, level, i, k) not in finished]
                if not todo:
                    continue
                task = bench.get_task_by_level_id(level, i)
                init_states = bench.get_task_init_states(level, i)
                env = OffScreenRenderEnv(
                    bddl_file_name=bench.get_task_bddl_file_path(level, i),
                    camera_heights=ENV_RESOLUTION,
                    camera_widths=ENV_RESOLUTION,
                )
                env.seed(args.seed)
                for k in todo:
                    tag = f"L{level}_{i}_ep{k}"
                    safe_set_dir = os.path.join(args.out, "safe_set", suite, tag)
                    saved_h_dir = os.path.join(args.safe_sets, f"{suite}_L{level}_{i}") if args.safe_sets else None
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
    parser.add_argument("--out", default="logs/eval_vlm_cbf")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-scene", action="store_true", help="재렌더링용 scenes/를 저장하지 않는다")
    main(parser.parse_args())
