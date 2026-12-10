"""vlm_risk 실험 공통: 장면(scenes.jsonl 한 줄)을 pi05가 첫 action을 받기 직전 상태로 만든다.

eval_pi05.py와 같은 순서다: env.seed(7) → reset → set_init_state(에피소드) → 대기 10 step(DUMMY_ACTION).
SafeTwin/vlm_cbf도 여기서 import할 수 있게 sys.path에 넣는다.
"""
import os
import sys

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

PAPER_CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAFETWIN = os.path.join(PAPER_CODE, "SafeTwin")
sys.path.insert(0, SAFETWIN)

DUMMY_ACTION = [0.0] * 6 + [-1.0]  # eval_pi05.py와 같다
ENV_RESOLUTION = 256  # 정책 입력 해상도. VLM용 512는 vlm_cbf.libero_camera.render_view로 따로 렌더한다.
NUM_STEPS_WAIT = 10  # eval_pi05.py --num-steps-wait 기본값
SEED = 7  # eval_pi05.py --seed 기본값


def first_frame_env(scene):
    bench = benchmark.get_benchmark_dict()[scene["suite"]]()
    level, task_id = scene["level"], scene["task_id"]
    env = OffScreenRenderEnv(
        bddl_file_name=bench.get_task_bddl_file_path(level, task_id),
        camera_heights=ENV_RESOLUTION,
        camera_widths=ENV_RESOLUTION,
    )
    env.seed(SEED)
    env.reset()
    env.set_init_state(bench.get_task_init_states(level, task_id)[scene["episode"]])
    for _ in range(NUM_STEPS_WAIT):
        env.step(DUMMY_ACTION)
    return env
