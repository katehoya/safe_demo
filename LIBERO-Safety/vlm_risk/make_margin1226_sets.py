"""12/26 사용자 결정: 1225 실험(prompt1225)에서 네 가지를 바꿔 600장면의 답을 만든다. 단계는 make_prompt1225_sets.py와 같고 폴더만 다르다. 답은 고치지 않는다.
바뀐 질문: 2 계획·4 판단(avoid_except_gripper 되돌림, v17_except_back), 5 메서드(v18_margin). 1 위험은 문장이 같아 1225 실험의 답을 그대로 쓴다. 2-6은 모두 새로 묻는다.
SAM3D 뒷면은 마스크가 같은 물체(IoU 0.7 이상)면 1225 실험의 것을 쓴다.

    conda activate libero_safety_aegis && python vlm_risk/make_margin1226_sets.py ask|masks|match|view|sam3d|merge|check [장면 id ...]
출력: logs/vlm_risk/v20_margin1226/. 코드는 고정 복사본 logs/margin1226_code를 쓴다."""
import shutil
import sys

import make_prompt1225_sets as P

M, W, ROOT = P.M, P.W, P.ROOT
V16, OUT = ROOT / "logs/vlm_risk/v16_prompt1225", ROOT / "logs/vlm_risk/v20_margin1226"
P.OUT = M.OUT = W.OUT = OUT
P.V15 = W.V13 = V16  # 지난 답 폴더: 첫 화면과 SAM3D 뒷면을 가져온다
M.CODE, M.CONFIG = ROOT / "logs/margin1226_code/SafeTwin", ROOT / "configs/vlm_cbf_margin1226.yaml"


def ask(ids):
    hazard = (M.CODE / "vlm_cbf/prompts/hazard_open.txt").read_text()
    for sid in ids:
        old, folder = V16 / "pipeline" / sid, OUT / "pipeline" / sid
        if not (folder / "answer_1.txt").exists():
            assert (old / "prompt_1.txt").read_text() == hazard.replace("{instruction}", P.TEXT[sid]), f"{sid}: 1번 질문이 1225 실험과 다르다"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old / "prompt_1.txt", folder / "prompt_1.txt")
            shutil.copyfile(old / "answer_1.txt", folder / "answer_1.txt")
    P.ask(ids)


if __name__ == "__main__":
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "sam3d":
        M.sam3d(rest[0])
    else:
        {"ask": ask, "masks": M.masks, "match": W.match, "view": M.view, "merge": P.merge, "check": W.check}[step](rest or M.SCENES)
