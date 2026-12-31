"""12/26 사용자 결정: 5번 질문(메서드)에 이미지의 축 방향(오른쪽 +y, 아래쪽 +x)을 넣어 메서드 답만 새로 받는다. 답은 고치지 않는다.
1-4번 답은 v20_margin1226의 것을 그대로 쓰고, 5번과 6번(메서드에만 나오는 물체의 box)만 묻는다. 나머지 단계는 make_prompt1225_sets.py와 같다.
SAM3D 뒷면은 마스크가 같은 물체(IoU 0.7 이상)면 v20_margin1226의 것을 쓴다.

    conda activate libero_safety_aegis && python vlm_risk/make_axes1226_sets.py ask|masks|match|view|sam3d|merge|check [장면 id ...]
출력: logs/vlm_risk/v21_axes/. 코드는 고정 복사본 logs/axes1228_code(12/28 사용자 결정: 납작한 물체를 넓히던 grow_surface를 지움)를 쓴다."""
import shutil
import sys

import make_prompt1225_sets as P

M, W, ROOT = P.M, P.W, P.ROOT
V20, OUT = ROOT / "logs/vlm_risk/v20_margin1226", ROOT / "logs/vlm_risk/v21_axes"
P.OUT = M.OUT = W.OUT = OUT
P.V15 = W.V13 = V20  # 지난 답 폴더: 첫 화면과 SAM3D 뒷면을 가져온다
M.CODE, M.CONFIG = ROOT / "logs/axes1228_code/SafeTwin", ROOT / "configs/vlm_cbf_axes1228.yaml"


def ask(ids):
    assert (OUT / "prompt_judge.txt").read_text() == (V20 / "prompt_judge.txt").read_text()
    for sid in ids:
        folder = OUT / "pipeline" / sid
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("prompt_1", "answer_1", "prompt_2", "answer_2", "prompt_3", "answer_3", "prompt_judge", "judge"):
            old = V20 / "pipeline" / sid / f"{name}.txt"
            if old.exists() and not (folder / old.name).exists():
                shutil.copyfile(old, folder / old.name)
    P.ask(ids)


if __name__ == "__main__":
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "sam3d":
        M.sam3d(rest[0])
    else:
        {"ask": ask, "masks": M.masks, "match": W.match, "view": M.view, "merge": P.merge, "check": W.check}[step](rest or M.SCENES)
