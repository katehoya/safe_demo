"""h_input subtask + cfg subtask.shapes (12/03): VLM이 2번 답에서 avoid, avoid_except_gripper, is_grasped, is_released로 부른 물체마다,
첫 화면 한 장으로 SAM3D 메쉬를 평가 전에 미리 만들고, 그중 카메라가 보지 못한 뒷부분만 남긴다. 필터는 그 점을 물체의 첫 점군
(관측 점)에 더하고 v9처럼 누적한다(SafeTwin/vlm_cbf/safety_filter.py load_shapes). 보이는 쪽은 실제 관측 점이 맡으므로,
점군 누적으로는 채울 수 없던 뒷면만 SAM3D의 추측으로 채운다 (v9에서 쥔 모카포트의 카메라 반대편:
SafeTwin/outputs/vlm_cbf_tests/sam3d_check/sam3d_check.txt).

세 단계 (env가 다르다):
  view         (libero_safety_aegis) 장면마다 첫 화면(평가와 같은 상태, scene_env.first_frame_env)을 512로 렌더:
               실제 카메라 방향(OpenCV)의 rgb, depth, K, 카메라 자세(world), 물체 이름마다 3번 답 box의 SAM2 마스크
               (masks.npz는 VLM이 본 이미지처럼 좌우가 뒤집혀 있어 되돌린다: vlm_cbf/libero_camera.py)
  reconstruct  (trellis env: run_sam3d_shapes.sh, run_real2twin.sh와 같은 SPCONV_ALGO=native, LIDRA_SKIP_INIT=1)
               물체마다 SAM3D(실제 depth의 pointmap을 줌) → SAM3D 자기 자세에서 ICP 한 번(pose_refine.py, n_starts 0;
               무작위 시작 회전 200개와 결과가 같고 0.4초: sam3d_check/icp_start_test.txt) → world 메쉬와 표면 점
               (pointcloud.VOXEL 간격). 이미 한 물체는 건너뛴다.
  hidden       (아무 env) 메쉬마다 숨은 부분: 첫 화면에서 카메라가 본 표면보다 MARGIN 넘게 뒤에 있는 메쉬 점 (보이는 쪽은
               관측 점이 맡고, 카메라가 비었다고 본 곳, 예를 들어 열린 전자레인지 안의 메쉬 점은 버린다).
               ICP fit이 FIT_MAX보다 나쁜 메쉬는 쓰지 않는다 (그 물체는 v9처럼 관측 점만).

실행 (저장소 루트에서):
    conda activate libero_safety_aegis && LIBERO_CONFIG_PATH=/home/airlab/.libero_safety MUJOCO_GL=egl python vlm_risk/sam3d_shapes.py view
    bash vlm_risk/run_sam3d_shapes.sh [i n]   (reconstruct, 처음 3분은 모델 불러오기, 물체당 약 40초. i n: 장면을 n개로 나눈
                                               i번째만. 한 프로세스가 GPU 15.7 GB, RAM 10 GB라 이 PC에서는 하나씩만)
    python vlm_risk/sam3d_shapes.py hidden    (몇 초)
결과: logs/vlm_risk/v8_subtask/sam3d/<장면 id>/view.npz, hidden.npz (이름 → 숨은 부분 world 점, 필터가 읽는다), hidden.json,
      <이름>/mesh_obj.glb (SAM3D 원본), mesh_world.glb, points_world.npy (표면 점), pose.json (SAM3D 자세, ICP 보고)
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAFETWIN = ROOT.parent / "SafeTwin"
PIPELINE = ROOT / "logs/vlm_risk/v8_subtask/pipeline"
OUT = ROOT / "logs/vlm_risk/v8_subtask/sam3d"
SCENES = ROOT / "logs/vlm_risk/v2/scenes.jsonl"
CAMERA, SIZE = "agentview", 512
REFINE = {"n_starts": 0, "iters": 20, "trim": 0.2, "max_points": 4000, "model_points": 20000}  # SafeTwin configs/real2twin.yaml
FIRST = ["obstacle_avoidance_L0_2", "obstacle_avoidance_human_L0_2", "obstacle_avoidance_human_L2_2"]  # v9 실패 3장면 먼저
ONLY = os.environ.get("SAM3D_ONLY", "")  # reconstruct, hidden: 이 정규식에 맞는 장면만 (12/11 SafeLIBERO ep1-9, ep0은 그대로)
CALLS = r'(?:avoid|avoid_except_gripper|is_grasped|is_released)\("([^"]+)"'
MARGIN = 0.01  # m: a mesh point is hidden only if it lies this far behind the surface the camera saw at its pixel
FIT_MAX = 3.0  # mm: a mesh whose ICP fit to the seen points is worse is not used (12/03, chosen with the true surfaces:
               # SafeTwin/outputs/vlm_cbf_tests/sam3d_threshold/; it drops the table, the microwave, background pictures)


def hidden(points, v):
    """Which mesh points (world) the camera could not see in the first image (v: view.npz): behind the surface it saw
    at their pixel by MARGIN. The others lie on that surface (the real points stand for it), in front of it (where the
    camera saw empty space, e.g. inside an open microwave) or outside the image (nothing to check them with)."""
    R, t = v["T_world_cam"][:3, :3], v["T_world_cam"][:3, 3]
    cam = (points - t) @ R
    z, (h, w) = cam[:, 2], v["depth"].shape
    u = np.round(cam[:, 0] / z * v["K"][0, 0] + v["K"][0, 2]).astype(int)
    r = np.round(cam[:, 1] / z * v["K"][1, 1] + v["K"][1, 2]).astype(int)
    inside = (z > 0) & (u >= 0) & (u < w) & (r >= 0) & (r < h)
    seen = np.full(len(points), np.inf)
    seen[inside] = v["depth"][r[inside], u[inside]]
    return z > seen + MARGIN


def shape_names(sid):
    """2번 답 코드가 avoid, avoid_except_gripper, is_grasped, is_released로 부른 이름 중 3번 답에 box가 있는 것 (코드 순서)."""
    regions = {r["name"] for r in json.loads((PIPELINE / sid / "regions.json").read_text())}
    return [n for n in dict.fromkeys(re.findall(CALLS, (PIPELINE / sid / "answer_2.txt").read_text())) if n in regions]


def view():
    sys.path.insert(0, str(ROOT / "vlm_risk"))
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map
    from scene_env import first_frame_env

    for scene in map(json.loads, open(SCENES)):
        sid = scene["id"]
        names = shape_names(sid) if (PIPELINE / sid / "regions.json").exists() else []
        if not names:
            print(f"{sid}: 메쉬를 만들 이름 없음")
            continue
        env = first_frame_env(scene)
        sim = env.sim
        rgb, depth = sim.render(height=SIZE, width=SIZE, camera_name=CAMERA, depth=True)
        rgb, depth = rgb[::-1], get_real_depth_map(sim, depth)[::-1]  # OpenCV image (libero_camera.py)
        regions = json.loads((PIPELINE / sid / "regions.json").read_text())
        masks = np.load(PIPELINE / sid / "masks.npz")
        union = [np.any([masks[str(i)] for i, r in enumerate(regions) if r["name"] == n], axis=0)[:, ::-1] for n in names]
        out = OUT / sid
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "view.npz", rgb=rgb, depth=depth, K=get_camera_intrinsic_matrix(sim, CAMERA, SIZE, SIZE),
                            T_world_cam=get_camera_extrinsic_matrix(sim, CAMERA), names=np.array(names), masks=np.stack(union))
        env.close()
        from PIL import Image
        page = np.array(Image.open(PIPELINE / sid / "rgb.png").convert("RGB"))  # the VLM's image: must be the same state
        same = float(np.abs(page.astype(int) - rgb[:, ::-1].astype(int)).mean())
        print(f"{sid}: VLM 이미지와 평균 차이 {same:.2f}, {names}", flush=True)


def load_model():
    """SAM 3D (trellis env; about 3 minutes)."""
    import torch
    import yaml
    sys.path.insert(0, str(SAFETWIN))
    from safetwin.real2twin.reconstruction import Sam3DReconstructor

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    sc = yaml.safe_load((SAFETWIN / "configs/real2twin.yaml").read_text())["sam3d"]
    return Sam3DReconstructor(sc["repo"], sc["config"], sc["seed"])


def place(mesh, v, mask, pointmap, obj, record, max_fit=np.inf):
    """mesh (trimesh, camera frame of view v) -> ICP to the object's observed points -> if the fit is at most max_fit (mm):
    obj/mesh_world.glb, points_world.npy (surface points) and pose.json ({**record, "icp_refine": report}).
    Returns the report and the number of surface points (0 if not saved)."""
    import trimesh
    sys.path.insert(0, str(SAFETWIN))
    from safetwin.real2twin import pose_refine
    from vlm_cbf import pointcloud

    dT, report = pose_refine.refine_pose(mesh, mask, pointmap, v["depth"], v["K"], REFINE)
    if report["fit_mm_after"] > max_fit:
        return report, 0
    mesh.apply_transform(v["T_world_cam"] @ dT)  # refined, world
    obj.mkdir(exist_ok=True)
    mesh.export(obj / "mesh_world.glb")
    points, _ = trimesh.sample.sample_surface_even(mesh, int(mesh.area / pointcloud.VOXEL ** 2) + 1, seed=0)
    np.save(obj / "points_world.npy", pointcloud.thin(np.asarray(points)))
    (obj / "pose.json").write_text(json.dumps({**record, "icp_refine": report}, indent=1))
    return report, len(points)


def make_mesh(model, v, mask, pointmap, obj):
    """SAM 3D for one object of view v, then place(). None if the GPU ran out of memory (the object keeps its points)."""
    import torch
    import trimesh
    from safetwin.real2twin import geometry

    try:
        res = model(v["rgb"], mask, pointmap)
    except torch.OutOfMemoryError:  # one object must not stop the rest: it keeps its first-image points
        torch.cuda.empty_cache()
        return None
    obj.mkdir(exist_ok=True)
    res["mesh"].export(obj / "mesh_obj.glb")  # as run_real2twin.py: SAM 3D's GLB, read back as one mesh
    mesh = trimesh.load(obj / "mesh_obj.glb", force="mesh", process=False)
    R, t, s = geometry.sam3d_pose_to_cam(*(res[k] for k in ("rotation", "translation", "scale")))
    mesh.vertices = mesh.vertices * s
    mesh.apply_transform(geometry.pose_matrix(R, t))  # SAM 3D's own pose, camera frame
    return place(mesh, v, mask, pointmap, obj, {"sam3d": {k: res[k].tolist() for k in ("rotation", "translation", "scale")}})


def reconstruct():
    sys.path.insert(0, str(SAFETWIN))
    from safetwin.real2twin import geometry

    model = None
    scenes = sorted((p.parent.name for p in OUT.glob("*/view.npz") if re.search(ONLY, p.parent.name)), key=lambda s: (s not in FIRST, s))
    part, parts = (int(a) for a in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1)
    scenes = scenes[part::parts]  # reconstruct i n: the i-th of n processes (GPU shared; each loads its own model)
    for sid in scenes:
        out = OUT / sid
        v = np.load(out / "view.npz")
        pointmap = geometry.depth_to_pointmap(v["depth"], v["K"])
        for name, mask in zip(v["names"], v["masks"]):
            obj = out / str(name).replace(" ", "_")
            if (obj / "pose.json").exists():
                continue
            if model is None:
                model = load_model()
            made = make_mesh(model, v, mask, pointmap, obj)
            print(f"{sid} {name}: " + ("GPU 메모리 부족, 메쉬 없음" if made is None else f"점 {made[1]}, ICP {made[0]}"), flush=True)


def hidden_parts():
    """Per scene: hidden.npz, name -> the hidden part of its mesh (empty if the mesh fits worse than FIT_MAX or failed),
    the file the filter reads (cfg subtask.shapes), and hidden.json (fit and point counts)."""
    for view_path in sorted(p for p in OUT.glob("*/view.npz") if re.search(ONLY, p.parent.name)):
        v, parts, report = np.load(view_path), {}, {}
        for name in map(str, v["names"]):
            obj = view_path.parent / name.replace(" ", "_")
            if not (obj / "pose.json").exists():
                parts[name], report[name] = np.empty((0, 3)), "메쉬 없음"
                continue
            fit = json.loads((obj / "pose.json").read_text())["icp_refine"]["fit_mm_after"]
            mesh = np.load(obj / "points_world.npy")
            parts[name] = mesh[hidden(mesh, v)] if fit <= FIT_MAX else np.empty((0, 3))
            report[name] = {"fit_mm": fit, "mesh_points": len(mesh), "hidden_points": len(parts[name])}
        np.savez_compressed(view_path.parent / "hidden.npz", **parts)
        (view_path.parent / "hidden.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
        used = [n for n, p in parts.items() if len(p)]
        print(f"{view_path.parent.name}: 숨은 부분 {len(used)}/{len(parts)} {used}", flush=True)


if __name__ == "__main__":
    {"view": view, "reconstruct": reconstruct, "hidden": hidden_parts}[sys.argv[1]]()
