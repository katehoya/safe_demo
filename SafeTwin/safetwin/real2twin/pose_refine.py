"""Refine a SAM 3D pose with the measured depth: rigid ICP from the object's depth points to its mesh.

SAM 3D gets positions roughly right but its rotations can be off by tens of degrees (20-45 deg on the
GSWorld table and blocks), beyond what one ICP run can fix. So ICP starts from many rotations and the best
result is kept. Each rotation is tried about the mesh center and about the center of the observed points:
a large, partly seen object (a table) rotated about its own center swings away from the seen part.
A result is scored by
    fit         mean distance of the observed points to the mesh (the worst `trim` share ignored)
    free space  share of the mesh in front of the observed surface: the camera would have seen it there
Only rotation and translation change; the SAM 3D scale is kept.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

FREE_SPACE_MARGIN = 0.01   # m: mesh points closer to the camera than the observed depth by more than this
FREE_SPACE_WEIGHT = 0.05   # m of score per unit share of such points (1% of the mesh costs 0.5 mm)


def refine_pose(mesh_cam, mask, pointmap, depth, K, cfg, seed=0):
    """Returns T (4x4, applied to mesh_cam in the camera frame) and a report dict."""
    rng = np.random.default_rng(seed)
    obs = pointmap[binary_erosion(mask, iterations=2) & np.isfinite(depth)]  # skip mixed pixels at the border
    obs = obs[rng.choice(len(obs), min(len(obs), cfg["max_points"]), replace=False)]
    model, _ = trimesh.sample.sample_surface(mesh_cam, cfg["model_points"], seed=seed)
    tree, center = cKDTree(model), model.mean(0)

    def score(T):
        T, dist = icp(tree, model, obs, T, cfg["iters"], cfg["trim"])
        free = free_space_violation(model @ T[:3, :3].T + T[:3, 3], depth, K)
        return dist + FREE_SPACE_WEIGHT * free, T, dist, free

    before = (icp(tree, model, obs, np.eye(4), 0, cfg["trim"])[1], free_space_violation(model, depth, K))
    rotations = np.concatenate([np.eye(3)[None], Rotation.random(cfg["n_starts"], random_state=seed).as_matrix()])
    starts = [rotation_about(R, c) for c in (center, obs.mean(0)) for R in rotations]
    best = min((score(T) for T in starts), key=lambda r: r[0])
    T = icp(tree, model, obs, best[1], 3 * cfg["iters"], cfg["trim"])[0]
    _, _, dist, free = score(T)
    angle = np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude())
    moved = np.linalg.norm(T[:3, :3] @ center + T[:3, 3] - center)  # how far the mesh center moved
    report = {"rotation_deg": round(float(angle), 2), "translation_mm": round(float(moved) * 1000, 1),
              "fit_mm_before": round(before[0] * 1000, 2), "fit_mm_after": round(float(dist) * 1000, 2),
              "free_space_before": round(before[1], 4), "free_space_after": round(float(free), 4),
              "observed_points": len(obs), "starts": len(starts)}
    return T, report


def icp(tree, model, obs, T, iters, trim):
    """Point-to-point ICP; T maps the model into the camera frame. Returns T and the trimmed mean distance."""
    for _ in range(iters):
        R, t = T[:3, :3], T[:3, 3]
        dist, idx = tree.query((obs - t) @ R)  # observed points in the model frame
        keep = dist <= np.quantile(dist, 1 - trim)
        T = kabsch(model[idx[keep]], obs[keep])
    dist, _ = tree.query((obs - T[:3, 3]) @ T[:3, :3])
    return T, float(np.sort(dist)[:int(len(dist) * (1 - trim))].mean())


def kabsch(src, dst):
    """Rigid T minimizing |T src - dst|."""
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cd - R @ cs
    return T


def rotation_about(R, center):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, center - R @ center
    return T


def free_space_violation(points, depth, K):
    """Share of the points that project into the image in front of the observed depth."""
    h, w = depth.shape
    z = points[:, 2]
    uv = points @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    observed = np.full(len(points), np.nan)
    observed[inside] = depth[v[inside], u[inside]]
    return float(np.mean(z < np.nan_to_num(observed, nan=-np.inf) - FREE_SPACE_MARGIN))
