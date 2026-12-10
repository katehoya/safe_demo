"""The robot's whole body for the safety filter (cfg robot): points on its collision meshes, placed by forward
kinematics, and where they will be while the EEF follows a chunk (inverse kinematics).

    body = RobotModel(cfg["robot"], urdf_path)
    body.start_episode(base)                          # world pose (4, 4) of the URDF's root link
    body.set_eef(joints, eef_pos, eef_rot)            # once per episode: where the EEF frame sits on cfg eef_link
    points, moves = body.predict(joints, xbar, rbar)  # every chunk

joints: {URDF joint name: value}. Points are sampled every cfg spacing (m) on the collision mesh (binary STL) of each
link (except cfg skip_links), in the link frame; parts[i] is the link of point i (names in links).
predict(): xbar (n+1, 3), rbar (n+1, 3, 3) are the EEF poses the chunk would reach, k = 0 now. For k > 0 the joints
are solved by IK from those of step k-1 (dq = J+ e until the pose is met); this leaves the redundant joint where
it is, which matched the robot best on saved rollouts (outputs/vlm_cbf_tests/arm_ik_check.py). Returns the world
points (n+1, N, 3) and, per point, moves[k] = d point / d EEF position (3, 3) with the EEF orientation kept,
J_point J+[:, :3]: the QP shifts the EEF a little from xbar[k] and the body follows linearly.
J+ is the damped pseudo-inverse J^T (J J^T + DAMPING^2 I)^-1: near a singular pose the plain one makes IK diverge
(outputs/vlm_cbf_tests/robot_model_diag.py).
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

IK_STEPS, IK_TOL = 50, 1e-6
DAMPING = 0.05


def _vec(text):
    return np.array([float(v) for v in text.split()])


def _origin(element):
    T = np.eye(4)
    if element is not None:
        T[:3, :3] = Rotation.from_euler("xyz", _vec(element.get("rpy", "0 0 0"))).as_matrix()
        T[:3, 3] = _vec(element.get("xyz", "0 0 0"))
    return T


def _mesh_path(urdf, name):
    """package://<pkg>/rest -> <the folder named pkg above the URDF>/rest; otherwise relative to the URDF."""
    if name.startswith("package://"):
        pkg, rest = name[len("package://"):].split("/", 1)
        return next(p for p in urdf.parents if p.name == pkg) / rest
    return urdf.parent / name


def _inverse(J):
    return J.T @ np.linalg.inv(J @ J.T + DAMPING ** 2 * np.eye(len(J)))


def _surface_points(path, spacing):
    """Points on a binary STL surface, about one per spacing^2 of area."""
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    facets = np.frombuffer(raw[84:84 + 50 * count], dtype=np.dtype([("f", "<f4", 12), ("a", "<u2")]))["f"]
    tri = facets[:, 3:].reshape(-1, 3, 3).astype(float)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    n = max(1, round(area.sum() / spacing ** 2))
    rng = np.random.default_rng(0)
    t = tri[rng.choice(len(tri), n, p=area / area.sum())]
    a, b = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    return (1 - a) * t[:, 0] + a * (1 - b) * t[:, 1] + a * b * t[:, 2]


class RobotModel:
    def __init__(self, cfg, urdf):
        urdf = Path(urdf)
        root = ET.parse(urdf).getroot()
        joints = [{"name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                   "child": j.find("child").get("link"), "T": _origin(j.find("origin")),
                   "axis": _vec(j.find("axis").get("xyz")) if j.find("axis") is not None else np.zeros(3)}
                  for j in root.findall("joint")]
        children = {j["child"] for j in joints}
        self.root = next(l.get("name") for l in root.findall("link") if l.get("name") not in children)
        self.joints, known = [], {self.root}
        while len(self.joints) < len(joints):  # parents before children
            for j in joints:
                if j["parent"] in known and j["child"] not in known:
                    self.joints.append(j); known.add(j["child"])
        self.arm, self.eef_link = list(cfg["arm_joints"]), cfg["eef_link"]
        self.gripper = list(cfg.get("gripper_links", []))  # links of the gripper (api avoid_except_gripper)

        above = {self.root: set()}  # link -> arm joints between it and the root
        for j in self.joints:
            above[j["child"]] = above[j["parent"]] | ({j["name"]} if j["name"] in self.arm else set())
        self.links, local, parts = [], [], []
        for link in root.findall("link"):
            name = link.get("name")
            for c in link.findall("collision"):
                mesh = c.find("geometry/mesh")
                if mesh is None or name in cfg.get("skip_links", []):
                    continue
                T = _origin(c.find("origin"))
                p = _surface_points(_mesh_path(urdf, mesh.get("filename")), cfg["spacing"])
                self.links.append(name); local.append(p @ T[:3, :3].T + T[:3, 3]); parts.append(np.full(len(p), len(self.links) - 1))
        self.local, self.parts = local, np.concatenate(parts)
        self.moves_with = np.array([[a in above[l] for a in self.arm] for l in self.links])  # (links, arm joints)
        self.eef_moves_with = np.array([a in above[self.eef_link] for a in self.arm])
        self.base, self.eef = np.eye(4), None

    def start_episode(self, base):
        self.base, self.eef = np.asarray(base, dtype=float), None

    def fk(self, q):
        """{link: world pose (4, 4)}, and the world axis and position of each arm joint (7, 3), (7, 3)."""
        T, axes, origins = {self.root: self.base}, {}, {}
        for j in self.joints:
            frame = T[j["parent"]] @ j["T"]
            M, v = np.eye(4), q.get(j["name"], 0.0)
            if j["type"] in ("revolute", "continuous"):
                M[:3, :3] = Rotation.from_rotvec(j["axis"] * v).as_matrix()
            elif j["type"] == "prismatic":
                M[:3, 3] = j["axis"] * v
            T[j["child"]] = frame @ M
            if j["name"] in self.arm:
                axes[j["name"]], origins[j["name"]] = frame[:3, :3] @ j["axis"], frame[:3, 3]
        return T, np.array([axes[a] for a in self.arm]), np.array([origins[a] for a in self.arm])

    def set_eef(self, q, eef_pos, eef_rot):
        T = self.fk(q)[0][self.eef_link]
        E = np.eye(4); E[:3, :3], E[:3, 3] = eef_rot, eef_pos
        self.eef = np.linalg.inv(T) @ E

    def _eef(self, T, axes, origins):
        """EEF pose (4, 4) and its Jacobian (6, arm joints)."""
        E = T[self.eef_link] @ self.eef
        J = np.vstack([np.cross(axes, E[:3, 3] - origins).T, axes.T]) * self.eef_moves_with
        return E, J

    def ik(self, q, pos, rot):
        q = dict(q)
        for _ in range(IK_STEPS):
            E, J = self._eef(*self.fk(q))
            e = np.concatenate([pos - E[:3, 3], Rotation.from_matrix(rot @ E[:3, :3].T).as_rotvec()])
            if np.linalg.norm(e) < IK_TOL:
                break
            for a, d in zip(self.arm, _inverse(J) @ e):
                q[a] += d
        return q

    def predict(self, q, xbar, rbar):
        points, moves = [], []
        for k in range(len(xbar)):
            if k:
                q = self.ik(q, xbar[k], rbar[k])
            T, axes, origins = self.fk(q)
            p = np.vstack([l @ T[n][:3, :3].T + T[n][:3, 3] for n, l in zip(self.links, self.local)])
            Jp = np.cross(axes[None], p[:, None] - origins[None]) * self.moves_with[self.parts][:, :, None]  # (N, joints, 3)
            Je = self._eef(T, axes, origins)[1]
            points.append(p); moves.append(np.einsum("njc,jd->ncd", Jp, _inverse(Je)[:, :3]))
        return np.array(points), np.array(moves)
