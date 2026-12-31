"""Every chunk, the points the safety filter has, saved for the 3D view of the comparison page (make_compare_v8.py):
  - objects: the clouds avoid and the conditions use (SAM2 tracking; with cfg subtask.accumulate the ICP accumulation,
    vlm_cbf/object_track.py; the held object too). Each object's points once, in its object frame, with the chunk each
    was added and removed (accumulation only adds points; a restart removes them all; with cfg subtask.fixed_shape the
    points not used in a chunk are removed), and the object pose every chunk
  - robot: the filter's RobotModel points, once per link, and the link poses every chunk (with cfg robot)
  - truth: the true object surfaces (the simulator's collision geoms; only drawn, the filter never uses them), once per
    body in its frame, and the body poses every chunk
  - every chunk: its start step, the held object (held.py), the ICP note of every object
Numbers: points in mm as int16, chunk numbers as uint16, poses (position 3 + rotation 3x3 row by row) as float32, base64.
Used by LIBERO-Safety/benchmark_scripts/eval_vlm_cbf.py (during the evaluation, clouds/) and
outputs/vlm_cbf_tests/cloud_replay.py (from the saved states of an evaluation that did not save them).
"""
import base64
import json
from pathlib import Path

import mujoco
import numpy as np

from vlm_cbf import pointcloud

SPACING = 0.01  # m, spacing of the true surface points
SKIP = ("world", "table", "robot0", "gripper0", "mount0")  # bodies not drawn (name prefixes)
ALIVE = 65535   # "removed" chunk of a point still there


def b64(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def mm(points):
    return b64(np.round(np.asarray(points).reshape(-1, 3) * 1000), "<i2")


def poses(rows):
    """[(position (3,), rotation (3, 3))] -> base64 float32, 12 numbers each."""
    return b64([np.concatenate([p, r.ravel()]) for p, r in rows], "<f4")


def sample(tri, spacing):
    """Points on triangles (n, 3, 3), about one per spacing^2 of area (as robot_model._surface_points)."""
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    n = max(1, round(area.sum() / spacing ** 2))
    rng = np.random.default_rng(0)
    t = tri[rng.choice(len(tri), n, p=area / area.sum())]
    a, b = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    return (1 - a) * t[:, 0] + a * (1 - b) * t[:, 1] + a * b * t[:, 2]


def geom_triangles(m, g):
    """Triangles of geom g in its own frame (box or mesh; other types none)."""
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        return v[m.mesh_face[m.mesh_faceadr[k]: m.mesh_faceadr[k] + m.mesh_facenum[k]]]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
        quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        return np.array([c[[a, b, d]] for a, b, cc, d in quads] + [c[[b, cc, d]] for a, b, cc, d in quads])
    return np.empty((0, 3, 3))


def true_bodies(m, d, spacing=SPACING, skip=SKIP):
    """{body name: (body id, surface points in the body frame)} of the scene's objects, from the state now.
    spacing: m between the points, skip: body name prefixes left out."""
    out = {}
    for g in range(m.ngeom):
        name = m.body(m.geom_bodyid[g]).name
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or name.startswith(skip):
            continue
        tri = geom_triangles(m, g)
        if not len(tri):
            continue
        world = d.geom_xpos[g] + sample(tri, spacing) @ d.geom_xmat[g].reshape(3, 3).T
        b = m.geom_bodyid[g]
        out.setdefault(name, [b, []])[1].append((world - d.xpos[b]) @ d.xmat[b].reshape(3, 3))
    return {name: (b, np.vstack(p)) for name, (b, p) in out.items()}


class History:
    """Every point an object's cloud had, in the object frame, with the chunk it was added and removed."""
    def __init__(self):
        self.points, self.born, self.dead, self.alive = [], [], [], {}  # alive: voxel key -> index

    def see(self, local, k, restarted, exact=False):
        """exact: the cloud is exactly local now, so points not in it are removed (cfg subtask.fixed_shape)."""
        keys = list(map(tuple, np.round(np.asarray(local) / pointcloud.VOXEL).astype(int)))
        if restarted:
            for i in self.alive.values():
                self.dead[i] = k
            self.alive = {}
        elif exact:
            now = set(keys)
            for key in [key for key in self.alive if key not in now]:
                self.dead[self.alive.pop(key)] = k
        for p, key in zip(local, keys):
            if key not in self.alive:
                self.alive[key] = len(self.points)
                self.points.append(p); self.born.append(k); self.dead.append(ALIVE)

    def save(self):
        return {"pts": mm(self.points), "born": b64(self.born, "<u2"), "dead": b64(self.dead, "<u2")}


class CloudLog:
    def __init__(self, filt):
        """filt: the SafetyFilter of this episode, after load() or reset()."""
        self.filt = filt
        self.names = list(dict.fromkeys(filt.track_names)) or list(filt.safe_set.objects)
        self.history = {n: History() for n in self.names}
        self.object_pose = {n: [] for n in self.names}
        self.truth, self.body_pose, self.link_pose, self.chunks, self.held, self.notes = None, [], [], [], [], []

    def add(self, t, env, eef_pos, eef_rot):
        """Right after the filter updated its points at step t (SafetyFilter.filter). env: the LIBERO env now."""
        filt, s, k = self.filt, self.filt.safe_set, len(self.chunks)
        m, d = env.sim.model._model, env.sim.data._data
        if self.truth is None:
            self.truth = true_bodies(m, d)
        for n in self.names:
            track = filt.object_tracks.get(n)
            if track is not None:
                self.history[n].see(track.shown, k, "restarted" in track.note, track.fixed)
                self.object_pose[n].append((track.pos, track.rot))
            else:  # without accumulation the points are replaced every chunk (the held object's follow the EEF)
                world = eef_pos + s.held_points @ eef_rot.T if n == s.held else s.objects.get(n, np.empty((0, 3)))
                self.history[n].see(world, k, True)
                self.object_pose[n].append((np.zeros(3), np.eye(3)))
        if filt.body is not None and filt.joints is not None:
            T = filt.body.fk(filt.joints)[0]
            self.link_pose.append([(T[link][:3, 3], T[link][:3, :3]) for link in filt.body.links])
        self.body_pose.append([(d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b, _ in self.truth.values()])
        self.chunks.append(t); self.held.append(s.held)
        self.notes.append({n: tr.note for n, tr in filt.object_tracks.items()})

    def result(self):
        body = self.filt.body
        out = {"chunks": self.chunks, "held": self.held, "notes": self.notes,
               "objects": {n: {**self.history[n].save(), "pose": poses(self.object_pose[n])} for n in self.names},
               "truth": {name.removesuffix("_main"): {"pts": mm(p), "pose": poses([q[i] for q in self.body_pose])}
                         for i, (name, (_, p)) in enumerate((self.truth or {}).items())}}
        if body is not None and self.link_pose:
            out["robot"] = {"links": body.links, "pts": [mm(p) for p in body.local],
                            "pose": poses([row for rows in self.link_pose for row in rows])}
        return out

    def save(self, path, **extra):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.result(), **extra}))
        return path
