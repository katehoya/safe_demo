"""Each tracked object's points, kept in the object's own frame and accumulated over the chunks (cfg subtask.accumulate),
so the surfaces the camera saw earlier stay when they are hidden (e.g. the side of a bottle behind the held mug).
The object's pose is found every chunk by ICP; there is no grasp moment to match (12/02, the user's idea).

Every chunk (SafetyFilter.update_points), with the object's new points from its SAM2 mask:
  two guesses of the pose: the object stayed, or it moved with the EEF since the last chunk. ICP corrects each from the
  new points ("stayed", "moved"). The object held.py says is held also has the "moved" guess as it is ("followed": fixed
  to the gripper). The default is "followed" for the held object, else "stayed"; another fit wins only if it is better
  by WIN (a flat or round object fits both about equally when the EEF moved along it, and then it should stay; ICP alone
  turned a held, nearly round moka pot about 50° about its axis when its handle was hidden, FSHOA v10; over the 49 held
  periods of v10 the largest error after the grasp was 6.7 cm at the median with ICP alone and 1.3 cm fixed to the
  gripper, outputs/vlm_cbf_tests/held_follow_check.txt). Too few new points (hidden): the
  "moved" guess for the held object, else "stayed". Still off by more than RESET: it moved in a way no guess could
  follow, so its points restart from the new ones (as without accumulation; no ghost of the old place). Then the new
  points are added, at most one per pointcloud.VOXEL cube (the oldest kept).
With fixed (cfg subtask.fixed_shape, 12/23, the user's idea): the shape stays the first one (the first image's points
and the hidden part of its SAM3D mesh, safety_filter.load_shapes); every chunk ICP only poses it as above (no points
added), and the object is that posed shape plus this chunk's new points. Off by more than RESET, the shape restarts from
this chunk's points as above (without it an object that moved over PAIR in one chunk never came back: 57 chunks of a
knocked cone, LIBERO-Safety/logs/mesh1223_check/compare_tracks.txt). Accumulated points kept wrong points
forever: mask pixels of another object or the background, and the old place of an object that moved while most of its
points still fit (LIBERO-Safety/logs/vlmcode1221_check/fake_causes2.txt).
Checked with the true masks on TSA L0-4 v8 (outputs/vlm_cbf_tests/episode_why/accumulate_check.py, icp column):
at the first contact the mug-bottle distance is 0.7 cm (0.6 with the true poses, 6.5 with only the visible surfaces).
"""
import numpy as np
from scipy.spatial import cKDTree

from vlm_cbf import pointcloud

MIN_POINTS = 30   # new points below which the object counts as hidden
PAIR = 0.02       # m, ICP pairs farther apart are not used
RESET = 0.01      # m, mean distance of the new points to the object after ICP above which its points restart
WIN = 0.002       # m, how much better another fit than the default has to be


def follow(pos, rot, then, now):
    """Pose (pos, rot) moved as the EEF moved from pose then to pose now (each (position, rotation))."""
    turn = now[1] @ then[1].T
    return now[0] + turn @ (pos - then[0]), turn @ rot


def icp(points, model, pos, rot, iters=20):
    """Pose (pos, rot) of the object frame corrected so that the world points lie on the model (object frame points),
    and the mean distance of the points to the model then (each capped at PAIR)."""
    tree = cKDTree(model)
    for _ in range(iters):
        local = (points - pos) @ rot
        d, i = tree.query(local)
        pair = d < PAIR
        if pair.sum() < 3:
            break
        a, b = local[pair], model[i[pair]]
        u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        turn = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T  # b ≈ turn a + shift (Kabsch)
        shift = b.mean(0) - turn @ a.mean(0)
        rot = rot @ turn.T
        pos = pos - rot @ shift
    return pos, rot, float(np.minimum(tree.query((points - pos) @ rot)[0], PAIR).mean())


class TrackedObject:
    def __init__(self, points, fixed=False):
        """points: the object's world points at the episode start; the object frame is the world frame then.
        fixed: keep this shape and add this chunk's points only for this chunk (cfg subtask.fixed_shape)."""
        self.local, self.pos, self.rot = pointcloud.thin(np.asarray(points).reshape(-1, 3)), np.zeros(3), np.eye(3)
        self.eef, self.note, self.misses, self.fixed = None, "", {}, fixed
        self.shown = self.local  # the points update() returned last, in the object frame (cloud_log.py)

    def update(self, points, eef, held):
        """points: the new world points (maybe none), eef: EEF (position, rotation) now, held: held.py says the robot
        holds this object. Returns the object's world points now."""
        stay = self.pos, self.rot
        moved = stay if self.eef is None else follow(*stay, self.eef, eef)
        self.eef, self.misses = eef, {}
        if not len(self.local) or len(points) < MIN_POINTS:
            self.pos, self.rot = moved if held else stay
            self.note = "hidden" if len(self.local) else "new"
        else:
            fits = {"stayed": icp(points, self.local, *stay), "moved": icp(points, self.local, *moved)}
            if held:
                fits["followed"] = (*moved, icp(points, self.local, *moved, iters=0)[2])
            default = "followed" if held else "stayed"
            best = min(fits, key=lambda k: fits[k][2])
            self.note = best if fits[best][2] < fits[default][2] - WIN else default
            self.pos, self.rot, miss = fits[self.note]
            self.misses = {k: f[2] for k, f in fits.items()}  # for checking the choice
            if miss > RESET:
                self.local, self.note = np.empty((0, 3)), self.note + ", restarted"
        new = (np.asarray(points).reshape(-1, 3) - self.pos) @ self.rot
        if self.fixed:
            if not len(self.local):  # restarted, or no first points: the shape starts from these
                self.local = pointcloud.thin(new)
            self.shown = pointcloud.thin(np.vstack([new, self.local]))  # this chunk's points first (kept in a shared cube)
            return self.pos + self.shown @ self.rot.T
        if len(points) >= MIN_POINTS or not len(self.local):
            self.local = pointcloud.thin(np.vstack([self.local, new]))
        self.shown = self.local
        return self.world()

    def world(self):
        return self.pos + self.local @ self.rot.T
