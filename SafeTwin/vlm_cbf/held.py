"""Which object the gripper holds, from the robot state and the object point clouds of the first image.

Call update() every control step, and saw(names) right after those objects' points are replaced (SafetyFilter.update_points).
While the gripper is commanded to close, fingers that stopped before closing completely hold something: the object with
the largest share of its points between the fingers. Each object's points are compared with the EEF pose they were last
seen from (if they were updated since the gripper started closing; otherwise the closing-start pose, as the object had
not moved yet). The held object's points are fixed to that pose and follow the EEF until the gripper opens or closes
completely; then they stay where they were released.
(Before 12/02 the points were always fixed to the closing-start pose, though they can be seen after the object moved
with the gripper: 7.3 cm off in TSA L0-4 v8. Pose choices compared on the 33 grasps of v8_near10 ep0 with the true
object poses: outputs/vlm_cbf_tests/episode_why/held_error_scan.py. Until 12/21 the object was still chosen at the
closing-start pose: missed when the fingers stopped only after the object was lifted, 17 of the 23 objects missed in the
170 successes of SafeLIBERO peraction1218, vlsa-aegis/safelibero/logs/held_miss_check.)
EEF frame: y = direction the fingers open, z = toward the finger tips (robosuite's robot0_eef_quat).
Checked on saved rollouts: outputs/vlm_cbf_tests/held_object.py
"""
import numpy as np

ZONE_LOW, ZONE_HIGH = np.array([-0.015, -0.05, -0.045]), np.array([0.015, 0.05, 0.02])  # m, between the fingers
STOPPED = 0.0005     # m, change of the finger width over 3 steps
MIN_SHARE = 0.01     # of an object's points between the fingers, below it the object is not held (e.g. the table)
EMPTY = 0.001        # m, finger width of a completely closed gripper


class HeldObject:
    def __init__(self, safe_set, names=None):
        """names: the objects it can hold (none: all)."""
        self.safe_set, self.names = safe_set, names
        self.widths = []     # since the gripper started closing
        self.start = None    # EEF pose at that moment
        self.seen = {}       # name: EEF pose of the object's latest points update since then
        self.pose = None     # EEF pose of this step

    def update(self, pos, rot, width, closing):
        s = self.safe_set
        self.pose = (pos.copy(), rot.copy())
        if s.held is not None and (not closing or width < EMPTY):
            s.move(s.held, pos + s.held_points @ rot.T)
            s.held, s.held_points = None, np.empty((0, 3))
        if not closing:
            self.widths, self.start, self.seen = [], None, {}
            return
        if self.start is None:
            self.start = self.pose
        self.widths.append(width)
        stopped = len(self.widths) > 5 and abs(width - self.widths[-4]) < STOPPED and width > EMPTY
        if s.held is None and stopped:
            self.grasp()

    def saw(self, names):
        """These objects' points were just replaced, seen with the EEF at this step's pose."""
        if self.start is not None:
            self.seen.update(dict.fromkeys(names, self.pose))

    def grasp(self):
        local = {}  # each object's points in the EEF frame of the moment they were last seen
        for name, points in self.safe_set.objects.items():
            if self.names is None or name in self.names:
                pos, rot = self.seen.get(name, self.start)
                local[name] = (points - pos) @ rot
        share = {name: ((p > ZONE_LOW) & (p < ZONE_HIGH)).all(axis=1).mean() for name, p in local.items()}
        if not share:  # no object point clouds (e.g. the VLM gave no boxes)
            return
        name = max(share, key=share.get)
        if share[name] > MIN_SHARE:
            self.safe_set.held, self.safe_set.held_points = name, local[name]
