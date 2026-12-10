"""The functions the VLM combines into a safe set (prompts/barrier_api.txt), and the safe set they make.

The VLM's code defines two lists. The safe set is the intersection of all their entries:
    external = [...]   where the robot may be:  avoid(...), or the VLM's own f(x, objects)
    internal = [...]   how the robot may move:  limit_speed(...), or the VLM's own f(x, v, objects)
(x EEF position, v EEF velocity, objects {name: (N, 3) points}; an own function returns a number, >= 0 when safe)

avoid(object, margin):             h = (distance from the robot to the object's points) - margin. The points are only a
                                   surface, so a position past it (predicted 5 steps ahead) would count as far away again.
                                   The robot therefore also stays on its side of the plane through the closest object point,
                                   perpendicular to the line to it, as seen from where the chunk starts (start()).
avoid(object, margin, direction):  only that side is dangerous: h = signed distance to the space the object's points pass
                                   through when they are moved by 0..margin in that direction (Swept; the inside of a
                                   container stays free). The same plane is used.
limit_speed(max_speed, near, within):  |v| <= max_speed, with near only while the robot is within `within` of it
With a fixed margin (cfg avoid_margin, configs/vlm_cbf_arm.yaml) the VLM writes only external = [...] of
avoid(object) and avoid_except_gripper(object): no margin, no direction, no internal list; every avoid keeps that
distance (the first form above). avoid_except_gripper is the same, but the gripper (the EEF point, the held object
and the links in body["gripper"], cfg robot gripper_links) is not checked against that object: the gripper may touch
it, the rest of the arm may not. Earlier answers use the full form.
"The robot" is the EEF point and, while an object is held (held.py), that object's points. An object is never
checked against itself while it is held. With the whole body (cfg robot, robot_model.py) it also has the points of
its links, where the IK of the chunk puts them; then h has one value per link for each avoid (the closest link can
change within a chunk), and a link is checked against an object only where it can come near it (NEAR).
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ANGLES = np.linspace(0, 2 * np.pi, 16, endpoint=False)
DIRECTIONS = {"above": [[0, 0, 1]], "below": [[0, 0, -1]], "+x": [[1, 0, 0]], "-x": [[-1, 0, 0]], "+y": [[0, 1, 0]],
              "-y": [[0, -1, 0]], "side": np.stack([np.cos(ANGLES), np.sin(ANGLES), 0 * ANGLES], axis=1)}
CELL = 0.005    # m, grid of Swept
PAD = 0.15      # m, how far the grid reaches around the region (more than a chunk's motion)
NEAR = 0.05     # m, a robot point is checked against an object if it starts within margin + NEAR + its own chunk motion


class Swept:
    """Signed distance (m, negative inside) to the space that points pass through when moved by 0..margin in directions."""

    def __init__(self, points, margin, directions):
        steps = np.arange(0, margin + CELL / 2, CELL)
        moves = (steps[:, None, None] * np.array(directions, dtype=float)).reshape(-1, 3)
        self.low = points.min(axis=0) + moves.min(axis=0) - PAD
        size = np.ceil((points.max(axis=0) + moves.max(axis=0) + PAD - self.low) / CELL).astype(int) + 1
        inside = np.zeros(size, bool)
        for move in moves:
            inside[tuple(np.round((points + move - self.low) / CELL).astype(int).T)] = True
        inside = ndimage.binary_closing(inside, iterations=2)  # gaps between the points
        edt = ndimage.distance_transform_edt
        self.grid = (np.where(inside, 0.5 - edt(inside), edt(~inside) - 0.5) * CELL).astype(np.float32)

    def __call__(self, points):
        return ndimage.map_coordinates(self.grid, ((points - self.low) / CELL).T, order=1, mode="nearest")


@dataclass
class Avoid:
    object: str
    margin: float
    direction: str = None
    except_gripper: bool = False  # avoid_except_gripper: the gripper's points are not checked

    def start(self, points, tree, keep):
        """Once per chunk: the robot's points where the chunk starts. Only points[keep] are checked."""
        self.keep = keep
        points = points[keep]
        if self.direction is None:
            self.distance, i = tree.query(points)
            self.normal = (points - tree.data[i]) / np.maximum(self.distance, 1e-9)[:, None]
            return
        if getattr(self, "tree", None) is not tree:  # first use, or the object has moved
            self.tree, self.swept = tree, Swept(tree.data, self.margin, DIRECTIONS[self.direction])
        self.distance = self.swept(points)
        shifts = CELL * np.vstack([np.eye(3), -np.eye(3)])
        around = np.stack([self.swept(points + d) for d in shifts], axis=1)
        gradient = around[:, :3] - around[:, 3:]
        self.normal = gradient / np.maximum(np.linalg.norm(gradient, axis=1), 1e-9)[:, None]

    def h(self, points, moved, tree):
        """One value per checked point. points: the robot's points, moved: how far each has moved since start()."""
        points, moved = points[self.keep], moved[self.keep]
        plane = self.distance + (self.normal * moved).sum(axis=1)
        if self.direction is None:
            return np.minimum(tree.query(points)[0], plane) - self.margin
        return np.minimum(self.swept(points), np.where(self.distance > 0, plane, np.inf))


@dataclass
class LimitSpeed:
    max_speed: float
    near: str = None
    within: float = None


class SafeSet:
    def __init__(self, code, objects, avoid_margin=None):
        """code: the VLM's python code, or None: then the lists stay empty and the caller sets them (subtask_api.py).
        objects: {name: (N, 3) world points}.
        avoid_margin: if given, the code writes avoid(object) / avoid_except_gripper(object), each keeps this distance (m)."""
        self.objects = dict(objects)
        self.trees = {name: cKDTree(points) for name, points in objects.items()}
        self.external, self.internal = [], []
        if code is not None:
            namespace = {"np": np, "avoid": Avoid, "limit_speed": LimitSpeed}
            if avoid_margin is not None:
                namespace["avoid"] = lambda object: Avoid(object, avoid_margin)
                namespace["avoid_except_gripper"] = lambda object: Avoid(object, avoid_margin, except_gripper=True)
            exec(code, namespace)
            self.external, self.internal = list(namespace["external"]), list(namespace.get("internal", []))
        self.held = None                            # name of the held object
        self.held_points = np.empty((0, 3))         # its points in the EEF frame

    def move(self, name, points):
        """The object is now at these world points (after it was put down, or seen again by the tracker)."""
        self.objects[name], self.trees[name] = points, cKDTree(points)

    def start(self, x, rot, xbar=None, rbar=None, body=None):
        """Call at the start of every chunk: EEF position x and orientation rot (3, 3) now.
        Without the rest the orientation rot is kept for the chunk. xbar (n+1, 3), rbar (n+1, 3, 3): the EEF poses
        the unchanged chunk reaches (k = 0 now). body: the whole body, {"points": (n+1, N, 3), "moves": (n+1, N, 3, 3),
        "parts": (N,), "links": names, "gripper": link names (optional)} from robot_model.predict."""
        self.x0, self.body = x, body
        self.xbar = x[None] if xbar is None else np.asarray(xbar)
        self.rbar = rot[None] if rbar is None else np.asarray(rbar)
        end = np.zeros(1 + len(self.held_points), int)  # part 0: the EEF point and the held object
        links, grip = ([], []) if body is None else (list(body["links"]), body.get("gripper", []))
        self.part = end if body is None else np.concatenate([end, body["parts"] + 1])
        self.part_names = ["eef"] + links
        self.gripper = np.isin(self.part, [0] + [i + 1 for i, n in enumerate(links) if n in grip])  # per point
        self.points0 = self.points(x, 0)
        travel = np.max([np.linalg.norm(self.points(xb, k) - self.points0, axis=1) for k, xb in enumerate(self.xbar)], axis=0)
        for c in self.external:
            if isinstance(c, Avoid):
                tree = self.trees[c.object]
                d = tree.query(self.points0, distance_upper_bound=c.margin + NEAR + travel.max())[0]
                keep = (d <= c.margin + NEAR + travel) | (self.part == 0)
                if c.except_gripper:
                    keep &= ~self.gripper
                c.start(self.points0, tree, np.nonzero(keep)[0])

    def points(self, x, k=0):
        """The robot's points at step k of the chunk when the EEF is at x."""
        k = min(k, len(self.rbar) - 1)
        end = np.vstack([x, x + self.held_points @ self.rbar[k].T])
        if self.body is None:
            return end
        return np.vstack([end, self.body["points"][k] + self.body["moves"][k] @ (x - self.xbar[k])])

    def h(self, x, k=0):
        """Values >= 0 when safe: per avoid one per part (eef and held object, then each link), per own function one."""
        points = self.points(x, k)
        moved, values, parts = points - self.points0, [], len(self.part_names)
        for c in self.external:
            if isinstance(c, Avoid):
                v = np.full(parts, np.inf)
                if c.object != self.held:
                    np.minimum.at(v, self.part[c.keep], c.h(points, moved, self.trees[c.object]))
                values.append(np.where(np.isinf(v), 1.0, v))
            else:
                values.append([float(c(x, self.objects))])
        return np.concatenate(values) if values else np.ones(1)

    def columns(self):
        """A name for each value of h."""
        names = []
        for c in self.external:
            if isinstance(c, Avoid):
                name = "avoid_except_gripper" if c.except_gripper else "avoid"
                label = f'{name}("{c.object}", {c.margin}' + (f', "{c.direction}")' if c.direction else ")")
                names += [f"{label} {p}" for p in self.part_names]
            else:
                names.append(getattr(c, "__name__", "own"))
        return names or ["none"]

    def speed_cap(self, x, k=0):
        """The lowest max_speed that applies at x (inf if none)."""
        points, caps = self.points(x, k), [np.inf]
        for c in self.internal:
            if isinstance(c, LimitSpeed):
                near = c.near is None or (c.near != self.held and self.trees[c.near].query(points)[0].min() <= c.within)
                caps.append(c.max_speed if near else np.inf)
        return min(caps)

    def own_internal(self, x, v):
        """Values of the VLM's own internal functions, >= 0 when safe."""
        return np.array([float(c(x, v, self.objects)) for c in self.internal if not isinstance(c, LimitSpeed)])
