"""The VLM's own safety methods, added to its plan (subtask_api.Plan.add) for what avoid(...) etc. cannot prevent.

A method is a Python function without arguments that returns h: a number or an array, every value >= 0 when safe. It goes
into the same CBF as avoid: h_{k+1} >= (1 - gamma) h_k - slack (qp_filter.solve_with_custom), where h_k is h at the state
the robot reaches after k actions of the chunk (k = 0: now). The method gets that state from three functions (CALLS):
    point_cloud(name)  points (N, 3), world frame, m
    bbox(name)         the lowest and the highest x, y, z of those points, (3,) each
    distance(a, b)     the smallest distance between the points of a and b, m
A name is an object (a held object moves with the EEF), "gripper" (without the held object), "robot" (the arm, the
gripper and the held object: the points avoid checks) or "arm" (the points avoid_except_gripper checks; subtask_api.as_method). As for avoid, pi05's own rotation turns them.
A condition of when(condition, call) (12/23, user; subtask_api.When) is such a function too, but it returns True or False.
"""
import ast
from dataclasses import dataclass
from types import FunctionType

import numpy as np
from scipy.spatial import cKDTree

STATE = None  # the State the functions read; Method.at sets it before every call of h


def point_cloud(name):
    return np.array(STATE.points(name))


def bbox(name):
    points = STATE.points(name)
    return points.min(axis=0), points.max(axis=0)


def distance(a, b):
    return STATE.distance(a, b)


CALLS = {"np": np, "point_cloud": point_cloud, "bbox": bbox, "distance": distance}


@dataclass
class Custom:
    h: object  # the VLM's function
    not_held: str = None  # does not apply while the robot holds this object, as avoid (a new version of an avoid, Plan.replace)


class State:
    """Where everything is after k actions of the chunk, with the EEF at x."""

    def __init__(self, safe_set, x, k, starts):
        """safe_set: api.SafeSet after start(). starts: what distance() keeps during a chunk."""
        self.safe_set, self.x, self.k, self.starts = safe_set, x, k, starts

    def moves(self, name):
        return name in ("robot", "gripper", "arm", self.safe_set.held)

    def points(self, name, but_held=False):
        """but_held: the robot without the held object."""
        s = self.safe_set
        if name == s.held:
            return self.x + s.held_points @ s.rbar[self.k].T
        if name not in ("robot", "gripper", "arm"):
            return s.objects[name]
        if name == "arm":
            return s.points(self.x, self.k)[~s.gripper]
        held = np.arange(len(s.part)) - 1 < len(s.held_points)  # the EEF point comes first, then the held object
        held[0] = False
        keep = s.gripper & ~held if name == "gripper" else ~held if but_held else slice(None)
        return s.points(self.x, self.k)[keep]

    def distance(self, a, b):
        """If only one of them moves with the robot, its points also stay on their side of the object, as in api.Avoid:
        the object's points are only a surface, so without this a point that has gone through it would count as far away
        again. The distance is then negative."""
        if self.moves(b) and not self.moves(a):
            a, b = b, a
        s, pa = self.safe_set, self.points(a, but_held=b == self.safe_set.held)
        if self.moves(a) == self.moves(b):
            return float(cKDTree(self.points(b, but_held=a == s.held)).query(pa)[0].min())
        if (a, b) not in self.starts:
            p0 = State(s, s.x0, 0, None).points(a)
            d0, i = s.trees[b].query(p0)
            self.starts[a, b] = p0, d0, (p0 - s.trees[b].data[i]) / np.maximum(d0, 1e-9)[:, None]
        p0, d0, normal = self.starts[a, b]
        plane = d0 + (normal * (pa - p0)).sum(axis=1)
        return float(np.minimum(s.trees[b].query(pa)[0], plane).min())


class Method:
    """One method in one chunk: h and its gradient along the chunk. margin (m): subtracted from h, as avoid does (12/26, user)."""

    def __init__(self, h, safe_set, eps, margin=0.0):
        self.h, self.safe_set, self.eps, self.margin, self.starts = h, safe_set, eps, margin, {}

    def at(self, x, k):
        """h (m,) after k actions, with the EEF at x."""
        global STATE
        STATE = State(self.safe_set, x, k, self.starts)
        h = np.atleast_1d(np.asarray(self.h())).ravel()
        if h.dtype == bool:  # a condition used as a method: True would count as h = 1, always safe
            raise TypeError("h is True or False, not a number")
        h = h.astype(float)
        if not h.size or not np.isfinite(h).all():
            raise ValueError("h is empty, nan or inf")
        return h - self.margin

    def values(self, xs):
        """h (n+1, m) along the EEF positions xs (n+1, 3) of the chunk."""
        return same_length([self.at(x, k) for k, x in enumerate(xs)])

    def linearize(self, xs):
        """h as values(), and its gradient (n+1, m, 3) by the EEF position (central differences)."""
        values, grads = self.values(xs), []
        for k, x in enumerate(xs):
            h = same_length([self.at(x + d, k) for d in self.eps * np.vstack([np.eye(3), -np.eye(3)])])
            grads.append(np.broadcast_to((h[:3] - h[3:]).T / (2 * self.eps), (values.shape[1], 3)))
        return values, np.stack(grads)


def holds(condition, safe_set, x, k, starts):
    """Whether the condition is true after k actions of the chunk, with the EEF at x."""
    global STATE
    STATE = State(safe_set, x, k, starts)
    value = condition()
    if not isinstance(value, (bool, np.bool_)):  # a number would count as true, also a negative h
        raise TypeError(f"the condition returned {value!r}, not True or False")
    return bool(value)


def same_length(values):
    """Stacks them; a method may return one number at some states and an array at others."""
    return np.stack([np.broadcast_to(h, max(map(len, values))) for h in values])


class ByName(ast.NodeTransformer):
    """In always and subtasks, my_method() means the method itself, like my_method."""

    def __init__(self, methods):
        self.methods = methods

    def visit_Call(self, node):
        self.generic_visit(node)
        return node.func if isinstance(node.func, ast.Name) and node.func.id in self.methods and not node.args else node


def read(code, plan, calls):
    """The VLM's answer: its methods, always = [method or call, ...] and subtasks = {name: [method or call, ...]}, where
    name is a subtask of the plan, written exactly as there (plan: the names in order). Answers until 12/21 have its number
    instead, 1 for the first. calls: the functions always and subtasks may call (subtask_api.added_calls).
    Returns always, subtasks as [(index from 0, [Custom or what a call returned, ...]), ...] and the object names the
    methods use (every string in them except docstrings). The methods can call only CALLS and each other: the plan's
    functions are not there, because is_grasped("x") only describes a condition and would count as true in an if."""
    tree = ast.parse(code)
    methods = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    for n in tree.body:
        if n not in methods:
            ByName({m.name for m in methods}).visit(n)
    namespace = {**CALLS, **calls}
    exec(compile(tree, "<methods>", "exec"), namespace)

    def customs(items):
        for x in items:
            if x in [*CALLS.values(), *calls.values()]:
                raise TypeError(f"{x!r} is not one of its methods")
        return [Custom(x) if isinstance(x, FunctionType) else x for x in items]

    index = {name: i for i, name in enumerate(plan) if plan.count(name) == 1} | {i + 1: i for i in range(len(plan))}
    wrong = [key for key in namespace["subtasks"] if key not in index]
    if wrong:
        raise ValueError(f"the plan has the subtasks {plan}, not {wrong}")
    subtasks = [(index[key], customs(items)) for key, items in namespace["subtasks"].items()]
    nodes = [n for m in methods for n in ast.walk(m)]
    docs = [n.value for n in nodes if isinstance(n, ast.Expr)]
    names = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str) and n not in docs]
    return customs(namespace["always"]), subtasks, [n for n in dict.fromkeys(names) if n not in ("robot", "gripper", "arm")]
