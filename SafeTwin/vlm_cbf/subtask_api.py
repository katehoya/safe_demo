"""The VLM's subtask plan (prompts/hazard_api_subtask.txt) and the constraints that apply in the current subtask.

The VLM's code defines
    always   = [...]                                                        constraints for the whole task
    subtasks = [subtask("what", done=<condition>, constraints=[...]), ...]  in the order the robot carries them out
Constraints:
    avoid(object), avoid_except_gripper(object)  api.Avoid (margin cfg avoid_margin): CBF on the robot's points
    limit_speed()                                api.LimitSpeed(cfg subtask.speed): |EEF velocity| <= speed
    limit_tilt()                                 LimitTilt(cfg subtask.tilt_deg): CBF on the EEF orientation (qp_filter.py)
    keep_gripper("open" | "closed")              KeepGripper: the gripper actions of the chunk are overwritten
Conditions, checked once per chunk on the chunk pi05 proposes (before it is filtered):
    is_grasped(object)   the object is held (held.py), or the chunk closes the gripper with the object between the fingers
    is_released(object)  the object was held earlier in the episode and is not held now
    is_near(a, b)        the closest points of a and b are within cfg subtask.near (a held object: where the chunk ends)
Plan.update() moves on to the next subtask when the current one is done, and back to the previous one when the
previous one's condition is no longer true (e.g. the object slipped out of the gripper), one step per chunk.
The last subtask may have a condition too: once it is true, its constraints stop and only always applies
(Plan.index == len(subtasks)).
A wrong call (unknown function, wrong arguments, a condition where a constraint belongs, a subtask other than the last
without done) raises while the code runs: the plan is not made.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from vlm_cbf import api, held


@dataclass
class LimitTilt:
    max_deg: float


@dataclass
class KeepGripper:
    state: str


@dataclass
class Condition:
    kind: str
    objects: tuple


@dataclass
class Subtask:
    what: str
    done: Condition = None
    constraints: list = field(default_factory=list)


CONSTRAINTS = (api.Avoid, api.LimitSpeed, LimitTilt, KeepGripper)


def text(c):
    """How the VLM wrote a constraint or condition."""
    if isinstance(c, api.Avoid):
        return f'{"avoid_except_gripper" if c.except_gripper else "avoid"}("{c.object}")'
    if isinstance(c, api.LimitSpeed):
        return "limit_speed()"
    if isinstance(c, LimitTilt):
        return "limit_tilt()"
    if isinstance(c, KeepGripper):
        return f'keep_gripper("{c.state}")'
    if isinstance(c, Condition):
        return f'{c.kind}({", ".join(chr(34) + o + chr(34) for o in c.objects)})'
    return repr(c)


def functions(cfg):
    """The functions the VLM's code may call."""
    margin, sub = cfg.get("avoid_margin") or 0.0, cfg["subtask"]

    def name(x):
        if not isinstance(x, str):
            raise TypeError(f"an object name must be a string, got {x!r}")
        return x

    def as_constraints(items, where):
        items = list(items)
        for c in items:
            if not isinstance(c, CONSTRAINTS):
                raise TypeError(f"{where} has {text(c)}, which is not a constraint")
        return items

    def avoid(object):
        return api.Avoid(name(object), margin)

    def avoid_except_gripper(object):
        return api.Avoid(name(object), margin, except_gripper=True)

    def limit_speed():
        return api.LimitSpeed(sub["speed"])

    def limit_tilt():
        return LimitTilt(sub["tilt_deg"])

    def keep_gripper(state):
        if state not in ("open", "closed"):
            raise ValueError(f'keep_gripper takes "open" or "closed", got {state!r}')
        return KeepGripper(state)

    def is_grasped(object):
        return Condition("is_grasped", (name(object),))

    def is_released(object):
        return Condition("is_released", (name(object),))

    def is_near(a, b):
        return Condition("is_near", (name(a), name(b)))

    def subtask(what, done=None, constraints=()):
        if done is not None and not isinstance(done, Condition):
            raise TypeError(f"done of subtask {what!r} is {text(done)}, which is not a condition")
        return Subtask(str(what), done, as_constraints(constraints, f"subtask {what!r}"))

    return {f.__name__: f for f in (avoid, avoid_except_gripper, limit_speed, limit_tilt, keep_gripper, is_grasped,
                                    is_released, is_near, subtask)}, as_constraints


class Plan:
    def __init__(self, code, cfg):
        namespace, as_constraints = functions(cfg)
        exec(code, namespace)
        for key in ("always", "subtasks"):
            if key not in namespace:
                raise NameError(f"the code does not define {key}")
        self.always = as_constraints(namespace["always"], "always")
        self.subtasks = list(namespace["subtasks"])
        for i, s in enumerate(self.subtasks):
            if not isinstance(s, Subtask):
                raise TypeError(f"subtasks has {s!r}, which is not a subtask(...)")
            if s.done is None and i < len(self.subtasks) - 1:
                raise ValueError(f"subtask {i + 1} ({s.what!r}) is not the last one but has no done")
        self.near = cfg["subtask"]["near"]
        self.index = 0

    def names(self):
        """Every object name the code uses, in order of appearance."""
        items = self.always + [c for s in self.subtasks for c in s.constraints + ([s.done] if s.done else [])]
        names = [c.object for c in items if isinstance(c, api.Avoid)]
        names += [o for c in items if isinstance(c, Condition) for o in c.objects]
        return list(dict.fromkeys(names))

    def update(self, world):
        """Once per chunk. world: World. Returns the constraints that apply now (always + the current subtask's;
        only always once the last subtask's condition is true).
        The current subtask's condition is checked before the previous one's: "pick up X" (is_grasped) then "place X"
        (is_released) ends "grasped" at the very moment X is placed. Checked the other way round (before 12/09), the
        plan went back to "pick up X" there and kept its constraints (SafeLIBERO long_I_task3: the mug was on the
        plate, the plan stayed at subtask 0 for 395 steps)."""
        n = len(self.subtasks)
        done = lambda i: self.check(self.subtasks[i].done, world)
        if self.index < n and self.subtasks[self.index].done and done(self.index):
            self.index += 1
        elif self.index > 0 and not done(self.index - 1):
            self.index -= 1
        return self.always + (self.subtasks[self.index].constraints if self.index < n else [])

    def check(self, c, world):
        if c.kind == "is_grasped":
            return world.grasped(c.objects[0])
        if c.kind == "is_released":
            return c.objects[0] in world.was_held and world.safe_set.held != c.objects[0]
        a, b = world.points(c.objects[0]), world.points(c.objects[1])
        if a is None or b is None or not len(a) or not len(b):
            return False
        return float(cKDTree(b).query(a)[0].min()) <= self.near


@dataclass
class World:
    """What the conditions read in one chunk. xbar (n+1, 3), rbar (n+1, 3, 3): the EEF poses the unchanged chunk
    reaches (k = 0 now); closes: whether the chunk commands the gripper to close."""
    safe_set: api.SafeSet
    was_held: set
    xbar: np.ndarray
    rbar: np.ndarray
    closes: bool

    def points(self, name):
        """World points of the object; the held object where the chunk ends. None if the object is unknown."""
        s = self.safe_set
        if name == s.held:
            return self.xbar[-1] + s.held_points @ self.rbar[-1].T
        return s.objects.get(name)

    def grasped(self, name):
        s = self.safe_set
        if s.held == name:
            return True
        points = s.objects.get(name)
        if points is None or not self.closes:
            return False
        for x, r in zip(self.xbar, self.rbar):
            local = (points - x) @ r
            if ((local > held.ZONE_LOW) & (local < held.ZONE_HIGH)).all(axis=1).mean() > held.MIN_SHARE:
                return True
        return False
