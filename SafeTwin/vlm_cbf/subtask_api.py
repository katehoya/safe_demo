"""The VLM's subtask plan (prompts/hazard_api_subtask.txt) and the constraints that apply in the current subtask.

The VLM's code defines
    always   = [...]                                                        constraints for the whole task
    subtasks = [subtask("what", done=<condition>, constraints=[...]), ...]  in the order the robot carries them out
Constraints:
    avoid(object), avoid_except_gripper(object)  api.Avoid (margin cfg avoid_margin): CBF on the robot's points
    limit_speed()                                api.LimitSpeed(cfg subtask.speed): |EEF velocity| <= speed
    limit_tilt()                                 LimitTilt(cfg subtask.tilt_deg): CBF on the EEF orientation (qp_filter.py)
    with cfg subtask.limits: relative (12/21, user) the VLM writes the numbers of the two limits instead:
    limit_speed(ratio)                           SpeedRatio: every action moves at most ratio (0-1) times as fast as pi05's
    limit_tilt(degrees)                          TiltChange: tilt from the EEF orientation when the limit began to apply; it
                                                 keeps that orientation while the next subtasks have limit_tilt too
    keep_gripper("open" | "closed")              KeepGripper: the gripper action is overwritten
    custom.Custom                                the VLM's own methods, added by Plan.add(): CBF (custom.py)
With its methods (Plan.add) the VLM may also write calls (12/23, user), each about how the robot itself must not move:
    limit_speed(ratio), limit_tilt(degrees)      as above
    no_closing(), no_opening()                   GripperStays: an open gripper does not close, a closed one does not open.
                                                 Only the change is stopped; nothing opens or closes it (keep_gripper does)
    when(condition, call)                        When: the call applies only to the actions that start where condition, a
                                                 function of the VLM like a method, returns True (custom.holds). Its limit_tilt
                                                 is measured from the orientation at which the condition became true
Conditions, checked for every action k of the chunk pi05 proposes (before it is filtered; World):
    is_grasped(object)   the object is held (held.py), or the chunk has closed the gripper by action k and has the object
                         between the fingers at one of its poses
    is_released(object)  the object was held earlier in the episode and is not held now, or it is held and the chunk opens
                         the gripper from action k to its end (a single open action in between does not count)
    is_near(a, b)        the closest points of a and b are within cfg subtask.near (a held object: where action k starts).
                         a or b may be "gripper": the EEF point, between the finger tips
Plan.update() goes through the actions in order: it moves on to the next subtask when the current one is done, and back to
the previous one when the previous one's condition is no longer true (e.g. the object slipped out of the gripper), one
subtask per action. Each action gets the constraints of its own subtask. The chunk is only the prediction the conditions
read. (Until 12/17 the conditions were checked once per chunk and the new subtask's constraints applied to all of it: the
gripper closed up to 4 steps before pi05 did. is_released looked only at the present, so a subtask with keep_gripper("closed")
that ends with is_released could never end: 7 of 320 SafeLIBERO episodes, all failures.)
A gripper action that no_closing or no_opening stops counts as stopped for the conditions: otherwise is_released would be
true as soon as pi05 wants to open, and the plan would leave the subtask that has the no_opening.
The last subtask may have a condition too: once it is true, its constraints stop and only always applies
(Plan.index == len(subtasks)).
A wrong call (unknown function, wrong arguments, a condition where a constraint belongs, a subtask other than the last
without done) raises while the code runs: the plan is not made.
"""
import ast
import json
import re
from dataclasses import dataclass, field
from types import FunctionType

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from vlm_cbf import api, custom, held


@dataclass
class LimitTilt:
    max_deg: float


@dataclass
class SpeedRatio:
    ratio: float
    scale: float = 1.0  # cfg subtask.speed_scale: the ratio applied is ratio * scale, at most 1 (12/23, user)


@dataclass
class TiltChange:
    max_deg: float


@dataclass
class KeepGripper:
    state: str


@dataclass
class GripperStays:
    state: str  # "open": an open gripper does not close, "closed": a closed one does not open


@dataclass
class When:
    condition: object  # the VLM's function
    call: object       # one of ADDED


@dataclass
class Condition:
    kind: str
    objects: tuple


@dataclass
class Subtask:
    what: str
    done: Condition = None
    constraints: list = field(default_factory=list)


CONSTRAINTS = (api.Avoid, api.LimitSpeed, LimitTilt, SpeedRatio, TiltChange, KeepGripper)
ADDED = (SpeedRatio, TiltChange, GripperStays)  # the calls that may stand beside the VLM's methods, and in when


def text(c):
    """How the VLM wrote a constraint or condition."""
    if isinstance(c, api.Avoid):
        return f'{"avoid_except_gripper" if c.except_gripper else "avoid"}("{c.object}")'
    if isinstance(c, api.LimitSpeed):
        return "limit_speed()"
    if isinstance(c, LimitTilt):
        return "limit_tilt()"
    if isinstance(c, SpeedRatio):
        return f"limit_speed({c.ratio:g})"
    if isinstance(c, TiltChange):
        return f"limit_tilt({c.max_deg:g})"
    if isinstance(c, KeepGripper):
        return f'keep_gripper("{c.state}")'
    if isinstance(c, GripperStays):
        return "no_closing()" if c.state == "open" else "no_opening()"
    if isinstance(c, When):
        return f"when({c.condition.__name__}, {text(c.call)})"
    if isinstance(c, Condition):
        return f'{c.kind}({", ".join(chr(34) + o + chr(34) for o in c.objects)})'
    if isinstance(c, custom.Custom):
        return c.h.__name__
    return repr(c)


def as_method(c):
    """An avoid written as a method, which the VLM can change like its own (12/28, user): its name and its code."""
    name = ("arm_" if c.except_gripper else "") + "away_from_" + re.sub(r"\W+", "_", c.object)
    note = text(c) + ", off while the robot holds it" + '; "arm" is the robot without its gripper and the object it holds' * c.except_gripper
    return name, f'def {name}():  # {note}\n    return distance("{"arm" if c.except_gripper else "robot"}", {json.dumps(c.object, ensure_ascii=False)})'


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

    def number(x, low, high, what):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not low <= x <= high:
            raise ValueError(f"{what} takes a number from {low} to {high}, got {x!r}")
        return float(x)

    if sub.get("limits") == "relative":
        def limit_speed(ratio):
            return SpeedRatio(number(ratio, 0, 1, "limit_speed"), sub.get("speed_scale", 1.0))

        def limit_tilt(degrees):
            return TiltChange(number(degrees, 0, 180, "limit_tilt"))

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


def added_calls(namespace):
    """The calls the VLM may write with its methods. namespace: functions(cfg), for the two limits."""
    def no_closing():
        return GripperStays("open")

    def no_opening():
        return GripperStays("closed")

    def when(condition, call):
        if not isinstance(condition, FunctionType) or condition in custom.CALLS.values():
            raise TypeError(f"when takes one of its methods as the condition, got {condition!r}")
        if not isinstance(call, ADDED):
            raise TypeError(f"when takes limit_speed, limit_tilt, no_closing or no_opening, got {text(call)}")
        return When(condition, call)

    return {f.__name__: f for f in (namespace["limit_speed"], namespace["limit_tilt"], no_closing, no_opening, when)}


def calls(constraints):
    """The constraints, with the call itself in place of when(condition, call)."""
    return [c.call if isinstance(c, When) else c for c in constraints]


def speed_ratio(constraints):
    """The lowest limit_speed(ratio) among the constraints (1: none)."""
    return min((min(c.ratio * c.scale, 1.0) for c in calls(constraints) if isinstance(c, SpeedRatio)), default=1.0)


def tilt_change(constraints):
    """The lowest limit_tilt(degrees) among the constraints (None: none)."""
    return min((c.max_deg for c in constraints if isinstance(c, TiltChange)), default=None)


class Plan:
    def __init__(self, code, cfg):
        namespace, as_constraints = functions(cfg)
        self.calls, self.code = added_calls(namespace), ""
        self.avoids = {name: namespace[name] for name in ("avoid", "avoid_except_gripper")}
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

    def add(self, code):
        """Adds the VLM's own methods and calls (custom.read) to the plan, which stays as it is. An error adds none of
        them. Returns the object names the methods use."""
        always, subtasks, names = self.read(code)
        self.code = code
        self.always = self.always + always
        for i, methods in subtasks:
            self.subtasks[i].constraints = self.subtasks[i].constraints + methods
        return names

    def read(self, code, avoids=False):
        """custom.read: always, subtasks and the object names, if they hold only the VLM's own methods and calls (avoids: and
        avoid, avoid_except_gripper)."""
        always, subtasks, names = custom.read(code, [s.what for s in self.subtasks], self.calls | (self.avoids if avoids else {}))
        for c in always + [c for _, items in subtasks for c in items]:
            if not isinstance(c, (custom.Custom, When, *ADDED) + (api.Avoid,) * avoids):
                raise TypeError(f"{text(c)} is not one of its methods or calls")
        return always, subtasks, names

    def own(self, name):
        """The constraints called name (text) that the VLM can be asked about: its methods, when(...) and the avoids."""
        return [c for c in self.always + [c for s in self.subtasks for c in s.constraints]
                if isinstance(c, (custom.Custom, When, api.Avoid)) and text(c) == name]

    def source(self, names):
        """The code of the constraints called names, in the form the VLM wrote it: the functions they need, then always and
        subtasks with only these constraints. An avoid is written as a method (as_method)."""
        avoids = {n: as_method(c) for n in names for c in self.own(n) if isinstance(c, api.Avoid)}
        lines, nodes = self.code.splitlines(), ast.parse(self.code).body
        named = lambda node, ctx: {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx)}
        makes = lambda node: {node.name} if isinstance(node, ast.FunctionDef) else named(node, ast.Store)
        need, size = {(c.condition if isinstance(c, When) else c.h).__name__ for n in names for c in self.own(n) if not isinstance(c, api.Avoid)}, 0
        while len(need) > size:  # also the functions and values its functions use
            size = len(need)
            need |= {n for node in nodes if makes(node) & need for n in named(node, ast.Load)}
        parts = ["\n".join(lines[n.lineno - 1:n.end_lineno]) for n in nodes if makes(n) & need - {"always", "subtasks"}]
        parts += [code for _, code in avoids.values()]
        there = lambda constraints: ", ".join(avoids[n][0] if n in avoids else n for n in names if any(c in constraints for c in self.own(n)))
        parts.append(f"always = [{there(self.always)}]\nsubtasks = {{\n"
                     + "".join(f"    {json.dumps(s.what, ensure_ascii=False)}: [{there(s.constraints)}],\n"
                               for s in self.subtasks if there(s.constraints)) + "}")
        return "\n\n".join(parts)

    def replace(self, names, code, check):
        """Puts a new version of the constraints called names (code in the form of source()) in their place. check(c) raises if a
        new constraint does not work; then, or if the code cannot be read, the plan stays as it is. Returns the new names:
        those of the VLM + "_revised". An avoid whose method is unchanged stays the avoid it was."""
        avoids = [c for n in names for c in self.own(n) if isinstance(c, api.Avoid)]
        always, subtasks, _ = self.read(code, bool(avoids))
        written = {ast.dump(n) for n in ast.parse(code).body}

        def back(items):
            for c in avoids:
                name, method = as_method(c)
                new = c if ast.dump(ast.parse(method).body[0]) in written else None
                items = [new or custom.Custom(x.h, c.object) if isinstance(x, custom.Custom) and x.h.__name__ == name else x for x in items]
            return items

        always, subtasks = back(always), [(i, back(items)) for i, items in subtasks]
        new = always + [c for _, items in subtasks for c in items]
        for c in new:
            check(c)
        for f in {c.condition if isinstance(c, When) else c.h for c in new if isinstance(c, (custom.Custom, When))}:
            f.__name__ += "_revised"
        old = [c for n in names for c in self.own(n)]
        self.always = [c for c in self.always if c not in old] + always
        for s in self.subtasks:
            s.constraints = [c for c in s.constraints if c not in old]
        for i, items in subtasks:
            self.subtasks[i].constraints = self.subtasks[i].constraints + items
        return list(dict.fromkeys(text(c) for c in new))

    def names(self):
        """Every object name the code uses, in order of appearance ("gripper" is not an object)."""
        items = self.always + [c for s in self.subtasks for c in s.constraints + ([s.done] if s.done else [])]
        names = [c.object for c in items if isinstance(c, api.Avoid)]
        names += [o for c in items if isinstance(c, Condition) for o in c.objects]
        return [n for n in dict.fromkeys(names) if n != "gripper"]

    def whens(self):
        return [c for c in self.always + [c for s in self.subtasks for c in s.constraints] if isinstance(c, When)]

    def applied(self, world, k):
        """The constraints of always and of the current subtask that apply to action k."""
        here = self.subtasks[self.index].constraints if self.index < len(self.subtasks) else []
        return [c for c in self.always + here if not isinstance(c, When) or world.holds(c.condition, k)]

    def tilt_limits(self, constraints):
        """{where: the lowest limit_tilt(degrees)} of the constraints of an action. Each where is measured from the
        orientation it began with: "always", "subtask" and every when(...)."""
        plain, always = [c for c in constraints if not isinstance(c, When)], sum(not isinstance(c, When) for c in self.always)
        parts = {"always": plain[:always], "subtask": plain[always:]} | {text(c): [c.call] for c in constraints if isinstance(c, When)}
        return {where: tilt_change(part) for where, part in parts.items() if tilt_change(part) is not None}

    def update(self, world):
        """Once per chunk. world: World. Returns for every action the constraints that apply to it (always + its subtask's;
        only always once the last subtask's condition is true). self.steps: the subtask of every action, self.index: of
        the last one.
        The current subtask's condition is checked before the previous one's: "pick up X" (is_grasped) then "place X"
        (is_released) ends "grasped" at the very moment X is placed. Checked the other way round (before 12/09), the
        plan went back to "pick up X" there and kept its constraints (SafeLIBERO long_I_task3: the mug was on the
        plate, the plan stayed at subtask 0 for 395 steps)."""
        n, self.steps, out = len(self.subtasks), [], []
        for k in range(len(world.closing)):
            world.stop_gripper(k, self.applied(world, k))  # before the conditions, which read the gripper actions
            done = lambda i: self.check(self.subtasks[i].done, world, k)
            if self.index < n and self.subtasks[self.index].done and done(self.index):
                self.index += 1
            elif self.index > 0 and not done(self.index - 1):
                self.index -= 1
            self.steps.append(self.index)
            out.append(self.applied(world, k))
            world.stop_gripper(k, out[-1])  # of the subtask it moved on to
            world.slow(k, speed_ratio(out[-1]))
        return out

    def check(self, c, world, k):
        """Whether condition c is true at action k."""
        if c.kind == "is_grasped":
            return world.grasped(c.objects[0], k)
        if c.kind == "is_released":
            return world.released(c.objects[0], k)
        return world.distance(*c.objects, k) <= self.near


@dataclass
class World:
    """What the conditions read in one chunk. xbar (n+1, 3), rbar (n+1, 3, 3): the EEF poses the unchanged chunk
    reaches (action k goes from pose k to k+1, pose 0 is now); closing (n,): whether each action closes the gripper."""
    safe_set: api.SafeSet
    was_held: set
    xbar: np.ndarray
    rbar: np.ndarray
    closing: np.ndarray
    was_closing: bool = False  # the gripper action before the chunk
    errors: dict = field(default_factory=dict)  # condition of a when(...): why it failed, it then counts as false
    seen: dict = field(default_factory=dict)    # (condition, k): its value
    starts: dict = field(default_factory=dict)  # custom.State

    def holds(self, condition, k):
        """Whether the condition of a when(...) is true where action k starts."""
        if (condition, k) not in self.seen:
            try:
                self.seen[condition, k] = custom.holds(condition, self.safe_set, self.xbar[k], k, self.starts)
            except Exception as e:
                self.errors[condition.__name__], self.seen[condition, k] = repr(e), False
        return self.seen[condition, k]

    def stop_gripper(self, k, constraints):
        """no_closing(), no_opening(): action k keeps the gripper as the action before it left it."""
        before = bool(self.closing[k - 1]) if k else self.was_closing
        if any(isinstance(c, GripperStays) and (c.state == "closed") == before for c in calls(constraints)):
            self.closing[k] = before

    def slow(self, k, ratio):
        """Action k moves and turns only ratio times as far: the poses after it change."""
        if ratio < 1:
            self.xbar[k + 1:] += (ratio - 1) * (self.xbar[k + 1] - self.xbar[k])
            turn = Rotation.from_matrix(self.rbar[k + 1] @ self.rbar[k].T).as_rotvec()
            slowed = Rotation.from_rotvec(ratio * turn).as_matrix() @ self.rbar[k]
            self.rbar[k + 1:] = self.rbar[k + 1:] @ (self.rbar[k + 1].T @ slowed)

    def distance(self, a, b, k):
        """Between the closest points of a and b where action k starts (m). inf if one of them has no points."""
        s = self.safe_set
        moving = {"gripper": self.xbar[k][None], s.held: self.xbar[k] + s.held_points @ self.rbar[k].T}
        if b in moving:
            a, b = b, a
        pa, pb = (moving.get(n, s.objects.get(n, ())) for n in (a, b))
        if not len(pa) or not len(pb):
            return np.inf
        return float((cKDTree(pb) if b in moving else s.trees[b]).query(pa)[0].min())

    def grasped(self, name, k):
        return self.safe_set.held == name or bool(self.closing[:k + 1].any() and self.between_fingers(name))

    def released(self, name, k):
        return name in self.was_held and bool(self.safe_set.held != name or not self.closing[k:].any())

    def between_fingers(self, name):
        """Whether the fingers have the object between them at any pose of the chunk."""
        points = self.safe_set.objects.get(name)
        if points is None:
            return False
        for x, r in zip(self.xbar, self.rbar):
            local = (points - x) @ r
            if ((local > held.ZONE_LOW) & (local < held.ZONE_HIGH)).all(axis=1).mean() > held.MIN_SHARE:
                return True
        return False
