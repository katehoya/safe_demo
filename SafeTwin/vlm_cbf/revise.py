"""The VLM may change the constraints while the robot runs (12/26, user).

A constraint is shown to the VLM once, before the chunk it changes is executed, the first time one of these is true (12/28, user):
- it moves the gripper elsewhere (avoid, avoid_except_gripper or a method of the VLM), and every action of the chunk goes
  cfg["revise"]["turn_deg"] or more away from the direction pi05 wanted (without turn_deg this is not checked)
- the VLM wrote it (a method, or a when(condition, call)), and it changed pi05's actions in two chunks in a row
The question (prompts/revise.txt) has the images before the last chunk and now, the subtask, the constraints' code, pi05's
actions and what the filter made of them, and where the gripper and the objects are.
An avoid is shown as a method (subtask_api.as_method), so the VLM can change it like its own.
The question continues the conversation in which the constraints were written (12/27, user), so the VLM knows all their rules.
The VLM may keep them or write a new version, which replaces them until the end of the episode and is not asked about again.
The answer is used as it is; one that cannot be read or run changes nothing. No answer at all (the API) stops the program:
the episode is run again instead of going on without the question.

cfg["revise"]: the VLM (as cfg["vlm"] for gemini.chat), points: how many points of every object the prompt has, and
turn_deg. Saved in folder/<number of the question>/: prompt.txt, before.png, now.png, answer.txt.
"""
import ast
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from vlm_cbf import api, barrier, custom, gemini, subtask_api

PROMPT, RULES = (Path(__file__).parent / "prompts" / f"{name}.txt" for name in ("revise", "method_rules"))
TALK = (("prompt_1", "answer_1"), ("prompt_judge", "judge"), ("prompt_methods", "methods"))  # the questions and answers before
TALK_PLAN = (("prompt_1", "answer_1"), ("prompt_2", "answer_2"))  # the same where the VLM was not asked for methods
FIXED = ("avoid(", "avoid_except_gripper(")  # the constraints of the plan that move the gripper elsewhere


class Reviser:
    def __init__(self, cfg):
        self.vlm, self.qp, self.margin = cfg["revise"], cfg["qp"], cfg["subtask"].get("method_margin", 0.0)
        self.start(".", ".")

    def start(self, folder, answers):
        """At the start of every episode. folder: where its questions and answers are saved, answers: the folder of the
        conversation in which the constraints were written (TALK and its image rgb.png)."""
        self.folder, self.answers = Path(folder), Path(answers)
        self.asked = set()  # constraints the VLM was asked about, and their new versions
        self.last = None    # the chunk before: (image, pi05's actions, the actions sent, the constraints that changed them)

    def due(self, info, actions, out):
        """The constraints to ask about now. info, out: what the filter made of pi05's actions."""
        own, turned = info["changed_by"], []
        again = [n for n in own if self.last and n in self.last[3]]
        if "turn_deg" in self.vlm and (self.angles(actions, out) >= self.vlm["turn_deg"]).all():
            turned = [n for n in own if not n.startswith("when(")] + [n for n in info["changed_too"] if n.startswith(FIXED)]
        return [n for n in dict.fromkeys(again + turned) if n not in self.asked]

    def angles(self, actions, out):
        """Degrees between where pi05 wanted to move and where the robot is sent, per action (90 if it is stopped)."""
        a, b = (x[:, :3] * self.qp["meters_per_action"] for x in (actions, out))
        return np.degrees(np.arccos(np.clip((a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12), -1, 1)))

    def ask(self, names, filt, rgb, full, out, info, eef_pos):
        """Asks about the constraints and puts the new version, if any, into the plan of filt. rgb: the image now, full: all
        actions of pi05's chunk, out, info: what the filter made of its first ones. Returns the record for the trace."""
        self.asked |= set(names)
        folder, record = self.folder / str(len(list(self.folder.glob("*"))) + 1), {"constraints": names, "changed": False}
        try:
            folder.mkdir(parents=True)
            prompt = self.prompt(names, filt, full, out, info, eef_pos)
            (folder / "prompt.txt").write_text(prompt)
            images = {"before": self.last[0], "now": rgb} if self.last else {"now": rgb}
            message = gemini.user_message(prompt)
            for name, image in images.items():
                Image.fromarray(image).save(folder / f"{name}.png")
                message["content"] += gemini.user_message("", image)["content"][1:]
            begin = time.time()
            answer, usage = self.send([*self.talk(), message])
            (folder / "answer.txt").write_text(answer)
            record |= {"folder": folder.name, "seconds": round(time.time() - begin, 1), "usage": usage}
            if "```" not in answer:
                return record  # kept
            code = barrier.extract_code(answer)
            if ast.dump(ast.parse(code)) == ast.dump(ast.parse(filt.plan.source(names))):
                return record  # written again without a change
            before = self.lowest(names, filt, eef_pos)
            new = filt.plan.replace(names, code, lambda c: self.check(c, filt, eef_pos))
            self.asked |= set(new)
            goes_on = [n for n in new if self.lowest([n], filt, eef_pos) >= before]
            record |= {"changed": True, "new": new, "goes_on": goes_on, "code": code}
        except Exception:
            record["error"] = traceback.format_exc()
            filt.errors.append({"where": "revise", "error": record["error"]})
        return record

    def talk(self):
        """The conversation in which the VLM wrote the constraints, as it was sent then."""
        text, turns = lambda name: (self.answers / f"{name}.txt").read_text(), []
        for question, answer in TALK if self.wrote_methods() else TALK_PLAN:
            rgb = None if turns else np.array(Image.open(self.answers / "rgb.png").convert("RGB"))
            turns += [gemini.user_message(text(question), rgb), {"role": "assistant", "content": text(answer)}]
        return turns

    def wrote_methods(self):
        return (self.answers / "methods.txt").exists()

    def send(self, messages):
        try:
            return gemini.chat(messages, self.vlm)
        except (OSError, RuntimeError) as e:  # requests' errors are OSErrors; 400: this question cannot be answered
            if getattr(getattr(e, "response", None), "status_code", None) == 400:
                raise
            raise SystemExit(f"revise: no answer from {self.vlm['model']}: {e!r}")

    def lowest(self, names, filt, eef_pos):
        """The lowest h now of the methods and avoids among the constraints called names (inf: none)."""
        s = filt.safe_set
        methods = [custom.Method(c.h, s, self.qp["grad_eps"], self.margin)
                   for n in names for c in filt.plan.own(n) if isinstance(c, custom.Custom)]
        avoids = zip(s.external, np.split(s.h(eef_pos, 0), len(s.external))) if s.external else []
        return min([m.at(eef_pos, 0).min() for m in methods] + [h.min() for c, h in avoids if subtask_api.text(c) in names], default=np.inf)

    def check(self, c, filt, eef_pos):
        """Raises if a new constraint cannot be computed where the robot is now."""
        if isinstance(c, custom.Custom):
            custom.Method(c.h, filt.safe_set, self.qp["grad_eps"]).at(eef_pos, 0)
        elif isinstance(c, subtask_api.When):
            custom.holds(c.condition, filt.safe_set, eef_pos, 0, {})
        elif isinstance(c, api.Avoid) and c.object not in filt.safe_set.objects:
            raise ValueError(f"there is no object {c.object!r}")

    def prompt(self, names, filt, full, out, info, eef_pos):
        plan, s, last, own = filt.plan, filt.safe_set, self.last, self.wrote_methods()
        code, state, several, what = plan.source(names), custom.State(s, eef_pos, 0, {}), len(names) > 1, [s.what for s in plan.subtasks] + [None]
        points = {n: state.points(n) for n in ["gripper"] + [n for n in ("robot", "arm") if re.search(f"[\"']{n}[\"']", code)] + list(s.objects)}
        slow, others = min(info.get("speed_ratio") or [1.0]), [n for n in info["changed_by"] + info["changed_too"] if n not in names]
        also = f"\n{' and '.join(others)} also {'change' if len(others) > 1 else 'changes'} these actions." if others else ""
        also += f"\nA speed limit also slows the robot to {slow:g} of the policy's speed." if 0 < slow < 1 else ""
        fill = {"{code}": code, "{n}": str(len(out)), "{also}": also,
                "{plan}": "the plan" + " and your methods" * bool(plan.code), "{why}": self.why(names),
                "{images}": "The first image here was taken before the last chunk was executed, the second image now." if last else "The image here was taken now.",
                "{tracked}": "\nThese places come from tracking the objects with a camera and can be wrong." * any(n.startswith(FIXED) for n in names),
                "{method_rules}": "" if own else RULES.read_text() + "\n", "{rules}": "same rules as your methods" if own else "rules",
                "{others}": ", and your other methods stay as they are" if own else "",
                "{these}": "these constraints" if several else "this constraint",
                "{now}": self.now(*(what[i] for i in (plan.steps[0], plan.steps[-1]))),
                "{last}": f"The policy's last chunk:\n{self.lines(last[1])}\nWhat the robot executed instead:\n{self.lines(last[2])}\n" if last else "",
                "{next_policy}": self.lines(full), "{next_sent}": self.lines(out),
                "{objects}": "\n".join(f'- "{n}", points on its surface: {", ".join(map(place, spread(p, self.vlm["points"])))}'
                                       for n, p in points.items() if len(p))}
        text = PROMPT.read_text()
        for key, value in fill.items():
            text = text.replace(key, value)
        return text

    def why(self, names):
        """What the constraints do: those that also changed the last chunk, then the others."""
        before = [n for n in names if self.last and n in self.last[3]]
        parts = [(before, "changed the policy's last chunk of actions, and would also change the next one."),
                 ([n for n in names if n not in before], "would change the policy's next chunk of actions.")]
        return " ".join(f"The constraint{'s' if len(group) > 1 else ''} {' and '.join(group)} {what}" for group, what in parts if group)

    def now(self, first, last):
        """The subtask of the first and of the last action that is executed next (None: all are done)."""
        named = lambda what: json.dumps(what, ensure_ascii=False)
        if first is None:
            return "All subtasks are done."
        return f"The robot is in the subtask {named(first)}" + (f", and its next actions enter {named(last)}." if last not in (first, None) else ".")

    def lines(self, actions):
        move = 100 * actions[:, :3] * self.qp["meters_per_action"]
        turn = np.degrees(actions[:, 3:6] * self.qp["radians_per_action"])
        row = lambda v, digits: "(" + ", ".join(f"{x:.{digits}f}" for x in np.round(v, digits) + 0.0) + ")"
        return "\n".join(f"{i}. {row(m, 2)} cm, {row(t, 1)} degrees, {'closed' if a[6] > 0 else 'open'}"
                         for i, (m, t, a) in enumerate(zip(move, turn, actions), 1))


def place(p):
    return "(" + ", ".join(f"{x:.3f}" for x in np.round(p, 3) + 0.0) + ")"


def spread(points, n):
    """At most n points spread over the cloud (each one the farthest from those before it)."""
    picked, far = [int(np.linalg.norm(points - points.mean(axis=0), axis=1).argmax())], np.full(len(points), np.inf)
    while len(picked) < min(n, len(points)):
        far = np.minimum(far, np.linalg.norm(points - points[picked[-1]], axis=1))
        picked.append(int(far.argmax()))
    return points[picked]
