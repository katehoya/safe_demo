"""Plug-and-play safety filter for a VLA: the VLM defines h(x) once per episode, a CBF-QP filters every chunk.

    filt = SafetyFilter(cfg)
    filt.reset(rgb, pmap, instruction, out_dir)        # episode start, before the VLA moves
    filt.load(folder)                                  # or: the h saved earlier in folder, without calling the VLM
    filt.set_base(base)                                # with cfg robot: world pose of the URDF root, every episode
    filt.observe(eef_pos, eef_rot, width, closing, joints)  # every control step (used only by api; joints only with cfg robot)
    actions, info = filt.filter(actions, eef_pos, view)  # every chunk, before executing it (view: subtask only)

With cfg robot (h_input api), the robot is its whole body: every chunk, the joints for the EEF poses the chunk would
reach are solved by IK and the links' points are checked too (robot_model.py, api.py).

rgb and pmap come from an environment adapter (e.g. vlm_cbf/libero_camera.py): the image the VLM sees and the world
point of each of its pixels. Episode start (define_safe_set), saved in out_dir; cfg["h_input"] picks the path:

api (default), two VLM calls in one conversation; the VLM combines given functions (api.py):
    1. same call as scene (an answer_1.txt already in out_dir is reused instead)  -> prompt_1.txt, answer_1.txt, regions.json
    2. robotseg env: SAM2 cuts the object out of each box (box_masks.py)           -> masks.npz
    3. masks + pointmap -> one world point cloud per region name                   -> objects.npz
    4. barrier_api prompt with the statistics of each point cloud: code defining external and internal constraints
                                                                                   -> prompt_2.txt, answer_2.txt
    While the robot carries a named object, held.py follows its points (cfg["held_object"]).
scene (kept for comparison), two VLM calls; h(x, scene) with scene = pmap:  -> rgb.png, scene.npz, scene.html
    1. barrier prompt + rgb (with the world axis directions read from pmap): expected motion,   -> prompt_1.txt,
       hazards, and the image boxes whose 3D points the VLM needs                                  answer_1.txt, regions.json
    2. barrier_code prompt with statistics of pmap inside each box: code defining h(x, scene)   -> prompt_2.txt, answer_2.txt
    The VLM never gets pmap itself: only the axis sentence and the box statistics. h reads pmap when it runs.
subtask, three VLM calls in one conversation, made before the evaluation by LIBERO-Safety/vlm_risk/ask_subtask.py
(the evaluation loads them, no VLM call): hazards, then always + subtasks with the functions of subtask_api.py, then a
box per object name of the code -> regions.json, masks.npz (box_masks.py), objects.npz (one point cloud per name).
    Every chunk (cfg subtask.track): view = (rgb, pmap, robot pixels) of now; the SAM2 tracker (sam2_stream.py) finds
    every named object again and its points (without the robot's pixels) replace the old ones, except for the held
    object, which held.py moves with the gripper. With cfg subtask.accumulate the new points are instead added to the
    object's earlier ones at the pose ICP finds (object_track.py), the held object's too. With cfg subtask.shapes
    (and accumulate) an object also starts with the hidden part of its SAM3D mesh of the first image: the mesh points
    behind the surface the camera saw (LIBERO-Safety/vlm_risk/sam3d_shapes.py, names of avoid, avoid_except_gripper,
    is_grasped, is_released whose mesh fits the seen points), so its back is there before the camera ever sees it.
    With cfg subtask.fixed_shape (and accumulate) that first shape stays: ICP only poses it every chunk, and the chunk's
    new points are used only in that chunk (object_track.py).
    Then the plan picks the subtask of every action (on the chunk pi05 proposes), and its avoid, limit_speed and
    limit_tilt go into the QP for that action; keep_gripper overwrites that gripper action, no_closing and no_opening
    stop it from changing. when(condition, call) (12/23) applies its call where the VLM's condition is true.
objects (mask pipeline, kept for comparison):
    1. VLM, objects prompt: the object categories in the image         -> objects_answer.txt, names.json
       (thinking level cfg["vlm"]["names_effort"]; they only tell GroundingDINO what to look for)
    2. robotseg env: GroundingDINO + SAM2, one mask per instance,      -> masks.npz, marks.png
       numbered "0", "1", ... (segment.py, GAIA's detection steps)
    3. masks + pointmap -> one world point cloud per number             -> objects.npz
    4. VLM, barrier_objects prompt + marks.png (numbered outlines):    -> barrier_prompt.txt, barrier_answer.txt
       code defining h(x, objects). The VLM itself tells what each number is.
"""
import json
import re
import subprocess
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from vlm_cbf import api, barrier, custom, gemini, held, object_track, pointcloud, qp_filter, revise, robot_model, sam2_stream, subtask_api

ROOT = Path(__file__).resolve().parents[1]


def ask_barrier(image, prompt, cfg, out_dir):
    (out_dir / "barrier_prompt.txt").write_text(prompt)
    answer, usage = gemini.ask(image, prompt, cfg)
    (out_dir / "barrier_answer.txt").write_text(answer)
    return answer, usage


def read_regions(answer):
    """The boxes the VLM listed: the last ```json block (or the last [...]) of its answer. [] if none can be read."""
    blocks = re.findall(r"```json\s*(.*?)```", answer, re.S) or re.findall(r"(\[\s*\{.*\}\s*\])", answer, re.S)
    try:
        regions = json.loads(blocks[-1])
        return [{"name": str(r["name"]), "box": [float(v) for v in r["box"]]} for r in regions]
    except Exception:
        return []


def first_call(rgb, pmap, instruction, cfg, out_dir):
    """1st VLM call, the same for scene and api; not made if out_dir already has its answer. Returns the conversation
    so far, the answer, the regions, the prompt values and the usage."""
    np.savez_compressed(out_dir / "scene.npz", scene=pmap.astype(np.float32))
    height, width = pmap.shape[:2]
    fill = {"{instruction}": instruction, "{height}": str(height), "{width}": str(width),
            "{axes}": pointcloud.axes_text(pmap)}
    if (out_dir / "answer_1.txt").exists():
        prompt, answer, usage = (out_dir / "prompt_1.txt").read_text(), (out_dir / "answer_1.txt").read_text(), None
    else:
        prompt = fill_in((ROOT / cfg["vlm"]["barrier_prompt"]).read_text(), fill)
        answer, usage = gemini.chat([gemini.user_message(prompt, rgb)], cfg["vlm"])
    messages = [gemini.user_message(prompt, rgb), {"role": "assistant", "content": answer}]
    regions = read_regions(answer)
    for name, text in (("prompt_1.txt", prompt), ("answer_1.txt", answer), ("regions.json", json.dumps(regions, indent=1))):
        (out_dir / name).write_text(text)
    return messages, answer, regions, fill, usage


def second_call(messages, prompt, cfg, out_dir):
    answer, usage = gemini.chat(messages + [gemini.user_message(prompt)], cfg["vlm"])
    (out_dir / "prompt_2.txt").write_text(prompt)
    (out_dir / "answer_2.txt").write_text(answer)
    return answer, usage


def scene_safe_set(rgb, pmap, instruction, cfg, out_dir):
    """h gets the whole pointmap; two VLM calls in one conversation. Returns (h input, both answers, usage)."""
    pointcloud.save_html(pmap, rgb, out_dir / "scene.html")
    messages, answer_1, regions, fill, usage_1 = first_call(rgb, pmap, instruction, cfg, out_dir)
    fill["{regions}"] = pointcloud.region_stats(pmap, regions)
    prompt_2 = fill_in((ROOT / cfg["vlm"]["barrier_code_prompt"]).read_text(), fill)
    answer_2, usage_2 = second_call(messages, prompt_2, cfg, out_dir)
    answer = f"[First answer]\n{answer_1}\n\n[Second answer]\n{answer_2}"
    return pmap, answer, {"barrier_1": usage_1, "barrier_2": usage_2}


def api_safe_set(rgb, pmap, instruction, cfg, config_path, out_dir):
    """The VLM combines the functions of api.py over one point cloud per region. Same return as above."""
    messages, answer_1, regions, _, usage_1 = first_call(rgb, pmap, instruction, cfg, out_dir)
    subprocess.run([cfg["segment"]["python"], str(ROOT / "vlm_cbf" / "box_masks.py"), str(out_dir), "--config",
                    str(config_path)], check=True)
    masks = np.load(out_dir / "masks.npz")
    objects = pointcloud.region_objects(pmap, regions, [masks[str(i)] for i in range(len(regions))])
    np.savez_compressed(out_dir / "objects.npz", **objects)
    prompt_2 = fill_in((ROOT / cfg["vlm"]["barrier_api_prompt"]).read_text(),
                       {"{objects}": pointcloud.object_stats(objects)})
    answer_2, usage_2 = second_call(messages, prompt_2, cfg, out_dir)
    answer = f"[First answer]\n{answer_1}\n\n[Second answer]\n{answer_2}"
    return objects, answer, {"barrier_1": usage_1, "barrier_2": usage_2}


def fill_in(template, fill):
    for key, value in fill.items():
        template = template.replace(key, value)
    return template


def ask_object_names(rgb, cfg, out_dir):
    answer, usage = gemini.ask(rgb, (ROOT / cfg["objects_prompt"]).read_text(), cfg, cfg.get("names_effort"))
    (out_dir / "objects_answer.txt").write_text(answer)
    names = list(dict.fromkeys(json.loads(re.search(r"\[.*\]", answer, re.S).group(0))))  # each category once
    (out_dir / "names.json").write_text(json.dumps(names, indent=1))
    return names, usage


def segment(cfg, config_path, out_dir):
    """Runs segment.py in the robotseg env on out_dir/rgb.png + names.json. Returns {"0": mask, "1": mask, ...}."""
    subprocess.run([cfg["python"], str(ROOT / "vlm_cbf" / "segment.py"), str(out_dir), "--config", str(config_path)],
                   check=True)
    masks = np.load(out_dir / "masks.npz")
    return {number: masks[number] for number in masks.files}


def objects_safe_set(rgb, pmap, instruction, cfg, config_path, out_dir):
    """Mask pipeline, kept for comparison: h gets one point cloud per numbered object. Same return as above."""
    _, usage_names = ask_object_names(rgb, cfg["vlm"], out_dir)
    objects = pointcloud.object_points(pmap, segment(cfg["segment"], config_path, out_dir))
    np.savez_compressed(out_dir / "objects.npz", **objects)
    prompt = (ROOT / cfg["vlm"]["barrier_objects_prompt"]).read_text().replace("{instruction}", instruction)
    prompt = prompt.replace("{objects}", pointcloud.summary(objects))
    marks = np.array(Image.open(out_dir / "marks.png").convert("RGB"))
    answer, usage = ask_barrier(marks, prompt, cfg["vlm"], out_dir)
    return objects, answer, {"objects": usage_names, "barrier": usage}


def define_safe_set(rgb, pmap, instruction, cfg, config_path, out_dir):
    """Returns {h_input, barrier_answer, usage}; the VLM's h is called as h(x, h_input).
    barrier_answer holds all the VLM wrote (both answers in the scene path); h is its last python block."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_dir / "rgb.png")
    if cfg["h_input"] == "api":
        h_input, answer, usage = api_safe_set(rgb, pmap, instruction, cfg, config_path, out_dir)
    elif cfg["h_input"] == "scene":
        h_input, answer, usage = scene_safe_set(rgb, pmap, instruction, cfg, out_dir)
    else:
        h_input, answer, usage = objects_safe_set(rgb, pmap, instruction, cfg, config_path, out_dir)
    return {"h_input": h_input, "barrier_answer": answer, "usage": usage}


class SafetyFilter:
    """An error in the VLM's h code never stops the episode: it is recorded in self.errors and the actions pass
    through unfiltered (the whole episode if h cannot be built, otherwise only the chunk where it failed)."""

    def __init__(self, cfg, config_path, log_dir=None):
        """log_dir: where the SAM2 tracker (h_input subtask) writes its messages."""
        self.cfg = cfg
        self.config_path = config_path
        self.h = self.safe_set = self.held = self.plan = None
        self.rot = np.eye(3)
        self.errors = []
        self.body = robot_model.RobotModel(cfg["robot"], ROOT / cfg["robot"]["urdf"]) if cfg.get("robot") else None
        self.joints = None
        self.tracks = cfg["h_input"] == "subtask" and cfg["subtask"]["track"]  # the caller passes a view every chunk
        self.tracker, self.track_names, self.log_dir = None, [], Path(log_dir or ".")
        self.reviser = revise.Reviser(cfg) if cfg.get("revise") else None  # the caller starts it every episode (revise.py)

    def set_base(self, base):
        """With cfg robot: world pose (4, 4) of the URDF root link, at the start of every episode."""
        if self.body is not None:
            self.body.start_episode(base)

    def reset(self, rgb, pmap, instruction, out_dir):
        if self.cfg["h_input"] == "subtask":
            raise NotImplementedError("h_input subtask: ask first (LIBERO-Safety/vlm_risk/ask_subtask.py), then load()")
        safe_set = define_safe_set(rgb, pmap, instruction, self.cfg, self.config_path, out_dir)
        self.set_h(safe_set["barrier_answer"], safe_set["h_input"])
        return safe_set

    def load(self, folder):
        """Instead of reset: the h saved in folder by an earlier run with the same h_input. No VLM call."""
        folder = Path(folder)
        if self.cfg["h_input"] in ("api", "subtask"):
            h_input = dict(np.load(folder / "objects.npz"))
        else:
            h_input = np.load(folder / "scene.npz")["scene"].astype(float)
        methods = folder / "methods.txt"  # subtask: the VLM's own methods, added to the plan of answer_2.txt (custom.py)
        self.set_h((folder / "answer_2.txt").read_text(), h_input, methods.read_text() if methods.exists() else None)
        self.shapes = self.load_shapes(folder.name)
        if self.tracks and self.plan is not None:
            try:
                self.start_tracker(folder)
            except Exception:
                self.errors.append({"where": "tracker", "error": traceback.format_exc()})
                self.track_names = []  # no tracking in this episode: the first image's points stay

    def load_shapes(self, scene):
        """With cfg subtask.shapes: the hidden parts of this scene's SAM3D meshes are added to the objects' first-image
        points. Returns their names (none without the option or the file)."""
        folder = self.cfg["subtask"].get("shapes") if self.cfg["h_input"] == "subtask" else None
        path = ROOT / folder / scene / "hidden.npz" if folder else None
        if self.safe_set is None or path is None or not path.exists():
            return set()
        hidden = {name: points for name, points in np.load(path).items() if len(points)}
        for name, points in hidden.items():
            seen = self.safe_set.objects.get(name, np.empty((0, 3)))
            self.safe_set.move(name, np.vstack([seen, points]))
        return set(hidden)

    def start_tracker(self, folder):
        """Gives the SAM2 tracker the first image and the mask of every box (regions.json, masks.npz)."""
        regions = json.loads((folder / "regions.json").read_text())
        self.track_names = [r["name"] for r in regions]
        if self.cfg["subtask"].get("accumulate"):
            fixed = self.cfg["subtask"].get("fixed_shape", False)
            self.object_tracks = {name: object_track.TrackedObject(self.safe_set.objects.get(name, np.empty((0, 3))), fixed)
                                  for name in dict.fromkeys(self.track_names)}
        if not regions:
            return
        masks = np.load(folder / "masks.npz")
        if self.tracker is None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.tracker = sam2_stream.Tracker(self.config_path, self.cfg["segment"]["python"], self.log_dir / "tracker.log")
        rgb = np.array(Image.open(folder / "rgb.png").convert("RGB"))
        self.tracker.start(rgb, [masks[str(i)] for i in range(len(regions))])

    def set_h(self, answer, h_input, methods=None):
        self.h, self.safe_set, self.held, self.plan, self.errors = None, None, None, None, []
        self.ref_rot, self.was_held, self.track_names, self.object_tracks, self.shapes = None, set(), [], {}, set()
        self.tilt_refs = {}  # limit_tilt(degrees): the EEF orientation when it began to apply, in always and in the subtasks
        self.skipped = {}  # skip_unsafe(): {constraint that applies now: whether it is left out}
        self.last_action = None  # the last action sent (qp speed_gamma: the speed before the next chunk)
        self.closing = False     # whether the last gripper action closed the gripper (no_closing, no_opening)
        try:
            code = barrier.extract_code(answer)
            if self.cfg["h_input"] == "subtask":
                self.plan = subtask_api.Plan(code, self.cfg)
                self.safe_set = api.SafeSet(None, h_input, self.cfg.get("avoid_margin"))
                self.held = held.HeldObject(self.safe_set, self.plan.names())  # not the objects only methods use
                self.h = self.safe_set.h
            elif self.cfg["h_input"] == "api":
                self.safe_set = api.SafeSet(code, h_input, self.cfg.get("avoid_margin"))
                self.held = held.HeldObject(self.safe_set) if self.cfg["held_object"] else None
                self.h = self.safe_set.h
            else:
                h = barrier.make_barrier(code, h_input)
                self.h = lambda x, k=0: h(x)
        except Exception:
            self.errors.append({"where": "reset", "error": traceback.format_exc()})
        if methods and self.plan is not None:
            try:
                self.plan.add(barrier.extract_code(methods))
            except Exception:  # the plan alone still runs
                self.errors.append({"where": "methods", "error": traceback.format_exc()})

    def observe(self, eef_pos, eef_rot, width, closing, joints=None):
        """Robot state of this control step: EEF pose (3,), (3, 3), finger width (m), whether the last gripper
        action closes the gripper, and (cfg robot) the URDF joint values {name: value}."""
        self.rot = np.asarray(eef_rot, dtype=float)
        self.joints, self.closing = joints, bool(closing)
        if getattr(self, "ref_rot", None) is None:
            self.ref_rot = self.rot.copy()  # the orientation at the start of the episode (limit_tilt)
        if self.body is not None and self.body.eef is None:
            self.body.set_eef(joints, np.asarray(eef_pos, dtype=float), self.rot)
        if self.held is not None:
            self.held.update(np.asarray(eef_pos, dtype=float), self.rot, width, closing)
            if self.safe_set.held is not None:
                self.was_held.add(self.safe_set.held)

    def look(self, view):
        """Optional, before the policy is asked: starts tracking on this view, so filter() with the same view waits less."""
        if self.h is not None and self.plan is not None and self.tracker is not None and self.track_names:
            try:
                self.tracker.send(view[0])
            except OSError:  # the tracker stopped: filter() records it
                pass

    def filter(self, actions, eef_pos, view=None, full=None):
        """view (h_input subtask): (rgb, pmap, robot pixels) of now, rendered as at the episode start. full (cfg revise): all
        actions the policy gave, of which actions are the first."""
        out, info = self.filter_once(actions, eef_pos, view, full)
        self.last_action = np.asarray(out, dtype=float)[-1]  # the chunk is sent in full, its last action last
        return out, info

    def filter_once(self, actions, eef_pos, view=None, full=None):
        if self.h is None:
            return actions, {"status": "no_h"}
        s, eef_pos, internal = self.safe_set, np.asarray(eef_pos, dtype=float), {}
        try:
            if self.plan is not None:
                return self.filter_subtask(np.asarray(actions, dtype=float), eef_pos, view, full)
            if s is not None and self.body is not None:
                xbar, rbar = qp_filter.nominal(actions, eef_pos, self.rot, self.cfg["qp"])
                points, moves = self.body.predict(self.joints, xbar, rbar)
                s.start(eef_pos, self.rot, xbar, rbar, {"points": points, "moves": moves, "parts": self.body.parts,
                                                        "links": self.body.links, "gripper": self.body.gripper})
            elif s is not None:
                s.start(eef_pos, self.rot)
            if s is not None:
                internal = {"speed_cap": s.speed_cap, "own_internal": s.own_internal}
            out, info = qp_filter.filter_chunk(actions, eef_pos, self.h, self.cfg["qp"], **internal)
            return out, {**info, "held": s.held if s else None}
        except Exception:
            self.errors.append({"where": "filter", "error": traceback.format_exc()})
            if self.reviser is not None:
                self.reviser.last = None  # this chunk went out unfiltered
            return actions, {"status": "error"}

    def filter_subtask(self, actions, eef_pos, view, full=None):
        info = {}
        if view is not None and self.tracker is not None and self.track_names:
            info["tracked_pixels"] = self.update_points(*view, eef_pos) # SAM2 추적으로 물체 point cloud 갱신 
            if self.object_tracks:
                info["object_tracks"] = {name: t.note for name, t in self.object_tracks.items()}
        index, skipped, tilt_refs = self.plan.index, self.skipped, dict(self.tilt_refs)
        out, solved = self.solve(actions, eef_pos)
        if self.reviser is not None: # 물을 제약(Reviser.due)이 있으면 제약마다 한 번 묻고, 바뀌었으면 이 chunk를 다시 푼다
            info["revised"] = []
            while names := self.reviser.due(solved, actions, out):
                r = self.reviser.ask(names, self, view[0], np.asarray(full, dtype=float), out, solved, eef_pos)
                info["revised"].append(r)
                if r["changed"]: # 새 버전은 원래 제약에 이어서 걸린다. 지금 원래보다 더 위험하다고 하는 것만 새로 시작한 제약으로 본다 (skip_unsafe)
                    on = {n: False for n in r["goes_on"]} if any(skipped.get(n) is False for n in names) else {}
                    refs = {new: tilt_refs[n] for n, new in zip(names, r["new"]) if n in tilt_refs}
                    skipped, tilt_refs = {**skipped, **on}, {**tilt_refs, **refs}
                    self.plan.index, self.skipped, self.tilt_refs = index, dict(skipped), dict(tilt_refs)
                    out, solved = self.solve(actions, eef_pos)
            self.reviser.last = view[0], actions, out, solved["changed_by"] + solved["changed_too"]
        return out, {**info, **solved}

    def solve(self, actions, eef_pos):
        """Filters the chunk with the points and the plan of now."""
        s, info = self.safe_set, {}
        xbar, rbar = qp_filter.nominal(actions, eef_pos, self.rot, self.cfg["qp"]) # pi05 action 그대로 갔을 때의 경로 예측
        if self.plan.whens(): # when(조건, 호출)의 조건이 보는 로봇·물체 위치 준비 (world가 xbar를 고치므로 복사본)
            s.external, s.internal = [], []
            s.start(eef_pos, self.rot, xbar.copy(), rbar.copy(), self.whole_body(xbar, rbar))
        world = subtask_api.World(s, self.was_held, xbar, rbar, actions[:, 6] > 0, self.closing) # subtask 조건이 보는 예측
        steps = self.plan.update(world) # action마다 걸 제약 목록
        self.errors += [{"where": f"condition {name}", "error": e} for name, e in world.errors.items()]
        ratio, speed_max = np.array([subtask_api.speed_ratio(step) for step in steps]), None
        if ratio.min() < 1: # limit_speed(비율): pi05의 이동과 회전(12/22)을 그 비율로 줄인 것에서 시작하고, QP도 그 이동 속도를 넘지 못함
            pace = np.linalg.norm(actions[:, :3] * self.cfg["qp"]["meters_per_action"], axis=1) * self.cfg["qp"]["control_hz"]
            speed_max, xbar, rbar = np.where(ratio < 1, ratio * pace, np.inf), world.xbar, world.rbar
            actions = np.hstack([actions[:, :6] * ratio[:, None], actions[:, 6:]])
            info["speed_ratio"] = ratio.tolist()
        active = {subtask_api.text(c): c for step in steps for c in step} # 이 chunk에서 한 번이라도 걸리는 제약
        on = {name: np.array([c in step for step in steps]) for name, c in active.items()} # 제약마다 걸리는 action
        avoids = [c for c in active.values() if isinstance(c, api.Avoid)]
        s.external = [c for c in avoids if c.object in s.objects]
        s.internal = [c for c in active.values() if isinstance(c, api.LimitSpeed)]
        s.start(eef_pos, self.rot, xbar, rbar, self.whole_body(xbar, rbar)) # 로봇 point point cloud, 물체의 point cloud, h(x) 준비
        own = [(name, custom.Method(c.h, s, self.cfg["qp"]["grad_eps"], self.cfg["subtask"].get("method_margin", 0.0)), on[name]) # VLM이 직접 쓴 h
               for name, c in active.items() if isinstance(c, custom.Custom) and (c.not_held is None or c.not_held != s.held)]
        if self.cfg["subtask"].get("skip_unsafe_start"): # 적용되기 시작할 때 이미 위험한 제약은 안전해질 때까지 뺀다
            info["skipped"] = self.skip_unsafe(on, own, xbar)
        h_on = None # h 열마다 걸리는 action (avoid 하나에 몸 부분마다 열 하나)
        if s.external:
            h_on = np.repeat([on[subtask_api.text(c)] for c in s.external], len(s.part_names), axis=0).T
        out, qp_info = qp_filter.filter_chunk(actions, eef_pos, s.h, self.cfg["qp"], speed_cap=s.speed_cap, # CBF-QP로 위치 action 수정.
                                              own_internal=s.own_internal, prev_action=self.last_action,
                                              h_on=h_on, speed_on=on.get("limit_speed()"), custom=own, speed_max=speed_max)
        self.errors += [{"where": f"custom {name}", "error": e} for name, e in qp_info.get("custom_errors", {}).items()]
        if "limit_tilt()" in active:
            out[:, 3:6], tilt_info = qp_filter.limit_tilt( # 기울기 제한으로 회전 action 수정
                actions[:, 3:6], self.rot, self.ref_rot, active["limit_tilt()"].max_deg, self.cfg["qp"], on["limit_tilt()"])
            qp_info.update(tilt_info)
        qp_info.update(self.limit_tilt_change(out, eef_pos, steps))
        for name, c in active.items():
            if isinstance(c, subtask_api.KeepGripper):
                out[on[name], 6] = 1.0 if c.state == "closed" else -1.0 # 그리퍼 덮어쓰기
            if isinstance(c, subtask_api.When):
                info.setdefault("when", {})[name] = on[name].tolist() # 조건이 참이었던 action
        stopped = world.closing != (actions[:, 6] > 0) # no_closing·no_opening이 막은 그리퍼 action
        if stopped.any():
            out[stopped, 6] = np.where(world.closing[stopped], 1.0, -1.0)
            info["gripper_stopped"] = stopped.tolist()
        info["changed_by"] = self.changed_by(active, on, qp_info, out[:, :3] - actions[:, :3], stopped, world.closing)
        info["changed_too"] = self.changed_too(active, on, qp_info, actions[:, 6] > 0)
        return out, {**qp_info, **info, "held": s.held, "subtask": self.plan.index, # 마지막 action의 subtask
                     "subtasks": self.plan.steps, "active": list(active), "columns": s.columns(), # action마다, chunk에서 걸린 것 전부
                     "missing": sorted({c.object for c in avoids} - set(s.objects))}

    def changed_too(self, active, on, info, closing):
        """The plan's own constraints that changed pi05's actions in this chunk, but for its speed: avoid, limit_tilt, keep_gripper."""
        s, names = self.safe_set, set()
        names |= {subtask_api.text(s.external[j // len(s.part_names)]) for _, j, _ in info["bind_h"]}  # a column of h per body part
        if any(not where.startswith("when(") for where in info.get("tilt_by", [])):
            names |= {name for name, c in active.items() if isinstance(c, (subtask_api.LimitTilt, subtask_api.TiltChange))}
        names |= {name for name, c in active.items() if isinstance(c, subtask_api.KeepGripper) and (on[name] & (closing != (c.state == "closed"))).any()}
        return sorted(names)

    def changed_by(self, active, on, info, moved, stopped, closing):
        """The constraints the VLM wrote itself (its methods and when(...)) that changed pi05's actions in this chunk: a step
        moved by over 0.05 cm or turned by over 0.1 degrees elsewhere, or the gripper. Slower does not count, stopped does."""
        far = np.linalg.norm(moved * self.cfg["qp"]["meters_per_action"], axis=1).max() > 0.0005
        names = {name for _, name in info.get("bind_custom", [])} if far else set()
        for name, c in active.items():
            if isinstance(c, subtask_api.When):
                if isinstance(c.call, subtask_api.GripperStays):
                    hit = (on[name] & stopped & (closing == (c.call.state == "closed"))).any()
                elif isinstance(c.call, subtask_api.SpeedRatio):
                    hit = c.call.ratio == 0
                else:
                    hit = name in info.get("tilt_by", [])
                if hit:
                    names.add(name)
        return sorted(names)

    def skip_unsafe(self, on, own, xbar):
        """A constraint (avoid, avoid_except_gripper or one of the VLM's methods) that is already unsafe, h < 0, when it
        begins to apply is left out until it is safe, h >= 0; from then on it applies as usual (12/26, user).
        on: {name: the actions it applies to}, changed in place. h is taken where each action of the unchanged chunk starts.
        The avoid of the held object does not apply, so it begins again when the object is released.
        Returns {name: the actions it was left out of}."""
        s, n, left = self.safe_set, len(self.safe_set.part_names), {}
        h = np.array([s.h(x, k) for k, x in enumerate(xbar[:-1])])
        lowest = {subtask_api.text(c): h[:, i * n:(i + 1) * n].min(axis=1) for i, c in enumerate(s.external) if c.object != s.held}
        before, self.skipped = self.skipped, {}
        for name, method, _ in own:
            try:
                lowest[name] = method.values(xbar[:-1]).min(axis=1)
            except Exception:  # qp_filter leaves it out of this chunk and records the error; the next chunk is not a new start
                if name in before:
                    self.skipped[name] = before[name]
        for name, low in lowest.items():
            applied, skip = on[name].copy(), before.get(name)  # skip None: it did not apply until now
            for k in range(len(applied)):
                skip = bool(low[k] < 0) and skip is not False if applied[k] else None
                on[name][k] = applied[k] and not skip
            if skip is not None:
                self.skipped[name] = skip
            if (applied & ~on[name]).any():
                left[name] = (applied & ~on[name]).tolist()
        return left

    def whole_body(self, xbar, rbar):
        """The points of the whole arm along the EEF poses of the chunk (IK), for SafeSet.start (None without cfg robot)."""
        if self.body is None:
            return None
        points, moves = self.body.predict(self.joints, xbar, rbar)
        return {"points": points, "moves": moves, "parts": self.body.parts, "links": self.body.links, "gripper": self.body.gripper}

    def limit_tilt_change(self, out, eef_pos, steps):
        """limit_tilt(degrees), action by action: changes the rotation part of out. The orientation it is measured from is
        that of the action it begins with, kept until an action without it (Plan.tilt_limits: always, the subtasks and
        every when(...) one each)."""
        info, before, limits = {}, out[:, 3:6].copy(), [self.plan.tilt_limits(step) for step in steps]
        for where in sorted({*self.tilt_refs, *(where for limit in limits for where in limit)}):
            start = out[:, 3:6].copy()
            for k, limit in enumerate(limits):
                max_deg = limit.get(where)
                if max_deg is None:
                    self.tilt_refs.pop(where, None)
                    continue
                if where not in self.tilt_refs:
                    self.tilt_refs[where] = qp_filter.nominal(out, eef_pos, self.rot, self.cfg["qp"])[1][k]
                out[:, 3:6], now = qp_filter.limit_tilt(out[:, 3:6], self.rot, self.tilt_refs[where], max_deg,
                                                        self.cfg["qp"], np.arange(len(out)) == k)
                now["tilt_slack_max"] = max(now["tilt_slack_max"], info.get("tilt_slack_max", 0.0))
                info = {**info, **now, "tilt_change_max": float(np.abs(out[:, 3:6] - before).max())}
            turn = np.linalg.norm((out[:, 3:6] - start) * self.cfg["qp"]["radians_per_action"], axis=1).max()
            if turn > np.radians(0.1):
                info["tilt_by"] = info.get("tilt_by", []) + [where] # 회전을 바꾼 limit_tilt
        return info

    def update_points(self, rgb, pmap, robot, eef_pos):
        """Tracks every box on this frame. Each named object (the union of its boxes, without the robot's pixels,
        eroded by 2 pixels as in box_masks.py) gets its new points, unless it is held or its mask is empty.
        With cfg subtask.accumulate: its accumulated points instead (object_track.py), the held object's too.
        eef_pos: EEF position now (the orientation is the last observe's). Returns the number of pixels per name."""
        masks, s, pixels, moved = self.tracker.track(rgb), self.safe_set, {}, []
        for name in dict.fromkeys(self.track_names):
            mask = np.any([m for m, n in zip(masks, self.track_names) if n == name], axis=0) & ~robot
            mask = ndimage.binary_erosion(mask, np.ones((3, 3), bool), iterations=2)
            pixels[name] = int(mask.sum())
            points = pointcloud.mask_points(pmap, mask) if mask.any() else np.empty((0, 3))
            if name in self.object_tracks:
                points = self.object_tracks[name].update(points, (eef_pos, self.rot), name == s.held)
                if name == s.held:
                    s.held_points = (points - eef_pos) @ self.rot  # in the EEF frame
                    continue
            if name != s.held and len(points):
                s.move(name, points)
                moved.append(name)
        if self.held is not None:
            self.held.saw(moved)  # the EEF pose these points were seen from (held.py)
        return pixels

    def close(self):
        if self.tracker is not None:
            self.tracker.close()

    def columns(self):
        """A name for each value of h (api), the names of all the plan's calls (subtask), else None."""
        if self.plan is not None:
            return [subtask_api.text(c) for c in self.plan.always + [c for t in self.plan.subtasks for c in t.constraints]]
        return self.safe_set.columns() if self.safe_set is not None else None
