"""LIBERO(-Safety) adapter: one camera image as the policy sees it, plus its world pointmap.

MuJoCo renders with pixel (0, 0) at the bottom-left, so the OpenCV image is `raw[::-1]`. The policy (and the
videos) use `raw[::-1, ::-1]` (LIBERO-Safety/benchmark_scripts/eval_pi05.py, preprocess), i.e. the OpenCV image
mirrored left-right. The pointmap is computed in the OpenCV image and mirrored the same way, so pixel (r, c) of
the returned rgb and pointmap is the same point. Same pixel mapping as eval_aegis.py (view_points).
mirror=False gives the OpenCV image instead (left and right as the camera sees them, as in the task instructions:
SafeLIBERO long task2 "left plate"). The default (mirror=True) is what LIBERO-Safety's saved answers were made with.
robosuite's get_camera_extrinsic_matrix already turns the MuJoCo camera axes into OpenCV axes.
Checked by tests/check_vlm_cbf_libero.py.
"""
import mujoco
import numpy as np
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map

from vlm_cbf import pointcloud

ROBOT_BODIES = ("robot0_", "gripper0_", "mount0_")  # name prefixes of the robot's bodies in robosuite


def columns(mirror):
    return slice(None, None, -1) if mirror else slice(None)


def render_view(env, camera, size, mirror=True):
    """Renders `camera` at size x size. Returns rgb (size, size, 3) uint8 and its pointmap (size, size, 3)."""
    rgb, depth = env.sim.render(height=size, width=size, camera_name=camera, depth=True)
    depth = get_real_depth_map(env.sim, depth)
    K = get_camera_intrinsic_matrix(env.sim, camera, size, size)
    pmap = pointcloud.pointmap(depth[::-1], K, get_camera_extrinsic_matrix(env.sim, camera))
    return rgb[::-1, columns(mirror)].copy(), pmap[:, columns(mirror)].copy()


def robot_pixels(env, camera, size, mirror=True):
    """(size, size) bool: the pixels of render_view that show the robot itself (its geoms, from a segmentation render).
    On a real robot the same mask comes from rendering the robot model at its joint angles."""
    return body_pixels(env, camera, size, ROBOT_BODIES, mirror)


def body_pixels(env, camera, size, prefixes, mirror=True):
    """(size, size) bool: the pixels of render_view that show the geoms of the bodies whose names start with prefixes."""
    model = env.sim.model
    names = [model.body_id2name(b) or "" for b in model.geom_bodyid]
    geoms = np.array([i for i, name in enumerate(names) if name.startswith(tuple(prefixes))])
    seg = env.sim.render(height=size, width=size, camera_name=camera, segmentation=True)  # (H, W, 2): type, id
    mask = (seg[..., 0] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[..., 1], geoms)
    return mask[::-1, columns(mirror)].copy()
