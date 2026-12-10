"""Depth image -> 3D points in the world frame, an HTML 3D view of them, what the VLM is told about them
(axis directions, statistics per image box), and one point cloud per object mask.

Conventions (any environment): `K` is an OpenCV pinhole matrix (x right, y down, z forward, pixel (0, 0) at the
top-left), `T_world_cam` is the 4x4 pose of that OpenCV camera in the world frame, depth is in meters along z.
"""
import base64
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FLAT = 0.01     # m, height range of a flat surface
VOXEL = 0.005   # m, spacing of object points
LINK = 0.03     # m, points closer than this belong together (drop_strays)
STRAY = 0.15    # smaller groups than this share of the object's points are dropped


def pointmap(depth, K, T_world_cam):
    """depth (H, W) -> (H, W, 3) world point of every pixel."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3).T
    cam = np.linalg.inv(K) @ pixels * depth.reshape(-1)
    world = T_world_cam[:3, :3] @ cam + T_world_cam[:3, 3:]
    return world.T.reshape(h, w, 3)


def save_html(pmap, rgb, path):
    """Saves every point of the pointmap, in its image color, as an HTML page to rotate with the mouse
    (template scene_viewer.html; three.js comes from a CDN when the page opens). The view starts at the
    image-center point, seen from the camera's side (bottom of the image)."""
    h, w = pmap.shape[:2]
    target = pmap[h // 2, w // 2]
    toward_camera = pmap[-1, w // 2] - pmap[0, w // 2]
    toward_camera[2] = 0
    eye = target + 1.2 * toward_camera / np.linalg.norm(toward_camera) + [0, 0, 0.8]
    fill = {
        "__N__": f"{h * w:,}",
        "__XYZ__": base64.b64encode(pmap.astype("<f4").tobytes()).decode(),
        "__RGB__": base64.b64encode(rgb.astype(np.uint8).tobytes()).decode(),
        "__TARGET__": str(target.tolist()),
        "__EYE__": str(eye.tolist()),
    }
    page = (Path(__file__).parent / "scene_viewer.html").read_text()
    for key, value in fill.items():
        page = page.replace(key, value)
    Path(path).write_text(page)


def axes_text(pmap):
    """Which world axis grows when moving right and when moving down in the image, as one sentence for the VLM.
    Uses the median step between neighboring pixels, so depth jumps at object edges do not matter."""
    def axis(step):
        i = int(np.argmax(np.abs(step[:2])))
        return ("+" if step[i] > 0 else "-") + "xy"[i]
    right = np.median((pmap[:, 1:] - pmap[:, :-1]).reshape(-1, 3), axis=0)
    down = np.median((pmap[1:] - pmap[:-1]).reshape(-1, 3), axis=0)
    return (f"In the image, moving right goes toward world {axis(right)} and moving down goes toward world "
            f"{axis(down)}.")


def box_pixels(box, height, width):
    """[ymin, xmin, ymax, xmax] normalized to 0-1000 -> pixel rows r0:r1 and columns c0:c1 (clipped to the image)."""
    ymin, xmin, ymax, xmax = (float(v) for v in box)
    r0, r1 = int(np.clip(ymin * height / 1000, 0, height)), int(np.clip(ymax * height / 1000, 0, height))
    c0, c1 = int(np.clip(xmin * width / 1000, 0, width)), int(np.clip(xmax * width / 1000, 0, width))
    return r0, r1, c0, c1


def axis_stats(pts):
    """One line per axis: min / 10th percentile / median / 90th percentile / max (meters)."""
    lines = []
    for i, name in enumerate("xyz"):
        if len(pts):
            q = np.percentile(pts[:, i], [0, 10, 50, 90, 100])
            lines.append(f"  {name}: min {q[0]:.3f}, p10 {q[1]:.3f}, median {q[2]:.3f}, p90 {q[3]:.3f}, max {q[4]:.3f}")
    return lines


def region_stats(pmap, regions):
    """regions: [{"name", "box"}] from the VLM. One text block per region: the number of points in the box and axis_stats."""
    lines = []
    for region in regions:
        r0, r1, c0, c1 = box_pixels(region["box"], *pmap.shape[:2])
        pts = pmap[r0:r1, c0:c1].reshape(-1, 3)
        lines.append(f"- {region['name']}, box {list(region['box'])} (pixel rows {r0}-{r1}, columns {c0}-{c1}): "
                     f"{len(pts)} points")
        lines += axis_stats(pts)
    return "\n".join(lines) if lines else "(no regions were given)"


def object_stats(objects):
    """One text block per object point cloud: the number of points and axis_stats."""
    lines = []
    for name, pts in objects.items():
        lines += [f"- {name}: {len(pts)} points"] + axis_stats(pts)
    return "\n".join(lines) if lines else "(no regions were given)"


def is_flat(pmap, mask):
    """Whether the mask is a flat horizontal surface (e.g. a patch of the table)."""
    return np.ptp(np.percentile(pmap[mask][:, 2], [1, 99])) < FLAT


def grow_surface(pmap, mask):
    """Extends a flat surface to the connected pixels at the same height (e.g. a table patch to the visible table)."""
    labels, _ = ndimage.label(np.abs(pmap[..., 2] - np.median(pmap[mask][:, 2])) < FLAT / 2)
    return np.isin(labels, np.unique(labels[mask & (labels > 0)])) | mask


def drop_strays(points):
    """Drops small groups of points away from the rest (mask pixels that fell on the background): points closer than
    LINK belong together, and a group with less than STRAY of all points is dropped.
    The pairs closer than LINK come as one array (query_pairs). Before 12/10, sparse_distance_matrix gave the same
    groups but kept every pair with its distance in a dictionary: 15-30x slower, a quarter of an evaluation episode."""
    pairs = cKDTree(points).query_pairs(LINK, output_type="ndarray")
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    _, group = connected_components(links, directed=False)
    return points[(np.bincount(group) >= STRAY * len(points))[group]]


def thin(points):
    """At most one point per VOXEL cube."""
    return points[np.unique(np.round(points / VOXEL), axis=0, return_index=True)[1]]


def region_objects(pmap, regions, masks):
    """The VLM's regions and their masks -> {name: (N, 3) world points}. A repeated name gets a number; an empty mask
    falls back to its whole box."""
    objects = {}
    for region, mask in zip(regions, masks):
        name, k = region["name"], 2
        while name in objects:
            name, k = f"{region['name']}_{k}", k + 1
        if not mask.any():
            r0, r1, c0, c1 = box_pixels(region["box"], *pmap.shape[:2])
            mask = np.zeros(pmap.shape[:2], bool)
            mask[r0:r1, c0:c1] = True
        objects[name] = mask_points(pmap, mask)
    return objects


def mask_points(pmap, mask):
    """World points of one object's mask: a flat surface grows to the visible surface, stray groups are dropped."""
    return thin(pmap[grow_surface(pmap, mask)]) if is_flat(pmap, mask) else drop_strays(thin(pmap[mask]))


def object_points(pmap, masks):
    """{name: (H, W) bool mask} -> {name: (N, 3) world points}."""
    return {name: pmap[mask] for name, mask in masks.items()}


def summary(objects):
    """One line per object: center and size of its axis-aligned box, in meters."""
    lines = []
    for name, pts in objects.items():
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        center, size = (lo + hi) / 2, hi - lo
        lines.append(f"- {name}: center ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}), "
                     f"size ({size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f}), {len(pts)} points")
    return "\n".join(lines)
