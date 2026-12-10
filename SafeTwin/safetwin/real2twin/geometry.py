"""Camera geometry and SAM 3D frame conversions.

Frames
    cam    OpenCV camera (x right, y down, z forward), meters. All SafeTwin outputs use it.
    p3d    PyTorch3D camera (x left, y up, z forward), used inside SAM 3D.
    local  SAM 3D object frame (z-up) in which the layout pose is defined.
    obj    frame of the exported GLB mesh (SAM 3D rotates local z-up -> y-up on export).

SAM 3D relations (row vectors, checked in the sam3d_objects source)
    v_obj = v_local @ GLB_FROM_LOCAL                  postprocessing_utils.to_glb
    v_p3d = (v_local * scale) @ R(q) + t              scene_visualizer.object_pointcloud
    v_cam = v_p3d * CV_TO_P3D                         camera_to_pytorch3d_camera = diag(-1, -1, 1)
"""
import numpy as np

CV_TO_P3D = np.array([-1.0, -1.0, 1.0])  # elementwise sign flip, its own inverse
GLB_FROM_LOCAL = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def depth_to_pointmap(depth, K):
    """(H, W) depth in meters -> (H, W, 3) OpenCV camera points (NaN where depth is NaN)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], -1).astype(np.float32)


def quaternion_to_matrix(q):
    """(w, x, y, z) -> 3x3 rotation, same convention as pytorch3d.transforms.quaternion_to_matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def sam3d_pose_to_cam(rotation, translation, scale):
    """SAM 3D layout (quaternion wxyz, translation, scale) -> pose of the GLB mesh in the cam frame.

    Returns R (3, 3), t (3,), s (3,) with v_cam = R @ (s * v_obj) + t.
    Column form of the chain above: v_local = B v_obj, v_p3d = Rq^T (scale * v_local) + t, v_cam = D v_p3d.
    """
    D = np.diag(CV_TO_P3D)
    B = GLB_FROM_LOCAL
    R = D @ quaternion_to_matrix(rotation).T @ B
    s = np.abs(B).T @ np.asarray(scale, dtype=np.float64)  # local-axis scale expressed on obj axes
    t = D @ np.asarray(translation, dtype=np.float64)
    return R, t, s


def pose_matrix(R, t, s=(1.0, 1.0, 1.0)):
    """4x4 matrix of v -> R @ (s * v) + t."""
    M = np.eye(4)
    M[:3, :3] = R * np.asarray(s)[None, :]
    M[:3, 3] = t
    return M


def transform_points(M, points):
    return points @ M[:3, :3].T + M[:3, 3]
