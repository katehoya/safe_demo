"""SAM 3D Objects wrapper: (RGB, mask, metric pointmap) -> mesh + layout pose."""
import sys
from pathlib import Path

import torch

from .geometry import CV_TO_P3D


class Sam3DReconstructor:
    def __init__(self, repo, config, seed=42):
        repo = Path(repo)
        sys.path[:0] = [str(repo), str(repo / "notebook")]
        from inference import Inference  # SAM 3D notebook API (sam-3d-objects/notebook/inference.py)

        self.model = Inference(str(config), compile=False)
        self.seed = seed

    def __call__(self, rgb, mask, pointmap_cv=None):
        """
        rgb: (H, W, 3) uint8, mask: (H, W) bool.
        pointmap_cv: (H, W, 3) OpenCV camera points in meters (NaN = invalid),
                     or None to let SAM 3D estimate depth itself (MoGe).
        Returns mesh (trimesh, GLB obj frame, vertex colors) and the raw SAM 3D layout:
        rotation (wxyz quaternion), translation (p3d frame), scale (local axes).
        """
        pointmap = None
        if pointmap_cv is not None:
            # SAM 3D takes a given pointmap as-is in the PyTorch3D camera frame.
            pointmap = torch.from_numpy(pointmap_cv * CV_TO_P3D).float()

        out = self.model(rgb, mask, seed=self.seed, pointmap=pointmap)
        result = {"mesh": out["glb"]}
        for key in ("rotation", "translation", "scale"):
            result[key] = out[key].detach().cpu().numpy().reshape(-1)
        del out
        torch.cuda.empty_cache()
        return result
