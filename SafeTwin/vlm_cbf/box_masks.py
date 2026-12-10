"""The VLM's image boxes -> one mask per box with SAM2. Runs in the robotseg env.

    <dir>/rgb.png, <dir>/regions.json  ->  <dir>/masks.npz (bool (H, W) per box, keys "0", "1", ...)
The masks are eroded by 2 pixels so that their edge does not catch the background behind the object.

    /home/airlab/anaconda3/envs/robotseg/bin/python vlm_cbf/box_masks.py <dir> [<dir> ...] --config configs/vlm_cbf.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from segment import best_mask


def main(args):
    cfg = yaml.safe_load(Path(args.config).read_text())["segment"]
    sys.path.insert(0, cfg["sam2_repo"])
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sam = SAM2ImagePredictor(build_sam2(cfg["sam2_cfg"], cfg["sam2_ckpt"]))
    for d in map(Path, args.dirs):
        rgb = np.array(Image.open(d / "rgb.png").convert("RGB"))
        h, w = rgb.shape[:2]
        sam.set_image(rgb)
        masks = {}
        for i, region in enumerate(json.loads((d / "regions.json").read_text())):
            y0, x0, y1, x1 = region["box"]
            mask = best_mask(sam, np.array([x0 * w, y0 * h, x1 * w, y1 * h]) / 1000, int(np.sqrt(h * w) / 10))
            inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
            masks[str(i)] = inner if inner.any() else mask
        np.savez_compressed(d / "masks.npz", **masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--config", required=True)
    main(parser.parse_args())
