"""Object names -> one numbered mask per object instance. Runs in the robotseg env.

Same detection steps as GAIA (real2sim2real_pipeline_airlab_twin/our_method/pipeline/extraction.py,
_predict_boxes_with_gsam and _postprocess_boxes_and_masks, same thresholds):
    1. GroundingDINO once, all names in one caption ("bowl. plate. mug") -> every box above the thresholds.
       Several boxes per name = several instances.
    2. Boxes: of two boxes with related phrases where one (almost) lies inside the other, drop the smaller one;
       but a box holding two or more much smaller ones is a group box, drop it instead.
    3. SAM2 per box, the candidate mask with the best predicted IoU, small specks removed.
    4. Masks: if two overlap by more than 80% of the smaller one, drop the smaller one.
GroundingDINO's phrases are not reliable names (word pieces, merged names), so the masks are only numbered.
The barrier VLM sees the numbers in marks.png and tells the objects apart itself (GAIA instead asks the VLM once
per object to correct the phrase).

The main process (another env) calls this as a script once per episode and reads the files back:
    <dir>/rgb.png, <dir>/names.json  ->  <dir>/masks.npz (bool (H, W) per object, keys "0", "1", ...),
                                         <dir>/marks.png (numbered outlines, shown to the VLM)

    /home/airlab/anaconda3/envs/robotseg/bin/python vlm_cbf/segment.py <dir> --config configs/vlm_cbf.yaml
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

COLORS = [(255, 60, 60), (60, 200, 60), (60, 120, 255), (255, 190, 0), (220, 70, 240), (0, 210, 210)]


def load_models(cfg):
    sys.path[:0] = [cfg["gdino_repo"], cfg["sam2_repo"]]
    import groundingdino.datasets.transforms as T
    from groundingdino.util.inference import load_model
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    dino = load_model(f"{cfg['gdino_repo']}/groundingdino/config/GroundingDINO_SwinT_OGC.py", cfg["gdino_ckpt"])
    transform = T.Compose([T.RandomResize([800], max_size=1333), T.ToTensor(),
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    sam = SAM2ImagePredictor(build_sam2(cfg["sam2_cfg"], cfg["sam2_ckpt"]))
    return dino, transform, sam


def detect(dino, transform, rgb, names, cfg):
    """Step 1. Pixel boxes (N, 4) x1 y1 x2 y2, and the phrase of each."""
    from groundingdino.util.inference import predict

    image, _ = transform(Image.fromarray(rgb), None)
    boxes, _, phrases = predict(model=dino, image=image, caption=". ".join(names),
                                box_threshold=cfg["box_threshold"], text_threshold=cfg["text_threshold"])
    h, w = rgb.shape[:2]
    cx, cy, bw, bh = boxes.numpy().T
    return np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], axis=1), phrases


def area(box):
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def prune_boxes(boxes, phrases, cfg):
    """Step 2. Indices of the boxes to keep."""
    removed, holds = set(), {}
    for i, j in itertools.combinations(range(len(boxes)), 2):
        if phrases[i] not in phrases[j] and phrases[j] not in phrases[i]:
            continue
        small, large = (i, j) if area(boxes[i]) < area(boxes[j]) else (j, i)
        overlap = area(np.r_[np.maximum(boxes[i][:2], boxes[j][:2]), np.minimum(boxes[i][2:], boxes[j][2:])])
        if overlap < cfg["box_inside"] * area(boxes[small]):
            continue
        if area(boxes[small]) < cfg["box_much_smaller"] * area(boxes[large]):
            holds.setdefault(large, set()).add(small)
        else:
            removed.add(small)
    removed |= {large for large, smalls in holds.items() if len(smalls) >= 2}
    return [k for k in range(len(boxes)) if k not in removed]


def best_mask(sam, box, min_size):
    """Step 3. The SAM2 candidate with the best score, connected parts smaller than min_size pixels removed."""
    masks, scores, _ = sam.predict(box=box, multimask_output=True)
    mask = (masks[scores.argmax()] > 0).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    big = [k for k in range(1, len(stats)) if stats[k, cv2.CC_STAT_AREA] >= min_size]
    return np.isin(labels, big)


def prune_masks(masks, keep, cfg):
    """Step 4. Indices (from keep) of the masks to keep."""
    removed = set()
    for i, j in itertools.combinations(keep, 2):
        if i in removed or j in removed:
            continue
        a, b = masks[i], masks[j]
        if (a & b).sum() > cfg["mask_overlap"] * min(a.sum(), b.sum()):
            removed.add(j if a.sum() > b.sum() else i)
    return [k for k in keep if k not in removed]


def draw_marks(rgb, masks):
    """Colored outline and number per mask; the object itself stays unpainted so the VLM sees how it looks."""
    shot = rgb.copy()
    for i, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(shot, contours, -1, COLORS[i % len(COLORS)], 2)
    for i, mask in enumerate(masks):  # numbers after all outlines, at the point deepest inside the mask
        depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(depth.argmax(), depth.shape)
        (w, h), _ = cv2.getTextSize(str(i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(shot, (x - w // 2 - 3, y - h // 2 - 3), (x + w // 2 + 3, y + h // 2 + 3), (0, 0, 0), -1)
        cv2.putText(shot, str(i), (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return shot


def main(args):
    cfg = yaml.safe_load(Path(args.config).read_text())["segment"]
    d = Path(args.dir)
    rgb = np.array(Image.open(d / "rgb.png").convert("RGB"))
    names = json.loads((d / "names.json").read_text())

    dino, transform, sam = load_models(cfg)
    boxes, phrases = detect(dino, transform, rgb, names, cfg)
    keep = prune_boxes(boxes, phrases, cfg)
    sam.set_image(rgb)
    min_size = int(np.sqrt(rgb.shape[0] * rgb.shape[1]) / 10)  # GAIA's remove_small_objects size
    masks = {k: best_mask(sam, boxes[k], min_size) for k in keep}
    keep = prune_masks(masks, [k for k in keep if masks[k].any()], cfg)
    masks = [masks[k] for k in keep]
    print(f"{len(boxes)} boxes -> {len(masks)} objects", flush=True)

    np.savez_compressed(d / "masks.npz", **{str(i): mask for i, mask in enumerate(masks)})
    Image.fromarray(draw_marks(rgb, masks)).save(d / "marks.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("--config", required=True)
    main(parser.parse_args())
