"""SAM2 video tracking one frame at a time, in the robotseg env (a separate process that stays up).

Tracker (used from any env) starts this file with cfg segment.python once and talks to it over pipes:
    start(rgb, masks) -> (K, H, W) bool   the first frame and one mask per object (e.g. box_masks.py's masks)
    track(rgb)        -> (K, H, W) bool   the same objects on the next frame
Each message is 8 bytes of length and an .npz. The official SAM2VideoPredictor reads the whole video in init_state;
here its frame loader is replaced by a store that the frames are added to one by one, and propagate_in_video runs on
the newest frame only (SAM2 itself is a streaming model: each frame uses the memory of the earlier ones). Memory of
frames older than KEEP is dropped: SAM2 attends to the prompted frame, the last 6 frames and object pointers of the
last 16 frames.
    /home/airlab/anaconda3/envs/robotseg/bin/python vlm_cbf/sam2_stream.py --config configs/vlm_cbf_subtask.yaml
"""
import argparse
import io
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

KEEP = 16


def write(pipe, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    pipe.write(struct.pack("<Q", len(data)) + data)
    pipe.flush()


def read(pipe):
    head = pipe.read(8)
    if len(head) < 8:
        return None
    return dict(np.load(io.BytesIO(pipe.read(struct.unpack("<Q", head)[0]))))


class Tracker:
    """The client. log: file for the tracker process's messages."""

    def __init__(self, config_path, python, log):
        self.log = open(log, "a")
        self.proc = subprocess.Popen([python, __file__, "--config", str(config_path)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.log)

    def ask(self, **arrays):
        write(self.proc.stdin, **arrays)
        reply = read(self.proc.stdout)
        if reply is None:
            raise RuntimeError(f"the SAM2 tracker stopped (see {self.log.name})")
        return reply["masks"]

    def start(self, rgb, masks):
        return self.ask(rgb=rgb, masks=np.asarray(masks, bool))

    def track(self, rgb):
        return self.ask(rgb=rgb)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.log.close()


class Frames:
    """Stands in for the video frames of SAM2VideoPredictor: only the newest frame is kept, as SAM2 preprocesses it."""

    def __init__(self, size, device):
        import torch
        self.torch, self.size, self.device = torch, size, device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
        self.store, self.height, self.width = {}, None, None

    def add(self, t, rgb):
        from PIL import Image
        self.height, self.width = rgb.shape[:2]
        img = np.array(Image.fromarray(rgb).resize((self.size, self.size))) / 255.0   # as sam2.utils.misc does
        img = self.torch.from_numpy(img).permute(2, 0, 1).float().to(self.device)
        self.store = {t: (img - self.mean) / self.std}

    def __getitem__(self, t):
        return self.store[t]

    def __len__(self):
        return 1


def serve(cfg):
    sys.path.insert(0, cfg["sam2_repo"])
    import torch
    from sam2 import sam2_video_predictor
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(cfg["sam2_cfg"], cfg["sam2_ckpt"])
    frames = Frames(predictor.image_size, predictor.device)
    sam2_video_predictor.load_video_frames = lambda **kw: (frames, frames.height, frames.width)
    pipe_in, pipe_out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # the pipe carries only replies
    state, t = None, 0
    while (msg := read(pipe_in)) is not None:
        with torch.inference_mode():
            if "masks" in msg:
                state, t = None, 0
                torch.cuda.empty_cache()
                frames.add(0, msg["rgb"])
                state = predictor.init_state(video_path=None)
                for i, mask in enumerate(msg["masks"]):
                    predictor.add_new_mask(state, 0, i, mask)
            else:
                t += 1
                frames.add(t, msg["rgb"])
                state["num_frames"] = t + 1
            for _, _, logits in predictor.propagate_in_video(state, start_frame_idx=t, max_frame_num_to_track=0):
                masks = (logits[:, 0] > 0).cpu().numpy()
            for out in state["output_dict_per_obj"].values():
                for old in [k for k in out["non_cond_frame_outputs"] if k < t - KEEP]:
                    del out["non_cond_frame_outputs"][old]
        write(pipe_out, masks=masks)


if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    serve(yaml.safe_load(Path(parser.parse_args().config).read_text())["segment"])
