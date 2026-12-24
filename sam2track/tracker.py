"""Thin wrapper around the SAM2 video predictor."""
from contextlib import nullcontext

import numpy as np
import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor

DEFAULT_MODEL = "facebook/sam2.1-hiera-small"


class Tracker:
    def __init__(self, model_id=DEFAULT_MODEL):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor = SAM2VideoPredictor.from_pretrained(
            model_id, device=self.device)

    def _context(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def open(self, frame_dir):
        with torch.inference_mode(), self._context():
            return self.predictor.init_state(
                video_path=str(frame_dir),
                offload_video_to_cpu=True,
                offload_state_to_cpu=True)

    def _add(self, state, frame_idx, obj_id, clicks):
        points = np.array([[x, y] for x, y, _ in clicks], dtype=np.float32)
        labels = np.array([label for _, _, label in clicks], dtype=np.int32)
        _, ids, logits = self.predictor.add_new_points_or_box(
            inference_state=state, frame_idx=frame_idx, obj_id=obj_id,
            points=points, labels=labels)
        return (logits[list(ids).index(obj_id)] > 0).cpu().numpy().squeeze(0)

    def preview(self, state, frame_idx, clicks):
        """Masks for one frame. clicks: {(frame_idx, obj_id): [(x, y, label)]}"""
        masks = {}
        with torch.inference_mode(), self._context():
            for (f, obj_id), pts in clicks.items():
                if f == frame_idx and pts:
                    self.predictor.reset_state(state)
                    masks[obj_id] = self._add(state, f, obj_id, pts)
        return masks

    def propagate(self, state, clicks, num_frames):
        """Track every clicked object through the video, in both directions.

        Objects are tracked one at a time, so each can be first clicked
        on a different frame. Returns a list of {obj_id: mask} per frame.
        """
        results = [{} for _ in range(num_frames)]
        obj_ids = sorted({obj for (_, obj), pts in clicks.items() if pts})
        with torch.inference_mode(), self._context():
            for obj_id in obj_ids:
                self.predictor.reset_state(state)
                prompts = {f: p for (f, o), p in clicks.items()
                           if o == obj_id and p}
                for f, pts in sorted(prompts.items()):
                    self._add(state, f, obj_id, pts)
                start = min(prompts)
                for reverse in (False, True):
                    if reverse and start == 0:
                        continue
                    for f, _, logits in self.predictor.propagate_in_video(
                            state, start_frame_idx=start, reverse=reverse):
                        results[f][obj_id] = (logits[0] > 0).cpu().numpy().squeeze(0)
        return results
