"""Tests for the video and mask code (no SAM2 model needed)."""
import numpy as np

from sam2track.masks import binary_mask, overlay_masks
from sam2track.video import extract_frames, read_frame, write_video


def test_video_round_trip(tmp_path):
    frames = [np.full((64, 96, 3), i * 40, np.uint8) for i in range(5)]
    video = write_video(frames, tmp_path / "in.mp4", fps=10)
    count, fps = extract_frames(video, tmp_path / "frames")
    assert count == 5
    assert round(fps) == 10
    assert read_frame(tmp_path / "frames", 0).shape == (64, 96, 3)


def test_masks():
    frame = np.zeros((20, 20, 3), np.uint8)
    mask = np.zeros((20, 20), bool)
    mask[5:10, 5:10] = True
    assert overlay_masks(frame, {1: mask})[7, 7].any()
    assert not frame.any()  # input is not modified
    assert binary_mask({2: mask}, frame.shape)[7, 7] == 2
