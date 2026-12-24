"""Video reading and writing."""
from pathlib import Path

import cv2
import imageio.v2 as imageio


def extract_frames(video_path, out_dir, max_frames=300, max_side=1280):
    """Save frames as 00000.jpg, 00001.jpg, ... (the layout SAM2 expects).

    Returns (number_of_frames, fps).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    while count < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        cv2.imwrite(str(out_dir / f"{count:05d}.jpg"), frame)
        count += 1
    cap.release()
    if count == 0:
        raise ValueError("The video has no readable frames.")
    return count, fps


def read_frame(frame_dir, index):
    """Return one extracted frame as an RGB array."""
    frame = cv2.imread(str(Path(frame_dir) / f"{int(index):05d}.jpg"))
    if frame is None:
        raise ValueError(f"Frame {index} not found.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def write_video(frames, out_path, fps):
    """Write RGB frames to a browser-playable H.264 MP4."""
    with imageio.get_writer(str(out_path), fps=fps, codec="libx264",
                            macro_block_size=2) as writer:
        for frame in frames:
            writer.append_data(frame)
    return str(out_path)
