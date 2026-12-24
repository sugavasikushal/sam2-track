"""SAM2 Track: click an object in a video, then track it."""
import shutil
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from sam2track.masks import OBJECTS, binary_mask, draw_clicks, overlay_masks
from sam2track.tracker import Tracker
from sam2track.video import extract_frames, read_frame, write_video

NAMES = {name: obj_id for obj_id, (name, _) in OBJECTS.items()}
tracker = None


def get_tracker():
    global tracker
    if tracker is None:
        tracker = Tracker()
    return tracker


def render(session, frame_idx):
    frame = read_frame(session["frames"], frame_idx)
    masks = get_tracker().preview(session["state"], frame_idx, session["clicks"])
    frame = overlay_masks(frame, masks)
    for (f, _), pts in session["clicks"].items():
        if f == frame_idx:
            frame = draw_clicks(frame, pts)
    return frame


def load_video(video_path):
    if not video_path:
        return None, gr.update(value=0, maximum=1), None
    work = Path(tempfile.mkdtemp(prefix="sam2track_"))
    count, fps = extract_frames(video_path, work / "frames")
    session = {"work": work, "frames": work / "frames", "count": count,
               "fps": fps, "clicks": {},
               "state": get_tracker().open(work / "frames")}
    slider = gr.update(value=0, maximum=max(count - 1, 1))
    return session, slider, read_frame(session["frames"], 0)


def show_frame(session, frame_idx):
    if session is None:
        return None
    return render(session, min(int(frame_idx), session["count"] - 1))


def add_click(session, frame_idx, name, mode, evt: gr.SelectData):
    if session is None:
        raise gr.Error("Upload a video first.")
    frame_idx = min(int(frame_idx), session["count"] - 1)
    x, y = evt.index
    label = 1 if mode == "include" else 0
    key = (frame_idx, NAMES[name])
    if label == 0 and not session["clicks"].get(key):
        raise gr.Error("Add an 'include' click for this object first.")
    session["clicks"].setdefault(key, []).append((x, y, label))
    return render(session, frame_idx)


def clear_clicks(session, frame_idx):
    if session is None:
        return None
    session["clicks"].clear()
    return show_frame(session, frame_idx)


def track(session):
    if session is None or not session["clicks"]:
        raise gr.Error("Upload a video and click an object first.")
    results = get_tracker().propagate(
        session["state"], session["clicks"], session["count"])

    work = session["work"]
    mask_dir = work / "masks"
    shutil.rmtree(mask_dir, ignore_errors=True)
    mask_dir.mkdir()

    def frames():
        for i, masks in enumerate(results):
            frame = read_frame(session["frames"], i)
            cv2.imwrite(str(mask_dir / f"{i:05d}.png"),
                        binary_mask(masks, frame.shape))
            yield overlay_masks(frame, masks)

    video = write_video(frames(), work / "tracked.mp4", session["fps"])
    archive = shutil.make_archive(str(work / "masks"), "zip", mask_dir)
    return video, archive


with gr.Blocks(title="SAM2 Track") as demo:
    gr.Markdown("# SAM2 Track\nUpload an MP4, pick a frame, click the object, "
                "then track it. Only the first 300 frames are processed.")
    session = gr.State()
    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Input video")
            name = gr.Radio(list(NAMES), value="person", label="Object")
            mode = gr.Radio(["include", "exclude"], value="include",
                            label="Click type")
        with gr.Column():
            slider = gr.Slider(0, 1, value=0, step=1, label="Frame")
            image = gr.Image(label="Click on the object", interactive=False)
            with gr.Row():
                clear_btn = gr.Button("Clear clicks")
                track_btn = gr.Button("Track", variant="primary")
    video_out = gr.Video(label="Tracked video")
    masks_out = gr.File(label="Masks (PNG, pixel value = object ID)")

    video_in.change(load_video, video_in, [session, slider, image])
    slider.release(show_frame, [session, slider], image)
    image.select(add_click, [session, slider, name, mode], image)
    clear_btn.click(clear_clicks, [session, slider], image)
    track_btn.click(track, session, [video_out, masks_out])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
