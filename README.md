# SAM2 Track: Interactive Video Object Segmentation

Click on an object in an MP4 video and track its segmentation mask across
frames using Meta's [SAM 2](https://github.com/facebookresearch/sam2).

## Features
- Click-based selection, with include and exclude clicks for refinement
- Separate masks for a person, a helmet and one other object
- Tracking forwards and backwards from the clicked frame
- Outputs an overlay video and per-frame PNG masks

## How it works
1. OpenCV splits the video into JPEG frames.
2. Your clicks are sent to SAM 2 as point prompts.
3. SAM 2's memory carries each object's mask to the other frames.
4. Masks are blended onto the frames and re-encoded as MP4.

## Setup
Needs Python 3.10+. An NVIDIA GPU is strongly recommended; CPU is very slow.
On Windows, WSL is recommended.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python app.py

Open the local URL printed in the terminal. Model weights download on first run.

## Tests

    pip install pytest
    python -m pytest

## Limitations
- Processes the first 300 frames, resized to at most 1280 px
- Output video has no audio
- One object per category
