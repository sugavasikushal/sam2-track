"""Drawing masks and click markers on frames."""
import cv2
import numpy as np

# Object ID -> (name, RGB colour)
OBJECTS = {
    1: ("person", (255, 80, 80)),
    2: ("helmet", (60, 200, 255)),
    3: ("other", (120, 230, 90)),
}


def overlay_masks(frame, masks, alpha=0.5):
    """Blend each object's boolean mask onto an RGB frame.

    masks: {object_id: HxW boolean array}
    """
    out = frame.copy()
    for obj_id, mask in masks.items():
        if not mask.any():
            continue
        color = np.array(OBJECTS[obj_id][1], dtype=np.float32)
        out[mask] = ((1 - alpha) * out[mask] + alpha * color).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, OBJECTS[obj_id][1], 2)
    return out


def draw_clicks(frame, clicks):
    """Green dot = include, red dot = exclude."""
    out = frame.copy()
    for x, y, label in clicks:
        color = (0, 255, 0) if label == 1 else (255, 0, 0)
        cv2.circle(out, (int(x), int(y)), 6, color, -1)
        cv2.circle(out, (int(x), int(y)), 7, (255, 255, 255), 1)
    return out


def binary_mask(masks, shape):
    """Single-channel PNG where each pixel holds its object ID (0 = background)."""
    out = np.zeros(shape[:2], dtype=np.uint8)
    for obj_id, mask in masks.items():
        out[mask] = obj_id
    return out
