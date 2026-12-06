"""
Pure vision utility functions. No state, no side effects. Just math.
"""
import cv2
import numpy as np
from PIL import Image


def shrink_image(img: Image.Image, max_side: int) -> Image.Image:
    """Downscale PIL image so its longest side <= max_side."""
    w, h = img.size
    s = max_side / max(w, h)
    if s >= 1.0:
        return img
    return img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)

def compute_iou(a: tuple, b: tuple) -> float:
    """Intersection over Union for two bounding boxes."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0

def get_specular_mask(bgr: np.ndarray, spec_v: int = 210, spec_s: int = 70) -> np.ndarray:
    """Identify glare/specular reflections in BGR image."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > spec_v) & (hsv[..., 1] < spec_s)) | (hsv[..., 2] > 245)

def suppress_specular(bgr: np.ndarray, spec_v: int = 210, spec_s: int = 70) -> np.ndarray:
    """Inpaint specular highlights using median blur."""
    m = get_specular_mask(bgr, spec_v, spec_s)
    if m.mean() < 0.01:
        return bgr
    med = cv2.medianBlur(bgr, 31)
    out = bgr.copy()
    out[m] = med[m]
    return out

def match_part(label: str, parts: list) -> str:
    """Match a VLM label to a known part name."""
    lab = label.lower().strip()
    if lab in parts:
        return lab
    cands = [p for p in parts if p in lab or lab in p]
    if cands:
        return max(cands, key=len)
    if "glass" in lab or "window" in lab:
        return "front door glass"
    return None

