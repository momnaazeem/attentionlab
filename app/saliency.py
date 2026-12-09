"""Bottom-up visual saliency for AttentionLab.

Pipeline: OpenCV spectral-residual saliency + three attention priors
(center bias, face boost, text-block boost). Everything here is a
*prediction* model — it estimates where eyes are likely to go first;
it is not a real eye-tracking measurement.
"""
from __future__ import annotations

import io
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

GRID_SIZE = 32


def _center_bias(shape: Tuple[int, int]) -> np.ndarray:
    """Gaussian weight peaked at the image center (viewers start near center)."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    cx, cy = w / 2.0, h / 2.0
    sigma = 0.42 * max(w, h)
    return np.exp(-(((x - cx) ** 2) + ((y - cy) ** 2)) / (2.0 * sigma ** 2))


def _face_boost(gray: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Add weight where a Haar cascade finds faces (people draw the eye)."""
    boost = np.zeros(shape, dtype=np.float32)
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            return boost
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for (x, y, w, h) in faces:
            boost[y:y + h, x:x + w] += 0.9
        if len(faces):
            boost = cv2.GaussianBlur(boost, (0, 0), sigmaX=max(shape) / 18.0)
    except Exception:
        # Face detection is a bonus prior; never fail the pipeline for it.
        return np.zeros(shape, dtype=np.float32)
    return boost


def _text_boost(gray: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Boost large high-contrast blocks (headlines / big text pull attention).

    Uses MSER region detection; falls back to edge density if MSER finds
    nothing usable.
    """
    boost = np.zeros(shape, dtype=np.float32)
    h, w = shape
    try:
        mser = cv2.MSER_create(_min_area=max(60, (h * w) // 4000), _max_area=(h * w) // 6)
        regions, _ = mser.detectRegions(gray)
        mask = np.zeros(shape, dtype=np.uint8)
        for region in regions:
            if len(region) < 20:
                continue
            cv2.fillPoly(mask, [region.reshape(-1, 1, 2)], 1)
        if mask.sum() > 0:
            boost = cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(np.float32) * 0.45
    except Exception:
        boost = np.zeros(shape, dtype=np.float32)
    if boost.max() <= 0:
        # Fallback: dense edges usually mean text or detailed graphics.
        edges = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
        boost = cv2.GaussianBlur(edges, (0, 0), sigmaX=6.0) * 0.8
    return cv2.GaussianBlur(boost, (0, 0), sigmaX=max(shape) / 40.0)


def compute_saliency(image_bgr: np.ndarray) -> np.ndarray:
    """Return a normalized (0..1) float32 saliency map for a BGR image."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # OpenCV >= 5 renamed the class to StaticSaliencySpectralResidual.
    if hasattr(cv2.saliency, "StaticSaliencySpectralResidual_create"):
        sal_obj = cv2.saliency.StaticSaliencySpectralResidual_create()
    else:
        sal_obj = cv2.saliency.SaliencySpectralResidual_create()
    ok, sal = sal_obj.computeSaliency(image_bgr)
    if not ok or sal is None:
        # Extremely defensive fallback: local contrast.
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=8.0)
        sal = cv2.absdiff(gray, blur).astype(np.float32) / 255.0
    sal = sal.astype(np.float32)
    if sal.max() > 1.5:  # spectral residual returns 0..255 in some builds
        sal = sal / 255.0

    combined = sal * 1.15
    combined += _center_bias((h, w)).astype(np.float32) * 0.30 * (sal.mean() + 0.25)
    combined += _face_boost(gray, (h, w)) * 0.9
    combined += _text_boost(gray, (h, w)) * 0.7

    combined = cv2.GaussianBlur(combined, (0, 0), sigmaX=max(h, w) / 60.0)
    lo, hi = float(combined.min()), float(combined.max())
    if hi - lo < 1e-6:
        return np.full((h, w), 0.5, dtype=np.float32)
    return ((combined - lo) / (hi - lo)).astype(np.float32)


def heatmap_png_bytes(saliency: np.ndarray) -> bytes:
    """Transparent PNG heatmap: blue->green->yellow->red, alpha from saliency."""
    sal_u8 = np.clip(saliency * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(sal_u8, cv2.COLORMAP_JET)  # BGR jet ~ blue..red
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    # Alpha ramps in only where attention is meaningful, so the design stays
    # visible underneath in "mixed" view.
    alpha = np.clip((saliency - 0.18) / 0.82, 0.0, 1.0)
    alpha = np.power(alpha, 0.8) * 235.0
    rgba = np.dstack([color, alpha.astype(np.uint8)])
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def saliency_grid(saliency: np.ndarray, size: int = GRID_SIZE) -> List[List[float]]:
    """Downsample the saliency map to a size x size grid of 0..1 floats."""
    small = cv2.resize(saliency, (size, size), interpolation=cv2.INTER_AREA)
    return [[round(float(v), 4) for v in row] for row in small]


def gaze_order(saliency: np.ndarray, count: int = 5) -> List[dict]:
    """Top attention peaks via non-maximum suppression.

    Peaks are picked by strength, then ordered with an F-pattern reading
    prior (top-left first) so the sequence mimics a natural scan path.
    """
    h, w = saliency.shape
    work = saliency.copy()
    radius = max(12, int(min(h, w) * 0.09))
    peaks: List[Tuple[float, int, int]] = []
    for _ in range(count * 3):
        idx = int(np.argmax(work))
        y, x = divmod(idx, w)
        strength = float(work[y, x])
        if strength < 0.08:
            break
        peaks.append((strength, x, y))
        x0, x1 = max(0, x - radius), min(w, x + radius)
        y0, y1 = max(0, y - radius), min(h, y + radius)
        work[y0:y1, x0:x1] = 0.0
    peaks.sort(key=lambda p: -p[0])
    peaks = peaks[:count]
    # F-pattern prior: sort by row bands first, then left-to-right, but keep
    # the single strongest peak first if it sits in the top half.
    def scan_key(p: Tuple[float, int, int]) -> Tuple[int, int]:
        _, x, y = p
        return (int((y / h) * 3), x)

    ordered = sorted(peaks, key=scan_key)
    if peaks and peaks[0] in ordered and ordered.index(peaks[0]) > 1 and peaks[0][2] < h * 0.5:
        ordered.remove(peaks[0])
        ordered.insert(0, peaks[0])
    return [
        {
            "order": i + 1,
            "x": round(x / w, 4),
            "y": round(y / h, 4),
            "strength": round(strength, 4),
        }
        for i, (strength, x, y) in enumerate(ordered)
    ]
