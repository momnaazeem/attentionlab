"""Bundled demo samples: loads samples/*.png + samples/*_result.json cache.

The cached results are pre-computed with the real saliency pipeline
(heatmap/grid/gaze) plus authored element analysis, so DEMO_MODE demos
never fail. Run scripts/make_samples.py to regenerate them.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

SAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples"
)

# sample id -> display name (fallback if the cache json is missing a name)
SAMPLE_NAMES = {
    "bakery-confusing": "Bakery Sale Flyer (confusing)",
    "bakery-fixed": "Bakery Sale Flyer (fixed)",
    "abaya-ad": "Abaya Instagram Ad",
    "gym-poster": "Gym Membership Poster",
}


def list_samples() -> List[dict]:
    out: List[dict] = []
    if not os.path.isdir(SAMPLES_DIR):
        return out
    for sample_id in SAMPLE_NAMES:
        png = os.path.join(SAMPLES_DIR, f"{sample_id}.png")
        if os.path.exists(png):
            out.append({
                "id": sample_id,
                "name": SAMPLE_NAMES[sample_id],
                "image_url": f"/samples/{sample_id}.png",
            })
    return out


def sample_image_path(sample_id: str) -> Optional[str]:
    path = os.path.join(SAMPLES_DIR, f"{sample_id}.png")
    return path if os.path.exists(path) else None


def cached_result(sample_id: str) -> Optional[dict]:
    path = os.path.join(SAMPLES_DIR, f"{sample_id}_result.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def heatmap_path(sample_id: str) -> Optional[str]:
    path = os.path.join(SAMPLES_DIR, f"{sample_id}_heatmap.png")
    return path if os.path.exists(path) else None
