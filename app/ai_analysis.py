"""AI design analysis via the Anthropic API (Claude vision).

Returns a validated dict in the fixed AttentionLab schema, or None when
no API key is configured / the call fails twice — the caller then falls
back to the saliency-only result. The API key is used server-side only.
"""
from __future__ import annotations

import base64
import json
import os
from typing import List, Optional

import httpx
from pydantic import BaseModel, Field, ValidationError

API_URL = "https://api.anthropic.com/v1/messages"
TIMEOUT_SECONDS = 20.0

LANG_NAMES = {"en": "English", "ru": "Roman Urdu", "ur": "Urdu"}


class Element(BaseModel):
    id: str
    label: str
    kind: str = "other"
    bbox: List[float] = Field(min_length=4, max_length=4)


class IgnoredElement(BaseModel):
    element_id: str
    reason: str = ""


class ConfusionPoint(BaseModel):
    bbox: List[float] = Field(min_length=4, max_length=4)
    issue: str


class Fix(BaseModel):
    priority: int = 2
    title: str
    detail: str = ""
    suggested_bbox: Optional[List[float]] = None
    expected_effect: str = ""


class SubScores(BaseModel):
    focal_clarity: int
    cta_visibility: int
    text_readability: int
    clutter: int
    brand_visibility: int


class AIAnalysis(BaseModel):
    design_type: str = "other"
    elements: List[Element] = []
    ignored_elements: List[IgnoredElement] = []
    confusion_points: List[ConfusionPoint] = []
    fixes: List[Fix] = []
    sub_scores: SubScores
    summary: str = ""


SYSTEM_PROMPT = (
    "You are a senior conversion designer working inside AttentionLab, a "
    "pre-flight visual testing tool. You receive an advertising design and a "
    "short summary of a saliency model's predicted attention peaks. Your job: "
    "identify the design's elements, say which elements viewers will likely "
    "ignore, point out confusion points, and give concrete fixes. "
    "This is a PREDICTED attention screening, not a real eye-tracking study — "
    "never claim certainty or accuracy figures. "
    "Respond with ONLY valid JSON (no markdown fences, no commentary) in "
    "exactly this schema: "
    '{"design_type":"ad|flyer|poster|packaging|landing|other",'
    '"elements":[{"id":"e1","label":"Headline","kind":"headline|cta|price|logo|image|body_text|offer|other","bbox":[x,y,w,h]}],'
    '"ignored_elements":[{"element_id":"e3","reason":"..."}],'
    '"confusion_points":[{"bbox":[x,y,w,h],"issue":"..."}],'
    '"fixes":[{"priority":1,"title":"...","detail":"...","suggested_bbox":[x,y,w,h]|null,"expected_effect":"..."}],'
    '"sub_scores":{"focal_clarity":0-100,"cta_visibility":0-100,"text_readability":0-100,"clutter":0-100 (higher=cleaner),"brand_visibility":0-100},'
    '"summary":"2 sentences"} '
    "All bbox values are normalized 0-1 [x, y, width, height]. "
    "Write summary, reasons, issues and fixes in the language named in the "
    "user message. JSON keys stay in English."
)


def _peaks_summary(gaze_order: List[dict]) -> str:
    parts = []
    for g in gaze_order:
        parts.append(
            f"#{g['order']} at x={g['x']:.2f}, y={g['y']:.2f} (strength {g['strength']:.2f})"
        )
    return "; ".join(parts) if parts else "no strong peaks"


def analyze_image(
    image_bytes: bytes,
    media_type: str,
    gaze_order: List[dict],
    goal: str = "sales",
    lang: str = "ru",
) -> Optional[dict]:
    """Call Claude vision and return the validated analysis dict, or None."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5").strip() or "claude-sonnet-4-5"
    lang_name = LANG_NAMES.get(lang, "Roman Urdu")
    user_text = (
        f"Design goal: {goal}. Predicted attention peaks from the saliency "
        f"model: {_peaks_summary(gaze_order)}. "
        f"Write the summary, reasons, issues and fixes in {lang_name}. "
        f"Return ONLY valid JSON in the required schema."
    )
    b64 = base64.b64encode(image_bytes).decode("ascii")

    def build_payload(extra_instruction: str = "") -> dict:
        text = user_text + (f" {extra_instruction}" if extra_instruction else "")
        return {
            "model": model,
            "max_tokens": 2200,
            "system": SYSTEM_PROMPT,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                    {"type": "text", "text": text},
                ],
            }],
        }

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    for attempt in range(2):
        try:
            instruction = "" if attempt == 0 else "IMPORTANT: return valid JSON only, no other text."
            with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
                resp = client.post(API_URL, headers=headers, json=build_payload(instruction))
            if resp.status_code != 200:
                continue
            data = resp.json()
            text_out = "".join(
                block.get("text", "") for block in data.get("content", []) if block.get("type") == "text"
            ).strip()
            # Tolerate accidental markdown fences even though we forbid them.
            if text_out.startswith("```"):
                text_out = text_out.strip("`")
                if text_out.lower().startswith("json"):
                    text_out = text_out[4:].strip()
            parsed = json.loads(text_out)
            validated = AIAnalysis.model_validate(parsed)
            return validated.model_dump()
        except (httpx.HTTPError, json.JSONDecodeError, ValidationError, KeyError, ValueError):
            continue
    return None
