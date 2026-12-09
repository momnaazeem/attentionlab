"""One-page PNG / PDF report export (Pillow only, no extra deps).

Layout: header band with product name + date, the design with the heatmap
blended on top, the Attention Score, sub-scores, top 3 fixes, and the
permanent honesty label. Headings follow the requested language.
"""
from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

HONESTY = ("Predicted attention (AI + saliency model). "
           "First screening, not a replacement for a lab study.")

HEADINGS = {
    "en": {"title": "AttentionLab — Design Test Report", "score": "Attention Score",
           "subs": "Sub-scores", "fixes": "Top fixes"},
    "ru": {"title": "AttentionLab — Design Test Report", "score": "Attention Score",
           "subs": "Sub-scores", "fixes": "Sab se pehle ye theek karein"},
    "ur": {"title": "AttentionLab — Design Test Report", "score": "Attention Score",
           "subs": "Sub-scores", "fixes": "Sab se pehle ye theek karein"},
}

SUB_LABELS = {
    "focal_clarity": "Focal clarity",
    "cta_visibility": "Button visibility",
    "text_readability": "Text readability",
    "clutter": "Clean layout",
    "brand_visibility": "Brand visibility",
}

ACCENT = (217, 72, 15)
DARK = (15, 23, 42)
GREY = (100, 116, 139)
LIGHT_LINE = (203, 213, 225)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _blend(design_path: str, heatmap_path: Optional[str], width: int = 560) -> Image.Image:
    design = Image.open(design_path).convert("RGB")
    scale = width / design.width
    design = design.resize((width, int(design.height * scale)), Image.LANCZOS)
    if heatmap_path and os.path.exists(heatmap_path):
        heat = Image.open(heatmap_path).convert("RGBA").resize(design.size, Image.LANCZOS)
        design = Image.alpha_composite(design.convert("RGBA"), heat).convert("RGB")
    return design


def build_report_image(result: dict, design_path: str, heatmap_path: Optional[str],
                       lang: str = "ru") -> Image.Image:
    headings = HEADINGS.get(lang, HEADINGS["ru"])
    blended = _blend(design_path, heatmap_path)
    page_w = 1240
    margin = 60
    header_h = 120
    body_top = header_h + 30
    img_x = margin
    col_x = img_x + blended.width + 50
    col_w = page_w - col_x - margin
    page_h = max(body_top + blended.height, body_top + 560) + 210

    page = Image.new("RGB", (page_w, page_h), (250, 249, 247))
    draw = ImageDraw.Draw(page)

    # Header band
    draw.rectangle([0, 0, page_w, header_h], fill=(11, 18, 32))
    draw.text((margin, 34), headings["title"], font=_font(38, bold=True), fill=(226, 232, 240))
    draw.text((margin, 82), datetime.now().strftime("%d %B %Y"), font=_font(22), fill=(148, 163, 184))

    # Blended design
    page.paste(blended, (img_x, body_top))
    draw.rectangle([img_x, body_top, img_x + blended.width, body_top + blended.height],
                   outline=LIGHT_LINE, width=2)

    # Score column
    score = int(result.get("score", 0))
    score_color = (34, 197, 94) if score >= 75 else ((245, 158, 11) if score >= 50 else (239, 68, 68))
    draw.text((col_x, body_top), headings["score"], font=_font(26, bold=True), fill=DARK)
    draw.text((col_x, body_top + 38), f"{score} / 100", font=_font(64, bold=True), fill=score_color)

    y = body_top + 130
    draw.text((col_x, y), headings["subs"], font=_font(24, bold=True), fill=DARK)
    y += 40
    subs = result.get("sub_scores", {})
    for key in ("focal_clarity", "cta_visibility", "text_readability", "clutter", "brand_visibility"):
        val = int(subs.get(key, 0))
        draw.text((col_x, y), SUB_LABELS[key], font=_font(20), fill=DARK)
        bar_x = col_x + 230
        draw.rectangle([bar_x, y + 4, bar_x + 190, y + 20], outline=LIGHT_LINE, width=1)
        fill_c = (34, 197, 94) if val >= 75 else ((245, 158, 11) if val >= 50 else (239, 68, 68))
        draw.rectangle([bar_x, y + 4, bar_x + int(190 * val / 100), y + 20], fill=fill_c)
        draw.text((bar_x + 200, y), str(val), font=_font(20), fill=DARK)
        y += 34

    # Fixes (full width under the image if the image is tall, else below columns)
    fixes_y = body_top + blended.height + 40
    if fixes_y < y + 30:
        fixes_y = y + 30
    draw.text((margin, fixes_y), headings["fixes"], font=_font(28, bold=True), fill=ACCENT)
    fy = fixes_y + 48
    for i, fix in enumerate((result.get("fixes") or [])[:3], start=1):
        title = str(fix.get("title", ""))
        detail = str(fix.get("detail", ""))
        draw.text((margin, fy), f"{i}. {title}", font=_font(23, bold=True), fill=DARK)
        fy += 32
        # Simple word wrap for the detail line.
        words, line = detail.split(), ""
        for word in words:
            test = f"{line} {word}".strip()
            if draw.textlength(test, font=_font(20)) > page_w - 2 * margin:
                draw.text((margin + 24, fy), line, font=_font(20), fill=GREY)
                fy += 28
                line = word
            else:
                line = test
        if line:
            draw.text((margin + 24, fy), line, font=_font(20), fill=GREY)
            fy += 28
        fy += 10

    # Honesty label footer
    draw.line([margin, page_h - 70, page_w - margin, page_h - 70], fill=LIGHT_LINE, width=1)
    draw.text((margin, page_h - 52), HONESTY, font=_font(19), fill=GREY)
    return page


def report_png_bytes(result: dict, design_path: str, heatmap_path: Optional[str], lang: str) -> bytes:
    img = build_report_image(result, design_path, heatmap_path, lang)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def report_pdf_bytes(result: dict, design_path: str, heatmap_path: Optional[str], lang: str) -> bytes:
    img = build_report_image(result, design_path, heatmap_path, lang)
    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()
