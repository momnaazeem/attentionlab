"""Scoring: cross-check AI elements against the saliency map, derive
sub-scores (with a saliency-only heuristic fallback), rule-based fixes,
and the final Attention Score.

Weights: focal_clarity 25%, cta_visibility 30%, text_readability 15%,
clutter 15%, brand_visibility 15% — minus 10 points per CRITICAL
(cta/price) element that is predicted to be ignored.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

WEIGHTS = {
    "focal_clarity": 0.25,
    "cta_visibility": 0.30,
    "text_readability": 0.15,
    "clutter": 0.15,
    "brand_visibility": 0.15,
}

# --- Rule-based fix strings (used when the AI layer is unavailable, and for
# the pre-computed demo cache). Kept in all three UI languages.
FIX_STRINGS = {
    "cta_weak": {
        "en": ("Make the action button impossible to miss",
               "The main button gets very little predicted attention. Make it larger, use one strong contrasting colour, and place it right under the offer.",
               "More viewers reach the button, so more of them can buy or sign up."),
        "ru": ("Action button ko nazar-andaz hona namumkin bana dein",
               "Main button ko bohat kam predicted attention mil rahi hai. Isay bara karein, ek strong contrasting rang dein, aur offer ke bilkul neeche lagayein.",
               "Zyada log button tak pahunchen ge, to zyada log khareed ya sign up kar saken ge."),
        "ur": ("ایکشن بٹن کو نظر انداز کرنا ناممکن بنا دیں",
               "مرکزی بٹن کو بہت کم متوقع توجہ مل رہی ہے۔ اسے بڑا کریں، ایک مضبوط نمایاں رنگ دیں، اور آفر کے بالکل نیچے لگائیں۔",
               "زیادہ لوگ بٹن تک پہنچیں گے، تو زیادہ لوگ خرید یا سائن اپ کر سکیں گے۔"),
    },
    "spread": {
        "en": ("Give the design one clear hero",
               "Predicted attention is spread over too many competing spots. Remove or shrink secondary elements so one main message wins.",
               "Viewers understand the offer in the first seconds instead of scanning everything."),
        "ru": ("Design ko ek wazeh hero dein",
               "Predicted attention bohat si jaghon par bikhri hui hai. Secondary cheezein hataein ya chhoti karein taake ek main paigham jeetay.",
               "Log pehle chand seconds mein offer samajh jayen ge, sab kuch scan nahi karna parega."),
        "ur": ("ڈیزائن کو ایک واضح ہیرو دیں",
               "متوقع توجہ بہت سی جگہوں پر بکھری ہوئی ہے۔ ثانوی چیزیں ہٹائیں یا چھوٹی کریں تاکہ ایک مرکزی پیغام غالب آئے۔",
               "لوگ پہلے چند سیکنڈز میں آفر سمجھ جائیں گے، سب کچھ اسکین نہیں کرنا پڑے گا۔"),
    },
    "top_weak": {
        "en": ("Strengthen the top of the design",
               "The top area — where the headline and brand usually sit — gets little predicted attention. Make the headline bigger and put the logo where the scan starts.",
               "Viewers remember whose ad it is, not just what it shows."),
        "ru": ("Design ke upar wale hisse ko mazboot karein",
               "Upar wale hisse ko — jahan headline aur brand hota hai — kam predicted attention mil rahi hai. Headline bari karein aur logo scan ki shuruaat par rakhein.",
               "Log yaad rakhen ge ke ye kis ka ad hai, sirf ye nahi ke kya dikhaya gaya."),
        "ur": ("ڈیزائن کے اوپر والے حصے کو مضبوط کریں",
               "اوپر والے حصے کو — جہاں ہیڈلائن اور برانڈ ہوتا ہے — کم متوقع توجہ مل رہی ہے۔ ہیڈلائن بڑی کریں اور لوگو اسکین کی ابتدا پر رکھیں۔",
               "لوگ یاد رکھیں گے کہ یہ کس کا اشتہار ہے، صرف یہ نہیں کہ کیا دکھایا گیا۔"),
    },
    "bottom_weak": {
        "en": ("Move key actions into the scan path",
               "The bottom area gets little predicted attention, yet that is where contact details and buttons usually live. Move them up into the natural scan path.",
               "Contact and action details stop being missed."),
        "ru": ("Ahem actions ko scan path mein le aayen",
               "Neeche wale hisse ko kam predicted attention milti hai, halanke rabta details aur button aam tor par wahi hote hain. Unhein upar natural scan path mein le aayen.",
               "Rabta aur action details nazar-andaz hona band ho jayen gi."),
        "ur": ("اہم ایکشنز کو اسکین پاتھ میں لے آئیں",
               "نیچے والے حصے کو کم متوقع توجہ ملتی ہے، حالانکہ رابطہ تفصیلات اور بٹن عام طور پر وہیں ہوتے ہیں۔ انہیں اوپر قدرتی اسکین پاتھ میں لے آئیں۔",
               "رابطہ اور ایکشن تفصیلات نظر انداز ہونا بند ہو جائیں گی۔"),
    },
    "readability": {
        "en": ("Make the text easier to read",
               "Dense or low-contrast text regions score low for readability. Increase font size, raise contrast against the background, and shorten lines.",
               "More of the message is actually read instead of skipped."),
        "ru": ("Text parhna asaan bana dein",
               "Ghana ya low-contrast text readability mein kam score karta hai. Font size barhayein, background ke khilaf contrast zyada karein, aur lines chhoti rakhein.",
               "Paigham ka zyada hissa waqai parha jayega, skip nahi hoga."),
        "ur": ("متن پڑھنا آسان بنا دیں",
               "گھنا یا کم کنٹراسٹ متن پڑھنے میں کم اسکور کرتا ہے۔ فونٹ سائز بڑھائیں، پس منظر کے مقابل کنٹراسٹ زیادہ کریں، اور لائنیں چھوٹی رکھیں۔",
               "پیغام کا زیادہ حصہ واقعی پڑھا جائے گا، اسکپ نہیں ہوگا۔"),
    },
}

SUMMARY_STRINGS = {
    "en": "AI analysis unavailable — this result uses the saliency model only. Treat it as a first screening of where attention is predicted to go.",
    "ru": "AI analysis dastiyab nahi — ye result sirf saliency model par hai. Isay pehli screening samjhein ke attention kahan jane ki prediction hai.",
    "ur": "اے آئی تجزیہ دستیاب نہیں — یہ نتیجہ صرف سیلیئنسی ماڈل پر مبنی ہے۔ اسے پہلی اسکریننگ سمجھیں کہ توجہ کہاں جانے کی پیشگوئی ہے۔",
}


def _bbox_slice(saliency: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
    h, w = saliency.shape
    x, y, bw, bh = bbox
    x0 = int(max(0.0, min(1.0, x)) * w)
    y0 = int(max(0.0, min(1.0, y)) * h)
    x1 = int(max(0.0, min(1.0, x + bw)) * w)
    y1 = int(max(0.0, min(1.0, y + bh)) * h)
    if x1 <= x0 or y1 <= y0:
        return None
    return saliency[y0:y1, x0:x1]


def element_attention(saliency: np.ndarray, bbox: List[float]) -> Tuple[float, float]:
    """Return (mean saliency inside bbox, attention share % of total mass)."""
    region = _bbox_slice(saliency, bbox)
    if region is None:
        return 0.0, 0.0
    total = float(saliency.sum())
    share = float(region.sum() / total * 100.0) if total > 0 else 0.0
    return float(region.mean()), round(share, 2)


def bottom_30_threshold(saliency: np.ndarray) -> float:
    """Saliency level of the bottom 30% of attention mass.

    An element whose mean saliency sits under this level is treated as
    lying in the image's low-attention zone.
    """
    flat = np.sort(saliency.ravel())
    cumsum = np.cumsum(flat)
    total = cumsum[-1] if len(cumsum) else 0.0
    if total <= 0:
        return float(np.percentile(saliency, 30))
    idx = int(np.searchsorted(cumsum, total * 0.30))
    idx = min(idx, len(flat) - 1)
    return float(flat[idx])


def region_share(saliency: np.ndarray, y0f: float, y1f: float) -> float:
    """Share (%) of total saliency mass inside a horizontal band."""
    h = saliency.shape[0]
    band = saliency[int(y0f * h):max(int(y1f * h), int(y0f * h) + 1), :]
    total = float(saliency.sum())
    return float(band.sum() / total * 100.0) if total > 0 else 0.0


def saliency_sub_scores(saliency: np.ndarray) -> Dict[str, int]:
    """Deterministic sub-scores derived from the saliency map alone.

    Heuristics:
    - focal_clarity: how concentrated the top attention mass is (a few hot
      spots = clear focus; attention everywhere = weak focus).
    - cta_visibility: share of attention in the bottom band, where action
      buttons / contact details usually live.
    - text_readability: proxy from local contrast in high-detail regions;
      falls back to a mid-range value scaled by overall contrast.
    - clutter: inverse of attention entropy (spread-out attention = clutter).
    - brand_visibility: share of attention in the top band, where headline
      and logo normally sit.
    """
    flat = saliency.ravel()
    total = float(flat.sum())
    if total <= 0:
        return {k: 50 for k in WEIGHTS}

    # Focal clarity: mass captured by the top 5% hottest pixels.
    k = max(1, int(0.05 * flat.size))
    top_mass = float(np.sort(flat)[-k:].sum() / total)
    focal = int(np.clip(20 + top_mass * 260, 5, 97))

    # CTA visibility: bottom 25% band share (uniform attention would be 25%).
    bottom_share = region_share(saliency, 0.75, 1.0)
    cta = int(np.clip(bottom_share * 3.4, 4, 97))

    # Brand visibility: top 25% band share.
    top_share = region_share(saliency, 0.0, 0.25)
    brand = int(np.clip(top_share * 3.0, 4, 97))

    # Clutter: normalized entropy of the attention distribution.
    p = flat / total
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(flat.size))
    clutter = int(np.clip((1.0 - entropy) * 210 - 18, 5, 97))

    # Readability proxy: strong, clean contrast in detailed regions reads
    # well; noisy mid-contrast soup reads badly.
    contrast = float(saliency.std() / (saliency.mean() + 1e-6))
    readability = int(np.clip(28 + contrast * 42, 8, 95))

    return {
        "focal_clarity": focal,
        "cta_visibility": cta,
        "text_readability": readability,
        "clutter": clutter,
        "brand_visibility": brand,
    }


def heuristic_fixes(sub_scores: Dict[str, int], lang: str = "ru") -> List[dict]:
    """Rule-based fixes from the weakest sub-scores (saliency-only mode)."""
    lang = lang if lang in FIX_STRINGS["cta_weak"] else "ru"
    rules = [
        ("cta_visibility", "cta_weak", 1),
        ("focal_clarity", "spread", 1),
        ("clutter", "spread", 2),
        ("brand_visibility", "top_weak", 2),
        ("text_readability", "readability", 3),
    ]
    scored = sorted(rules, key=lambda r: sub_scores.get(r[0], 100))
    fixes: List[dict] = []
    seen_keys = set()
    for sub_key, fix_key, priority in scored:
        if sub_scores.get(sub_key, 100) >= 68:
            continue
        if fix_key in seen_keys:
            continue
        seen_keys.add(fix_key)
        title, detail, effect = FIX_STRINGS[fix_key][lang]
        fixes.append({
            "priority": priority,
            "title": title,
            "detail": detail,
            "suggested_bbox": None,
            "expected_effect": effect,
        })
        if len(fixes) >= 3:
            break
    if not fixes:
        title, detail, effect = FIX_STRINGS["spread"][lang]
        fixes.append({"priority": 3, "title": title, "detail": detail,
                      "suggested_bbox": None, "expected_effect": effect})
    return fixes


def cross_check_elements(
    saliency: np.ndarray,
    elements: List[dict],
    ai_ignored_ids: Optional[Dict[str, str]] = None,
) -> Tuple[List[dict], List[dict]]:
    """Attach attention metrics to elements and build the ignored list."""
    ai_ignored_ids = ai_ignored_ids or {}
    threshold = bottom_30_threshold(saliency)
    enriched: List[dict] = []
    ignored: List[dict] = []
    for el in elements:
        mean_sal, share = element_attention(saliency, el["bbox"])
        low_attention = mean_sal <= threshold
        flagged = el["id"] in ai_ignored_ids
        is_ignored = bool(low_attention or flagged)
        critical = bool(is_ignored and el.get("kind") in ("cta", "price"))
        item = dict(el)
        item["attention_share"] = share
        item["mean_attention"] = round(mean_sal, 4)
        item["ignored"] = is_ignored
        item["critical"] = critical
        enriched.append(item)
        if is_ignored:
            reason = ai_ignored_ids.get(el["id"]) or (
                "Predicted attention here is in the lowest range of the design."
            )
            ignored.append({
                "element_id": el["id"],
                "label": el.get("label", el["id"]),
                "kind": el.get("kind", "other"),
                "reason": reason,
                "critical": critical,
                "attention_share": share,
            })
    return enriched, ignored


def final_score(sub_scores: Dict[str, int], ignored: List[dict]) -> int:
    base = sum(sub_scores[k] * w for k, w in WEIGHTS.items())
    critical_count = sum(1 for i in ignored if i.get("critical"))
    return int(max(0, round(base - 10 * critical_count)))
