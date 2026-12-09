"""Generate the 4 bundled AttentionLab demo designs (Pillow-drawn) and
their pre-computed cached results.

Heatmap, grid and gaze order in each cached JSON are computed by the REAL
saliency pipeline from the actual PNGs. Elements, sub-scores, ignored
lists, confusion points, fixes and summaries are authored to match what
is drawn (this is the pre-computed demo cache). Final scores are computed
with scoring.final_score so the cache is internally consistent.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from app import scoring  # noqa: E402
from app.saliency import compute_saliency, gaze_order, heatmap_png_bytes, saliency_grid  # noqa: E402

W, H = 1000, 1250
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")

FONT_PATHS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
FONT_PATHS_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    for path in (FONT_PATHS_BOLD if bold else FONT_PATHS_REG):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def norm(box: tuple) -> list:
    x, y, w, h = box
    return [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)]


def center_text(draw: ImageDraw.ImageDraw, box: tuple, text: str,
                fnt: ImageFont.FreeTypeFont, fill) -> None:
    x, y, w, h = box
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x + (w - tw) / 2 - bbox[0], y + (h - th) / 2 - bbox[1]), text, font=fnt, fill=fill)


def starburst(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, fill, spikes: int = 12) -> None:
    pts = []
    for i in range(spikes * 2):
        ang = math.pi * i / spikes
        rad = r if i % 2 == 0 else r * 0.72
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    draw.polygon(pts, fill=fill)


def draw_cake(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int) -> None:
    """Simple layered cake with candles on a plate."""
    draw.ellipse([x - 20, y + h - 40, x + w + 20, y + h + 15], fill=(120, 120, 130))
    tier_h = h // 3
    colors = [(246, 200, 160), (244, 164, 190), (255, 240, 200)]
    for i in range(3):
        inset = i * (w // 10)
        ty = y + h - 30 - tier_h * (i + 1)
        draw.rounded_rectangle([x + inset, ty, x + w - inset, ty + tier_h],
                               radius=18, fill=colors[i])
        draw.rectangle([x + inset, ty, x + w - inset, ty + 14], fill=(255, 255, 255))
    for i in range(3):
        cx = x + w // 2 + (i - 1) * (w // 5)
        top = y + h - 30 - tier_h * 3
        draw.rectangle([cx - 5, top - 46, cx + 5, top], fill=(90, 160, 220))
        draw.ellipse([cx - 8, top - 66, cx + 8, top - 42], fill=(255, 170, 40))


# ------------------------------------------------------------------ samples
def sample_bakery_confusing() -> tuple[Image.Image, dict]:
    img = Image.new("RGB", (W, H), (255, 214, 231))
    d = ImageDraw.Draw(img)
    rng = random.Random(7)
    dot_colors = [(244, 114, 182), (45, 212, 191), (251, 191, 36), (167, 139, 250), (74, 222, 128)]
    for _ in range(240):  # busy background noise
        x, y = rng.randint(0, W - 14), rng.randint(0, H - 14)
        c = dot_colors[rng.randint(0, len(dot_colors) - 1)]
        d.ellipse([x, y, x + 12, y + 12], fill=c)
    # Competing colour bands
    d.rectangle([0, 180, W, 250], fill=(239, 68, 68))
    d.rectangle([0, 980, W, 1060], fill=(45, 212, 191))
    center_text(d, (40, 185, 420, 60), "50% OFF CAKES", font(44), (255, 255, 255))
    center_text(d, (540, 185, 420, 60), "FREE DELIVERY", font(44), (255, 255, 255))
    center_text(d, (40, 40, 920, 120), "GRAND BAKERY SALE", font(86), (146, 64, 14))
    draw_cake(d, 270, 300, 460, 400)
    starburst(d, 130, 330, 78, (251, 191, 36)); center_text(d, (70, 305, 120, 50), "WOW", font(34), (120, 53, 15))
    starburst(d, 880, 560, 72, (167, 139, 250)); center_text(d, (825, 535, 110, 50), "NEW", font(32), (255, 255, 255))
    starburst(d, 120, 640, 66, (74, 222, 128)); center_text(d, (68, 618, 105, 45), "HOT", font(30), (20, 83, 45))
    center_text(d, (40, 740, 420, 50), "Fresh - Tasty - Daily", font(38), (190, 24, 93))
    center_text(d, (540, 740, 420, 50), "Eggless Options!", font(38), (13, 148, 136))
    center_text(d, (40, 800, 420, 50), "Custom Cakes Rs 1,499", font(34), (194, 65, 12))
    center_text(d, (540, 800, 420, 50), "Brownies - Pastries", font(34), (109, 40, 217))
    center_text(d, (40, 995, 920, 55), "ORDER TODAY - LIMITED TIME - HURRY UP", font(42), (255, 255, 255))
    # Tiny pale CTA lost in the bottom-right corner
    d.rounded_rectangle([770, 1150, 950, 1205], radius=10, fill=(254, 249, 195))
    center_text(d, (770, 1150, 180, 55), "Order Now", font(26), (202, 180, 90))
    # Hidden phone number, tiny and low contrast
    d.text((40, 1170), "Call 0300-1234567", font=font(22, bold=False), fill=(209, 160, 170))

    elements = [
        {"id": "e1", "label": "Big title", "kind": "headline", "bbox": norm((40, 40, 920, 120)), "attention_share": 24.0},
        {"id": "e2", "label": "Cake photo", "kind": "image", "bbox": norm((250, 290, 500, 430)), "attention_share": 38.0},
        {"id": "e3", "label": "50% OFF offer", "kind": "offer", "bbox": norm((40, 180, 420, 70)), "attention_share": 11.0},
        {"id": "e4", "label": "Free delivery offer", "kind": "offer", "bbox": norm((540, 180, 420, 70)), "attention_share": 8.0},
        {"id": "e5", "label": "Side details", "kind": "body_text", "bbox": norm((40, 730, 920, 130)), "attention_share": 9.0},
        {"id": "e6", "label": "Order Now button", "kind": "cta", "bbox": norm((770, 1150, 180, 55)), "attention_share": 3.0},
        {"id": "e7", "label": "Phone number", "kind": "other", "bbox": norm((40, 1165, 300, 35)), "attention_share": 1.5},
    ]
    authored = {
        "design_type": "flyer",
        "elements": elements,
        "ignored": [
            {"element_id": "e6", "label": "Order Now button", "kind": "cta",
             "reason": "Button bohat chhota aur halka rang ka hai — kone mein kho gaya hai.", "critical": True, "attention_share": 3.0},
            {"element_id": "e7", "label": "Phone number", "kind": "other",
             "reason": "Phone number bohat chhota aur background mein ghula hua hai.", "critical": False, "attention_share": 1.5},
        ],
        "confusion_points": [
            {"bbox": norm((40, 180, 920, 70)), "issue": "Do offers ek saath cheekh rahe hain — pehle kya parhein, samajh nahi aata."},
            {"bbox": norm((60, 260, 880, 480)), "issue": "Cake aur teen starbursts ek dusre se muqabla kar rahe hain."},
            {"bbox": norm((0, 960, 1000, 290)), "issue": "Neeche band, text aur button sab alag alag disha mein hain — scan yahan ruk jata hai."},
        ],
        "fixes": [
            {"priority": 1, "title": "Order Now button bara aur gehra karein",
             "detail": "Button ko kam az kam 3 guna bara karein, gehra teal rang dein aur offer ke bilkul neeche center mein lagayein.",
             "suggested_bbox": norm((240, 1060, 520, 110)),
             "expected_effect": "Button par predicted attention ~3% se barh kar 20%+ ho jayegi."},
            {"priority": 1, "title": "Phone number button ke paas layein",
             "detail": "Phone number bare font mein button ke bilkul neeche likhein taake order karna ek step mein ho.",
             "suggested_bbox": norm((300, 1185, 400, 40)),
             "expected_effect": "Rabta detail nazar-andaz hona band ho jayegi."},
            {"priority": 2, "title": "Background ka shor khatam karein",
             "detail": "Dots aur busy pattern hata kar saaf halka background rakhein — cake khud hero hai.",
             "suggested_bbox": None,
             "expected_effect": "Nazar seedha cake aur offer par jayegi, idhar udhar nahi bhatkegi."},
            {"priority": 3, "title": "Rang paanch se ghata kar do karein",
             "detail": "Sirf ek main rang aur ek accent rakhein. Har offer alag rang mein cheekhna band kare.",
             "suggested_bbox": None,
             "expected_effect": "Design pur-sukoon lagega aur paigham ek nazar mein samajh aayega."},
        ],
        "sub_scores": {"focal_clarity": 68, "cta_visibility": 22, "text_readability": 62,
                       "clutter": 42, "brand_visibility": 58},
        "summary": "Nazar cake aur bare title par atak jati hai, magar Order Now button aur phone number taqreeban ghayab hain. Design mein paanch rang aur bohat si competing cheezein scan ko bhatka deti hain.",
    }
    return img, authored


def sample_bakery_fixed() -> tuple[Image.Image, dict]:
    img = Image.new("RGB", (W, H), (255, 251, 235))
    d = ImageDraw.Draw(img)
    center_text(d, (60, 50, 880, 110), "GRAND BAKERY SALE", font(76), (146, 64, 14))
    center_text(d, (60, 165, 880, 50), "Sweet Bakery - Main Bazaar", font(32, bold=False), (120, 113, 108))
    draw_cake(d, 300, 280, 400, 370)
    d.rounded_rectangle([200, 720, 800, 810], radius=16, fill=(217, 72, 15))
    center_text(d, (200, 720, 600, 90), "50% OFF — Today Only", font(52), (255, 255, 255))
    center_text(d, (330, 835, 340, 60), "Cakes from Rs 999", font(38), (87, 83, 78))
    d.rounded_rectangle([240, 1060, 760, 1170], radius=18, fill=(13, 148, 136))
    center_text(d, (240, 1060, 520, 110), "ORDER NOW", font(58), (255, 255, 255))
    center_text(d, (250, 1185, 500, 40), "Call 0300-1234567", font(32), (68, 64, 60))

    elements = [
        {"id": "e1", "label": "Headline", "kind": "headline", "bbox": norm((60, 50, 880, 110)), "attention_share": 21.0},
        {"id": "e2", "label": "Cake photo", "kind": "image", "bbox": norm((280, 270, 440, 400)), "attention_share": 30.0},
        {"id": "e3", "label": "50% OFF offer", "kind": "offer", "bbox": norm((200, 720, 600, 90)), "attention_share": 18.0},
        {"id": "e4", "label": "Price", "kind": "price", "bbox": norm((330, 835, 340, 60)), "attention_share": 7.0},
        {"id": "e5", "label": "Order Now button", "kind": "cta", "bbox": norm((240, 1060, 520, 110)), "attention_share": 22.0},
        {"id": "e6", "label": "Phone number", "kind": "other", "bbox": norm((250, 1185, 500, 40)), "attention_share": 2.0},
    ]
    authored = {
        "design_type": "flyer",
        "elements": elements,
        "ignored": [],
        "confusion_points": [],
        "fixes": [
            {"priority": 3, "title": "Logo thora aur bara karein",
             "detail": "Bakery ka naam headline ke neeche chhota hai — isay thora bara karne se brand yaad rahega.",
             "suggested_bbox": norm((60, 165, 880, 60)),
             "expected_effect": "Brand visibility aur behtar ho jayegi."},
        ],
        "sub_scores": {"focal_clarity": 86, "cta_visibility": 88, "text_readability": 80,
                       "clutter": 78, "brand_visibility": 82},
        "summary": "Scan saaf hai: headline, phir cake, phir offer, aur aakhir mein bara Order Now button. Har ahem cheez scan path mein hai aur kuch bhi nazar-andaz nahi ho raha.",
    }
    return img, authored


def sample_abaya() -> tuple[Image.Image, dict]:
    img = Image.new("RGB", (W, H), (243, 240, 235))
    d = ImageDraw.Draw(img)
    center_text(d, (60, 50, 880, 100), "New Abaya Collection", font(64), (41, 37, 36))
    # Model block: stylized abaya silhouette on a soft backdrop
    d.rounded_rectangle([200, 210, 800, 930], radius=24, fill=(214, 205, 195))
    d.ellipse([430, 260, 570, 400], fill=(60, 50, 45))          # head / hijab
    d.rounded_rectangle([390, 390, 610, 900], radius=60, fill=(38, 34, 32))  # abaya body
    d.rectangle([390, 560, 610, 585], fill=(180, 148, 92))      # belt detail
    d.rounded_rectangle([330, 960, 670, 1030], radius=12, fill=(38, 34, 32))
    center_text(d, (330, 960, 340, 70), "SHOP NOW", font(36), (255, 255, 255))
    d.text((40, 1150), "Rs 4,999", font=font(24), fill=(120, 113, 108))  # tiny price
    center_text(d, (400, 1180, 200, 36), "Zeenat", font(24), (168, 162, 158))  # lost logo

    elements = [
        {"id": "e1", "label": "Headline", "kind": "headline", "bbox": norm((60, 50, 880, 100)), "attention_share": 17.0},
        {"id": "e2", "label": "Model photo", "kind": "image", "bbox": norm((200, 210, 600, 720)), "attention_share": 52.0},
        {"id": "e3", "label": "Shop Now button", "kind": "cta", "bbox": norm((330, 960, 340, 70)), "attention_share": 14.0},
        {"id": "e4", "label": "Price", "kind": "price", "bbox": norm((40, 1145, 200, 40)), "attention_share": 2.5},
        {"id": "e5", "label": "Logo", "kind": "logo", "bbox": norm((400, 1175, 200, 42)), "attention_share": 1.5},
    ]
    authored = {
        "design_type": "ad",
        "elements": elements,
        "ignored": [
            {"element_id": "e4", "label": "Price", "kind": "price",
             "reason": "Qeemat bohat chhote font mein kone mein hai — khareedari ka faisla yahin rukta hai.", "critical": True, "attention_share": 2.5},
            {"element_id": "e5", "label": "Logo", "kind": "logo",
             "reason": "Logo sab se neeche halka aur chhota hai — brand yaad nahi rehta.", "critical": False, "attention_share": 1.5},
        ],
        "confusion_points": [
            {"bbox": norm((30, 1130, 940, 100)), "issue": "Neeche wali patti mein qeemat aur logo dono ghayab se hain."},
        ],
        "fixes": [
            {"priority": 1, "title": "Qeemat bari karke model ke paas lagayein",
             "detail": "Price ko bare bold font mein model block ke neeche ya button ke paas rakhein.",
             "suggested_bbox": norm((350, 1045, 300, 55)),
             "expected_effect": "Qeemat par attention barhegi aur khareed ka faisla asaan hoga."},
            {"priority": 2, "title": "Logo upar headline ke paas layein",
             "detail": "Logo ko sab se upar chhoti magar saaf jagah dein jahan scan shuru hota hai.",
             "suggested_bbox": norm((400, 20, 200, 40)),
             "expected_effect": "Brand pehchan bane gi, sirf product nahi yaad rahega."},
            {"priority": 3, "title": "Button ka rang model se alag rakhein",
             "detail": "Button gehra hai magar model bhi gehra hai — ek halka border ya accent rang dein.",
             "suggested_bbox": None,
             "expected_effect": "Button pehli nazar mein alag nazar aayega."},
        ],
        "sub_scores": {"focal_clarity": 79, "cta_visibility": 69, "text_readability": 67,
                       "clutter": 73, "brand_visibility": 63},
        "summary": "Model photo saari tawajjo le jati hai — ye achi baat hai, magar qeemat aur logo neeche kho jate hain. Button darmiyani hai; qeemat saaf nazar aaye to ye ad aur mazboot ho jayega.",
    }
    return img, authored


def sample_gym() -> tuple[Image.Image, dict]:
    img = Image.new("RGB", (W, H), (229, 231, 235))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 190], fill=(31, 41, 55))
    center_text(d, (60, 45, 880, 110), "GYM MEMBERSHIP", font(72), (255, 255, 255))
    lines = [
        "Join the strongest community in town today",
        "Monthly plan Rs 3,000 - Quarterly Rs 8,000",
        "Annual plan Rs 25,000 - Couple plan Rs 40,000",
        "Personal training available at extra charges",
        "Timings: 6 AM to 11 PM, seven days a week",
        "Separate hours for ladies: 12 PM to 3 PM",
        "Steam, sauna and showers included in all plans",
        "Diet plan free with annual membership only",
        "No joining fee for students with valid ID card",
        "Cardio zone, weights zone and crossfit area",
        "Bring your own towel and water bottle please",
        "Management is not responsible for lost items",
        "Fees once paid are non-refundable in all cases",
        "Offer valid till the end of this month only",
    ]
    y = 230
    for i, line in enumerate(lines):
        d.text((70, y), line, font=font(30, bold=False), fill=(55, 65, 81))
        y += 52
        if i == 6:
            y += 26
            d.line([70, y, 930, y], fill=(156, 163, 175), width=2)
            y += 30
    d.rounded_rectangle([350, 1150, 650, 1210], radius=10, fill=(100, 116, 139))
    center_text(d, (350, 1150, 300, 60), "Join Now", font(32), (255, 255, 255))

    elements = [
        {"id": "e1", "label": "Headline", "kind": "headline", "bbox": norm((0, 0, 1000, 190)), "attention_share": 26.0},
        {"id": "e2", "label": "Plans and prices text", "kind": "body_text", "bbox": norm((60, 220, 880, 420)), "attention_share": 30.0},
        {"id": "e3", "label": "Rules and small print", "kind": "body_text", "bbox": norm((60, 660, 880, 430)), "attention_share": 18.0},
        {"id": "e4", "label": "Join Now button", "kind": "cta", "bbox": norm((350, 1150, 300, 60)), "attention_share": 6.0},
    ]
    authored = {
        "design_type": "poster",
        "elements": elements,
        "ignored": [
            {"element_id": "e3", "label": "Rules and small print", "kind": "body_text",
             "reason": "Neeche wala text block bohat ghana hai — log isay parhe baghair guzar jate hain.", "critical": False, "attention_share": 18.0},
        ],
        "confusion_points": [
            {"bbox": norm((60, 220, 880, 870)), "issue": "Chodah lines ek jaisi hain — koi cheez alag nazar nahi aati, sab bojh lagta hai."},
        ],
        "fixes": [
            {"priority": 1, "title": "Text aadha kar dein",
             "detail": "Sirf 3 sab se ahem baatein rakhein: behtreen plan, qeemat aur offer ki aakhri tareekh. Baqi details counter par dein.",
             "suggested_bbox": norm((60, 220, 880, 300)),
             "expected_effect": "Readability barhegi aur paigham ek nazar mein samajh aayega."},
            {"priority": 2, "title": "Ek plan ko hero banayein",
             "detail": "Sab se popular plan ko bare rangdar box mein alag dikhayein taake aankh wahan rukay.",
             "suggested_bbox": norm((150, 300, 700, 140)),
             "expected_effect": "Focal clarity barhegi — log pehle wahi parhein ge jo bechna hai."},
            {"priority": 2, "title": "Join Now button upar aur bara karein",
             "detail": "Button ko gehra rang dein, bara karein aur hero plan ke bilkul neeche lagayein.",
             "suggested_bbox": norm((280, 980, 440, 95)),
             "expected_effect": "Button par attention barhegi aur joining asaan hogi."},
        ],
        "sub_scores": {"focal_clarity": 50, "cta_visibility": 42, "text_readability": 35,
                       "clutter": 42, "brand_visibility": 58},
        "summary": "Poster maloomat se bhara hua hai magar koi hero nahi — saari lines ek jaisi cheekhti hain is liye kuch bhi yaad nahi rehta. Text kam karke ek plan ko numaya karna sab se bari behtari hogi.",
    }
    return img, authored


BUILDERS = {
    "bakery-confusing": ("Bakery Sale Flyer (confusing)", sample_bakery_confusing),
    "bakery-fixed": ("Bakery Sale Flyer (fixed)", sample_bakery_fixed),
    "abaya-ad": ("Abaya Instagram Ad", sample_abaya),
    "gym-poster": ("Gym Membership Poster", sample_gym),
}

HONESTY = ("Predicted attention (AI + saliency model). "
           "First screening, not a replacement for a lab study.")


def build_sample(sample_id: str, name: str, builder) -> dict:
    img, authored = builder()
    png_path = os.path.join(SAMPLES_DIR, f"{sample_id}.png")
    img.save(png_path, format="PNG")

    # Real saliency pipeline on the actual PNG.
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    sal = compute_saliency(bgr)
    heat_path = os.path.join(SAMPLES_DIR, f"{sample_id}_heatmap.png")
    with open(heat_path, "wb") as fh:
        fh.write(heatmap_png_bytes(sal))

    elements = []
    for el in authored["elements"]:
        item = dict(el)
        item.setdefault("mean_attention", 0.0)
        item["ignored"] = any(i["element_id"] == el["id"] for i in authored["ignored"])
        item["critical"] = any(i["element_id"] == el["id"] and i["critical"] for i in authored["ignored"])
        elements.append(item)

    score = scoring.final_score(authored["sub_scores"], authored["ignored"])
    result = {
        "id": f"sample-{sample_id}",
        "filename": f"{sample_id}.png",
        "sample_name": name,
        "design_type": authored["design_type"],
        "goal": "sales",
        "lang": "ru",
        "image_url": f"/samples/{sample_id}.png",
        "heatmap_url": f"/samples/{sample_id}_heatmap.png",
        "grid": saliency_grid(sal),
        "gaze_order": gaze_order(sal),
        "elements": elements,
        "ignored": authored["ignored"],
        "confusion_points": authored["confusion_points"],
        "fixes": authored["fixes"],
        "sub_scores": authored["sub_scores"],
        "score": score,
        "summary": authored["summary"],
        "elapsed_seconds": 0.0,
        "ai_used": False,
        "honesty": HONESTY,
    }
    out_path = os.path.join(SAMPLES_DIR, f"{sample_id}_result.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return {"id": sample_id, "score": score, "png": png_path, "json": out_path}


def main() -> None:
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    for sample_id, (name, builder) in BUILDERS.items():
        info = build_sample(sample_id, name, builder)
        print(f"{info['id']}: score={info['score']}  png={os.path.basename(info['png'])}  json={os.path.basename(info['json'])}")


if __name__ == "__main__":
    main()
