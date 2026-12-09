"""AttentionLab FastAPI app: routes, jobs, rate limiting, static serving.

Analysis runs as a background job with real pipeline stages
(prepare -> saliency -> ai -> scoring -> done); the frontend polls
GET /api/jobs/{job_id}. Compare runs synchronously.
"""
from __future__ import annotations

import hashlib
import io
import os
import socket
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app import ai_analysis, db, report as report_mod, samples as samples_mod, scoring
from app.saliency import compute_saliency, gaze_order, heatmap_png_bytes, saliency_grid

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DEMO_MODE = os.environ.get("DEMO_MODE", "true").lower() in ("1", "true", "yes")
# Runtime data (uploads, heatmaps, SQLite db) lives under DATA_DIR.
# On Vercel set DATA_DIR=/tmp/attentionlab-data (serverless FS is read-only
# elsewhere); locally it defaults to <project>/data. Bundled samples/ are
# only ever read, never written at runtime.
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
HEATMAP_DIR = os.path.join(DATA_DIR, "heatmaps")
STATIC_DIR = os.path.join(BASE_DIR, "static")
MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 1280

HONESTY_LABEL = ("Predicted attention (AI + saliency model). "
                 "First screening, not a replacement for a lab study.")

app = FastAPI(title="AttentionLab")


# ---------------------------------------------------------------- errors
def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "message": message})


ERROR_MESSAGES = {
    "FILE_TOO_LARGE": "File is too large. Maximum size is 8 MB.",
    "BAD_FORMAT": "This file is not a PNG, JPG or WEBP image.",
    "AI_UNAVAILABLE": "AI analysis is unavailable right now.",
    "ANALYSIS_FAILED": "The analysis could not be completed. Please try another image.",
    "RATE_LIMITED": "Too many requests. Please wait a minute and try again.",
    "NOT_FOUND": "Not found.",
}


# ---------------------------------------------------------------- rate limit
_RATE_LOCK = threading.Lock()
_RATE_HITS: Dict[str, Deque[float]] = defaultdict(deque)
RATE_LIMIT = 10
RATE_WINDOW = 60.0


def rate_limited(ip: str) -> bool:
    now = time.time()
    with _RATE_LOCK:
        hits = _RATE_HITS[ip]
        while hits and now - hits[0] > RATE_WINDOW:
            hits.popleft()
        if len(hits) >= RATE_LIMIT:
            return True
        hits.append(now)
        return False


# ---------------------------------------------------------------- validation
def detect_format(raw: bytes) -> Optional[str]:
    """Validate by magic bytes, never by file extension."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    return None


def prepare_image(raw: bytes) -> Image.Image:
    """Open, strip EXIF (re-save through Pillow), cap longest side at 1280."""
    img = Image.open(io.BytesIO(raw))
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


# ---------------------------------------------------------------- pipeline
def run_pipeline(image: Image.Image, filename: str, goal: str, lang: str,
                 stage_cb=None) -> dict:
    """Full analysis pipeline. stage_cb(stage_name) reports real progress."""
    def stage(name: str) -> None:
        if stage_cb:
            stage_cb(name)

    started = time.time()
    analysis_id = uuid.uuid4().hex[:12]

    stage("prepare")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(HEATMAP_DIR, exist_ok=True)
    upload_name = f"{analysis_id}.png"
    upload_path = os.path.join(UPLOAD_DIR, upload_name)
    image.save(upload_path, format="PNG")  # re-save strips EXIF/metadata
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_png_bytes = buf.getvalue()

    stage("saliency")
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    sal = compute_saliency(bgr)
    heat_name = f"{analysis_id}_heatmap.png"
    heat_path = os.path.join(HEATMAP_DIR, heat_name)
    with open(heat_path, "wb") as fh:
        fh.write(heatmap_png_bytes(sal))
    grid = saliency_grid(sal)
    gaze = gaze_order(sal)

    stage("ai")
    ai = ai_analysis.analyze_image(image_png_bytes, "image/png", gaze, goal=goal, lang=lang)
    ai_used = ai is not None

    stage("scoring")
    if ai_used:
        elements_raw = ai.get("elements", [])
        ai_ignored = {i["element_id"]: i.get("reason", "") for i in ai.get("ignored_elements", [])}
        sub_scores = {k: int(ai["sub_scores"][k]) for k in scoring.WEIGHTS}
        confusion = ai.get("confusion_points", [])
        fixes = ai.get("fixes", [])
        summary = ai.get("summary", "")
        design_type = ai.get("design_type", "other")
    else:
        elements_raw = []
        ai_ignored = {}
        sub_scores = scoring.saliency_sub_scores(sal)
        confusion = []
        fixes = scoring.heuristic_fixes(sub_scores, lang)
        summary = scoring.SUMMARY_STRINGS.get(lang, scoring.SUMMARY_STRINGS["ru"])
        design_type = "other"

    elements, ignored = scoring.cross_check_elements(sal, elements_raw, ai_ignored)
    score = scoring.final_score(sub_scores, ignored)

    result = {
        "id": analysis_id,
        "filename": filename,
        "design_type": design_type,
        "goal": goal,
        "lang": lang,
        "image_url": f"/data/uploads/{upload_name}",
        "heatmap_url": f"/data/heatmaps/{heat_name}",
        "grid": grid,
        "gaze_order": gaze,
        "elements": elements,
        "ignored": ignored,
        "confusion_points": confusion,
        "fixes": fixes,
        "sub_scores": sub_scores,
        "score": score,
        "summary": summary,
        "elapsed_seconds": round(time.time() - started, 2),
        "ai_used": ai_used,
        "honesty": HONESTY_LABEL,
    }
    db.save_analysis(analysis_id, filename, score, result)
    stage("done")
    return result


# ---------------------------------------------------------------- jobs
JOBS: Dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def new_job() -> str:
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        JOBS[job_id] = {"stage": "prepare", "result": None, "error": None}
    return job_id


def set_stage(job_id: str, stage: str) -> None:
    with _JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["stage"] = stage


def finish_job(job_id: str, result: Optional[dict], error: Optional[str] = None) -> None:
    with _JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id]["stage"] = "done" if error is None else "error"
            JOBS[job_id]["result"] = result
            JOBS[job_id]["error"] = error


def run_job(job_id: str, image: Image.Image, filename: str, goal: str, lang: str) -> None:
    try:
        result = run_pipeline(image, filename, goal, lang,
                              stage_cb=lambda s: set_stage(job_id, s))
        finish_job(job_id, result)
    except Exception as exc:  # never leave a job hanging
        finish_job(job_id, None, error=f"ANALYSIS_FAILED: {exc}")


def run_sample_job(job_id: str, sample_id: str, lang: str) -> None:
    try:
        set_stage(job_id, "prepare")
        cached = samples_mod.cached_result(sample_id)
        if DEMO_MODE and cached is not None:
            set_stage(job_id, "saliency")
            time.sleep(0.4)  # cached: stages still advance so UI stays honest
            set_stage(job_id, "scoring")
            result = dict(cached)
            db.save_analysis(result["id"], result.get("filename", sample_id),
                             int(result.get("score", 0)), result)
            set_stage(job_id, "done")
            finish_job(job_id, result)
            return
        path = samples_mod.sample_image_path(sample_id)
        if path is None:
            finish_job(job_id, None, error="NOT_FOUND: sample")
            return
        image = Image.open(path).convert("RGB")
        result = run_pipeline(image, f"{sample_id}.png", "sales", lang,
                              stage_cb=lambda s: set_stage(job_id, s))
        finish_job(job_id, result)
    except Exception as exc:
        finish_job(job_id, None, error=f"ANALYSIS_FAILED: {exc}")


# ---------------------------------------------------------------- helpers
def resolve_url_path(url: str) -> Optional[str]:
    """Map a result's /data/... or /samples/... URL back to a file path."""
    if not url:
        return None
    rel = url.lstrip("/")
    if rel.startswith("samples/"):
        return os.path.join(BASE_DIR, rel)
    if rel.startswith("data/"):
        return os.path.join(DATA_DIR, rel[len("data/"):])
    return None


def cleanup_old_uploads() -> None:
    """Delete runtime uploads/heatmaps older than 24h (startup housekeeping)."""
    cutoff = time.time() - 24 * 3600
    for folder in (UPLOAD_DIR, HEATMAP_DIR):
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError:
                pass


def seed() -> None:
    """Pre-seed history from the sample caches so History is never empty."""
    if db.history_count() > 0:
        return
    entries = []
    for sample in samples_mod.list_samples():
        cached = samples_mod.cached_result(sample["id"])
        if cached:
            entries.append({
                "id": cached["id"],
                "filename": cached.get("filename", sample["id"]),
                "score": int(cached.get("score", 0)),
                "result": cached,
            })
    # A fifth entry: an earlier re-test of the fixed flyer.
    if len(entries) >= 2:
        fixed = dict(entries[1]["result"])
        fixed = dict(fixed)
        fixed["id"] = "seed-fixed-retest"
        entries.append({
            "id": "seed-fixed-retest",
            "filename": "bakery-fixed-retest.png",
            "score": int(fixed.get("score", 0)),
            "result": fixed,
        })
    if entries:
        db.seed_history(entries)


@app.on_event("startup")
def on_startup() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(HEATMAP_DIR, exist_ok=True)
    cleanup_old_uploads()
    seed()
    try:
        lan_ip = socket.gethostbyname(socket.gethostname())
    except socket.gaierror:
        lan_ip = "127.0.0.1"
    print("AttentionLab running:")
    print("  Local:   http://localhost:8000")
    print(f"  Network: http://{lan_ip}:8000  (phones on the same WiFi)")


# ---------------------------------------------------------------- routes
@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/config")
def config() -> dict:
    return {"demo_mode": DEMO_MODE, "ai_configured": bool(os.environ.get("ANTHROPIC_API_KEY"))}


@app.post("/api/analyze")
async def analyze(request: Request, image: UploadFile = File(...),
                  goal: str = Form("sales"), lang: str = Form("ru")):
    client_ip = request.client.host if request.client else "unknown"
    if rate_limited(client_ip):
        return error_response(429, "RATE_LIMITED", ERROR_MESSAGES["RATE_LIMITED"])
    raw = await image.read()
    if len(raw) > MAX_BYTES:
        return error_response(413, "FILE_TOO_LARGE", ERROR_MESSAGES["FILE_TOO_LARGE"])
    if detect_format(raw) is None:
        return error_response(400, "BAD_FORMAT", ERROR_MESSAGES["BAD_FORMAT"])
    try:
        prepared = prepare_image(raw)
    except Exception:
        return error_response(400, "BAD_FORMAT", ERROR_MESSAGES["BAD_FORMAT"])
    job_id = new_job()
    thread = threading.Thread(
        target=run_job,
        args=(job_id, prepared, image.filename or "upload", goal, lang),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
        payload = {"job_id": job_id, "stage": job["stage"]}
        if job["stage"] == "done":
            payload["result"] = job["result"]
        if job["stage"] == "error":
            payload["error"] = "ANALYSIS_FAILED"
            payload["message"] = ERROR_MESSAGES["ANALYSIS_FAILED"]
        return payload


_SAMPLE_HASHES: Dict[str, str] = {}


def _sample_hashes() -> Dict[str, str]:
    """sha256 of each bundled sample PNG -> sample id (computed once)."""
    if _SAMPLE_HASHES:
        return _SAMPLE_HASHES
    for sample in samples_mod.list_samples():
        path = samples_mod.sample_image_path(sample["id"])
        if path:
            with open(path, "rb") as fh:
                _SAMPLE_HASHES[hashlib.sha256(fh.read()).hexdigest()] = sample["id"]
    return _SAMPLE_HASHES


def _compare_side(prepared, lang: str) -> dict:
    """One side of a compare.

    In DEMO_MODE, if the uploaded bytes are exactly a bundled sample PNG,
    serve its pre-computed cached result (this is what makes the stage
    demo story — confusing 38 vs fixed 84 — work). Anything else runs the
    live pipeline.
    """
    image, filename, raw = prepared
    if DEMO_MODE:
        sample_id = _sample_hashes().get(hashlib.sha256(raw).hexdigest())
        if sample_id:
            cached = samples_mod.cached_result(sample_id)
            if cached is not None:
                result = dict(cached)
                db.save_analysis(result["id"], result.get("filename", sample_id),
                                 int(result.get("score", 0)), result)
                return result
    return run_pipeline(image, filename, "sales", lang)


@app.post("/api/compare")
async def compare(image_a: UploadFile = File(...), image_b: UploadFile = File(...),
                  lang: str = Form("ru")):
    prepared = []
    for upload in (image_a, image_b):
        raw = await upload.read()
        if len(raw) > MAX_BYTES:
            return error_response(413, "FILE_TOO_LARGE", ERROR_MESSAGES["FILE_TOO_LARGE"])
        if detect_format(raw) is None:
            return error_response(400, "BAD_FORMAT", ERROR_MESSAGES["BAD_FORMAT"])
        try:
            prepared.append((prepare_image(raw), upload.filename or "upload", raw))
        except Exception:
            return error_response(400, "BAD_FORMAT", ERROR_MESSAGES["BAD_FORMAT"])
    try:
        result_a = _compare_side(prepared[0], lang)
        result_b = _compare_side(prepared[1], lang)
    except Exception:
        return error_response(500, "ANALYSIS_FAILED", ERROR_MESSAGES["ANALYSIS_FAILED"])
    if result_a["score"] >= result_b["score"]:
        winner, win_res, lose_res = "a", result_a, result_b
    else:
        winner, win_res, lose_res = "b", result_b, result_a
    worst_key = min(scoring.WEIGHTS, key=lambda k: lose_res["sub_scores"].get(k, 100))
    worst_label = worst_key.replace("_", " ")
    reason = (
        f"Design {winner.upper()} scores {win_res['score']} vs {lose_res['score']} — "
        f"a {abs(win_res['score'] - lose_res['score'])}-point gap.\n"
        f"The losing design is weakest on {worst_label} "
        f"({lose_res['sub_scores'].get(worst_key, 0)}/100), which drags its score down."
    )
    return {"a": result_a, "b": result_b, "winner": winner, "reason": reason}


@app.get("/api/samples")
def get_samples() -> list:
    return samples_mod.list_samples()


@app.post("/api/samples/{sample_id}/analyze")
def analyze_sample(sample_id: str, lang: str = Form("ru")):
    if samples_mod.sample_image_path(sample_id) is None:
        return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
    job_id = new_job()
    thread = threading.Thread(target=run_sample_job, args=(job_id, sample_id, lang), daemon=True)
    thread.start()
    return {"job_id": job_id}


@app.get("/api/history")
def history() -> list:
    return db.list_history()


@app.get("/api/analysis/{analysis_id}")
def get_analysis_by_id(analysis_id: str):
    result = db.get_analysis(analysis_id)
    if result is None:
        return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
    return result


@app.get("/api/analysis/{analysis_id}/report.png")
def report_png(analysis_id: str, lang: str = "ru"):
    result = db.get_analysis(analysis_id)
    if result is None:
        return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
    design = resolve_url_path(result.get("image_url", ""))
    heat = resolve_url_path(result.get("heatmap_url", ""))
    if not design or not os.path.exists(design):
        return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
    png = report_mod.report_png_bytes(result, design, heat, lang)
    return Response(content=png, media_type="image/png")


@app.get("/api/analysis/{analysis_id}/report.pdf")
def report_pdf(analysis_id: str, lang: str = "ru"):
    result = db.get_analysis(analysis_id)
    if result is None:
        return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
    design = resolve_url_path(result.get("image_url", ""))
    heat = resolve_url_path(result.get("heatmap_url", ""))
    if not design or not os.path.exists(design):
        return error_response(404, "NOT_FOUND", ERROR_MESSAGES["NOT_FOUND"])
    pdf = report_mod.report_pdf_bytes(result, design, heat, lang)
    return Response(content=pdf, media_type="application/pdf")


# ---------------------------------------------------------------- mounts
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/samples", StaticFiles(directory=samples_mod.SAMPLES_DIR), name="samples")
os.makedirs(DATA_DIR, exist_ok=True)
app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")
