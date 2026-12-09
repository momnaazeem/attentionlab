# AttentionLab

**Pre-flight visual & conversion testing in about 10 seconds.**

Small businesses spend real advertising money before they find out their
design is confusing and viewers never noticed the key part — the offer, the
button, the price, the logo. Real eye-tracking studies cost thousands of
dollars and take weeks. AttentionLab is a virtual eye-tracking lab: upload
an ad, flyer, poster, packaging design or landing-page screenshot and get a
predicted attention heatmap, the parts likely to be ignored, a design score,
and concrete fixes — **before** any ad money is spent.

> **Honesty note:** AttentionLab shows **predicted attention** from an AI +
> saliency model. It is a first screening, not a real eye-tracking study,
> and it never claims 100% accuracy. Every result in the app carries the
> label: *"Predicted attention (AI + saliency model). First screening, not
> a replacement for a lab study."*

## Setup

Requirements: Python 3.10+.

```bash
pip install -r requirements.txt
cp .env.example .env        # optional in DEMO_MODE — defaults work
```

`.env` values:

| Variable | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key for the AI design-analysis layer. Leave empty to run with the saliency-only fallback. |
| `ANTHROPIC_MODEL` | Vision-capable Claude model name (default `claude-sonnet-4-5`). |
| `DEMO_MODE` | `true` (default): bundled sample designs are served from pre-computed cached results, so the live demo works with **no API key and no internet**. |
| `DATA_DIR` | Where uploads, heatmaps and the SQLite history DB live. Defaults to `data/` in the project. On Vercel set it to `/tmp/attentionlab-data`. |

## Run

```bash
uvicorn app.main:app --port 8000
```

or use the one-line start scripts: `run.bat` (Windows) / `./run.sh`.

Open http://localhost:8000 — the server also prints the LAN URL, so phones
on the same WiFi can open it and test a design too.

## The 3-minute demo script (for judges)

1. **The confusing flyer (≈40 seconds).** On the home screen, click the
   sample **"Bakery Sale Flyer (confusing)"**. While it scans, say: the
   business printed this flyer and spent money — but did anyone see the
   Order Now button? Show the result: **score 38**, heatmap stuck on the
   cake and the big title, the **Order Now button is in the Ignored list
   marked CRITICAL** with only **3% attention share**, and the phone number
   is invisible too.
2. **The fix (≈40 seconds).** Go back and click **"Bakery Sale Flyer
   (fixed)"** — the same flyer after the fixes AttentionLab suggested.
   **Score 84**, gaze path runs headline → cake → offer → CTA, and the
   button now gets **22% attention share**.
3. **The proof (≈40 seconds).** Use **"Demo: Confusing vs Fixed flyer"**
   in the Compare panel: winner banner for the fixed design, 38 → 84.
   Then open one result, toggle the **gaze path**, **ignored zones** and
   **confusion points** layers, click a fix's **"Show on image"** button,
   and finish with the value line: a lab eye-tracking test takes weeks and
   thousands of dollars; this first screening takes about 10 seconds.
   (If there is time, upload any real ad photo — the live pipeline works
   on any image.)

## How the prediction works

1. **Saliency (bottom-up attention).** OpenCV spectral-residual saliency
   finds what visually pops. Three priors are added: a center bias, a face
   boost (Haar cascade), and a boost for large high-contrast text blocks
   (MSER / edge density). The map is normalized and blurred into the
   heatmap and a 32×32 attention grid.
2. **Gaze order.** The top 5 saliency peaks (non-maximum suppression) are
   ordered with an F-pattern reading prior to draw the predicted scan path.
3. **AI analysis (when a key is configured).** Claude vision receives the
   image plus the saliency peaks and returns strict, pydantic-validated
   JSON: elements with bounding boxes, ignored elements, confusion points,
   fixes and sub-scores — in the UI language (English / Roman Urdu / Urdu).
4. **Cross-check & scoring.** Each element's mean saliency and attention
   share are computed from the map. An element is *ignored* if its mean
   saliency is in the image's bottom 30% or the AI flagged it; ignored CTA
   or price elements are **CRITICAL**. Final score = focal clarity 25% +
   CTA visibility 30% + text readability 15% + clutter 15% + brand
   visibility 15%, minus 10 points per CRITICAL ignored element.
5. **No key / offline?** The pipeline still runs: sub-scores and fixes are
   derived from documented saliency heuristics, and results are marked
   `ai_used: false` with an "AI analysis unavailable" note. In DEMO_MODE
   the bundled samples serve their pre-computed caches.

## API

All errors use the shape `{"error": "CODE", "message": "..."}` with codes
`FILE_TOO_LARGE`, `BAD_FORMAT`, `AI_UNAVAILABLE`, `ANALYSIS_FAILED`,
`RATE_LIMITED`. Uploads are validated by **magic bytes** (PNG/JPG/WEBP),
capped at 8 MB, EXIF-stripped, and stored under random names.
`/api/analyze` is rate-limited to 10 requests/minute per IP.

| Endpoint | Description |
|---|---|
| `POST /api/analyze` | Multipart `image`, optional `goal`, `lang`. Creates a job → returns `{"job_id"}`. |
| `GET /api/jobs/{job_id}` | Job status: `{stage, result?}` — stages `prepare → saliency → ai → scoring → done`. |
| `POST /api/compare` | Multipart `image_a`, `image_b` → both results + `winner` + 2-line `reason`. In DEMO_MODE, uploads byte-identical to a bundled sample return its cached result. |
| `GET /api/samples` | The 4 bundled demo designs. |
| `POST /api/samples/{id}/analyze` | Job for a bundled sample (cache in DEMO_MODE). |
| `GET /api/history` | Recent analyses (pre-seeded with the samples). |
| `GET /api/analysis/{id}` | Full stored result JSON. |
| `GET /api/analysis/{id}/report.png?lang=ru` | One-page PNG report. |
| `GET /api/analysis/{id}/report.pdf?lang=ru` | One-page PDF report. |

```bash
# Analyze an image (job flow)
JOB=$(curl -s -X POST -F image=@my-ad.png -F goal=sales -F lang=ru localhost:8000/api/analyze | python3 -c "import json,sys; print(json.load(sys.stdin)['job_id'])")
curl -s localhost:8000/api/jobs/$JOB

# Samples and the demo story
curl -s localhost:8000/api/samples
curl -s -X POST -F image_a=@samples/bakery-confusing.png -F image_b=@samples/bakery-fixed.png localhost:8000/api/compare
```

## Project structure

```
attentionlab/
  requirements.txt  .env.example  README.md  vercel.json  run.bat  run.sh
  app/        main.py (routes, jobs)  saliency.py  ai_analysis.py
              scoring.py  report.py   db.py        samples.py
  scripts/    make_samples.py  (regenerates samples/ PNGs + cached results)
  static/     index.html  css/style.css  js/{app,i18n,canvas,api}.js
  samples/    4 demo designs (PNG) + heatmaps + cached result JSONs
  data/       runtime only: uploads, heatmaps, SQLite history (git-ignored)
```

## Deploy on Vercel

1. Push this folder to a GitHub repo and import it in Vercel.
2. Set environment variables: `DEMO_MODE=true` and
   `DATA_DIR=/tmp/attentionlab-data` (the serverless filesystem is
   read-only outside `/tmp`). `vercel.json` in the repo root already
   routes everything to the FastAPI app.
3. No `ANTHROPIC_API_KEY` is needed for the demo — samples serve from
   cache and uploads use the saliency-only fallback. Add a key later to
   enable the AI analysis layer.

## Known limitations

- Predicted attention is **not** a real eye-tracking study; it is a
  screening estimate to catch big design mistakes early.
- The saliency + vision model can be wrong on unusual designs (very
  abstract art, tiny dense text, heavy photography with faces everywhere).
- Scores are comparative guidance, not a guarantee of sales or clicks.
- A production version would add real eye-tracking calibration data,
  user-testing panels, and brand-specific models trained per industry.
- History and uploads live in a local SQLite DB / data folder; on
  serverless hosting they are kept in `/tmp` and are not permanent.
