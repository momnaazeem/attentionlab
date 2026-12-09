#!/usr/bin/env bash
# AttentionLab — one-line start
cd "$(dirname "$0")"
exec python3 -m uvicorn app.main:app --port 8000
