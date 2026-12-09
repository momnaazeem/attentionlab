"""SQLite history store for AttentionLab analyses."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import List, Optional

_LOCK = threading.Lock()


def db_path() -> str:
    # DATA_DIR is configurable so serverless hosts (Vercel) can point it at
    # a writable /tmp folder; locally it defaults to <project>/data.
    base = os.environ.get("DATA_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
    )
    try:
        os.makedirs(base, exist_ok=True)
    except OSError:
        pass
    return os.path.join(base, "attentionlab.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            score INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            result_json TEXT NOT NULL
        )
        """
    )
    return conn


def save_analysis(analysis_id: str, filename: str, score: int, result: dict) -> None:
    created = datetime.now(timezone.utc).isoformat()
    with _LOCK:
        conn = _connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO analyses (id, filename, score, created_at, result_json) VALUES (?, ?, ?, ?, ?)",
                (analysis_id, filename, int(score), created, json.dumps(result)),
            )
            conn.commit()
        finally:
            conn.close()


def list_history(limit: int = 20) -> List[dict]:
    with _LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT id, filename, score, created_at FROM analyses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def get_analysis(analysis_id: str) -> Optional[dict]:
    with _LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT result_json FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["result_json"])
        finally:
            conn.close()


def history_count() -> int:
    with _LOCK:
        conn = _connect()
        try:
            row = conn.execute("SELECT COUNT(*) AS n FROM analyses").fetchone()
            return int(row["n"])
        finally:
            conn.close()


def seed_history(entries: List[dict]) -> None:
    """Pre-seed history so it is never empty (entries are sample analyses).

    Each entry: {id, filename, score, result}. Existing ids are kept.
    """
    with _LOCK:
        conn = _connect()
        try:
            base_time = datetime.now(timezone.utc)
            for i, entry in enumerate(entries):
                exists = conn.execute(
                    "SELECT 1 FROM analyses WHERE id = ?", (entry["id"],)
                ).fetchone()
                if exists:
                    continue
                # Stagger timestamps so ordering looks like real usage.
                ts = base_time.replace(microsecond=0)
                created = f"{ts.isoformat()}"
                conn.execute(
                    "INSERT INTO analyses (id, filename, score, created_at, result_json) VALUES (?, ?, ?, ?, ?)",
                    (entry["id"], entry["filename"], int(entry["score"]), created,
                     json.dumps(entry["result"])),
                )
            conn.commit()
        finally:
            conn.close()
