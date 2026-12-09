"""SQLite persistence layer for scan history and saved custom models."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with row dictionary access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Create database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY,
                date TEXT NOT NULL,
                plant_name TEXT NOT NULL,
                disease TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_healthy INTEGER NOT NULL,
                source TEXT NOT NULL,
                image TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_models (
                name TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def list_scans(db_path: Path) -> list[dict[str, Any]]:
    """Return all saved leaf scans ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, date, plant_name, disease, confidence, is_healthy, source, image "
            "FROM scans ORDER BY date DESC"
        ).fetchall()
    return [
        {
            "id": r["id"],
            "date": r["date"],
            "plantName": r["plant_name"],
            "disease": r["disease"],
            "confidence": float(r["confidence"]),
            "isHealthy": bool(r["is_healthy"]),
            "source": r["source"],
            "image": r["image"],
        }
        for r in rows
    ]


def add_scan(db_path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Insert a scan record and return the stored payload."""
    scan_id = str(entry.get("id") or uuid.uuid4())
    date = str(entry.get("date") or datetime.now(timezone.utc).isoformat())
    plant_name = str(entry.get("plantName") or "Unknown Plant")
    disease = str(entry.get("disease") or "Unknown")
    confidence = float(entry.get("confidence") or 0.0)
    is_healthy = 1 if entry.get("isHealthy") else 0
    source = str(entry.get("source") or "pretrained")
    image = entry.get("image")

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scans (id, date, plant_name, disease, confidence, is_healthy, source, image)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (scan_id, date, plant_name, disease, confidence, is_healthy, source, image),
        )
        conn.commit()

    return {
        "id": scan_id,
        "date": date,
        "plantName": plant_name,
        "disease": disease,
        "confidence": confidence,
        "isHealthy": bool(is_healthy),
        "source": source,
        "image": image,
    }


def delete_scan(db_path: Path, scan_id: str) -> bool:
    """Delete a single scan by id; return True if a row was removed."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_scans(db_path: Path) -> int:
    """Delete all scan history rows and return how many were removed."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM scans")
        conn.commit()
        return cur.rowcount


def save_model_payload(db_path: Path, name: str, payload: dict[str, Any]) -> str:
    """Persist a trained plant-care.json model payload in SQLite."""
    updated_at = datetime.now(timezone.utc).isoformat()
    raw = json.dumps(payload)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO saved_models (name, updated_at, payload_json)
            VALUES (?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                updated_at = excluded.updated_at,
                payload_json = excluded.payload_json
            """,
            (name, updated_at, raw),
        )
        conn.commit()
    return updated_at


def load_model_payload(db_path: Path, name: str) -> dict[str, Any] | None:
    """Retrieve a saved model JSON payload by name, or None if missing."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM saved_models WHERE name = ?", (name,)
        ).fetchone()
    if not row:
        return None
    return json.loads(row["payload_json"])


def delete_model_payload(db_path: Path, name: str) -> bool:
    """Delete a saved model entry from SQLite."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM saved_models WHERE name = ?", (name,))
        conn.commit()
        return cur.rowcount > 0
