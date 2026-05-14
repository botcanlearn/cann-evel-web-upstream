"""SQLite job state — single 'jobs' table, single connection per thread.

Schema:
    jobs(id TEXT PK, created_at TEXT, status TEXT, summary TEXT, ops_count INT)
        status ∈ {'queued', 'running', 'done', 'failed'}
        summary: short one-line for /jobs list (e.g. "8/10 ops passed")
        ops_count: total ops in this submission (parsed at upload time)
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from typing import Optional

_DATA_ROOT = os.environ.get("CANN_EVAL_DATA", "/app/data")
DB_PATH = os.environ.get("CANN_EVAL_DB", os.path.join(_DATA_ROOT, "jobs.db"))
_LOCAL = threading.local()


def _conn() -> sqlite3.Connection:
    if not hasattr(_LOCAL, "conn"):
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
        c.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT,
                ops_count INTEGER DEFAULT 0
            )
        """)
        c.commit()
        _LOCAL.conn = c
    return _LOCAL.conn


def new_job(ops_count: int) -> str:
    """Insert a fresh queued job, return its id."""
    job_id = uuid.uuid4().hex[:12]
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    c = _conn()
    c.execute(
        "INSERT INTO jobs (id, created_at, status, summary, ops_count) VALUES (?, ?, 'queued', '', ?)",
        (job_id, now, ops_count),
    )
    c.commit()
    return job_id


def update_status(job_id: str, status: str, summary: Optional[str] = None) -> None:
    c = _conn()
    if summary is None:
        c.execute("UPDATE jobs SET status=? WHERE id=?", (status, job_id))
    else:
        c.execute("UPDATE jobs SET status=?, summary=? WHERE id=?", (status, summary, job_id))
    c.commit()


def get_job(job_id: str) -> Optional[dict]:
    c = _conn()
    row = c.execute(
        "SELECT id, created_at, status, summary, ops_count FROM jobs WHERE id=?",
        (job_id,),
    ).fetchone()
    if not row:
        return None
    return dict(zip(("id", "created_at", "status", "summary", "ops_count"), row))


def list_jobs(limit: int = 200) -> list[dict]:
    c = _conn()
    rows = c.execute(
        "SELECT id, created_at, status, summary, ops_count FROM jobs ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(zip(("id", "created_at", "status", "summary", "ops_count"), r)) for r in rows]


def pop_queued() -> Optional[dict]:
    """Atomically grab one queued job and mark it running.

    Returns the job dict (with status='running') or None if queue empty.
    """
    c = _conn()
    c.execute("BEGIN IMMEDIATE")
    try:
        row = c.execute(
            "SELECT id, created_at, status, summary, ops_count FROM jobs "
            "WHERE status='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if not row:
            c.commit()
            return None
        job_id = row[0]
        c.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
        c.commit()
        return dict(zip(("id", "created_at", "status", "summary", "ops_count"), row))
    except sqlite3.Error:
        c.rollback()
        raise
