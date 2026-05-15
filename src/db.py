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
                ops_count INTEGER DEFAULT 0,
                device_id INTEGER DEFAULT 0,
                alias TEXT DEFAULT '',
                phase TEXT DEFAULT 'queued',
                anti_hack_pass INTEGER DEFAULT 0,
                anti_hack_fail INTEGER DEFAULT 0,
                compile_done INTEGER DEFAULT 0,
                compile_total INTEGER DEFAULT 0,
                group_id TEXT DEFAULT '',
                version INTEGER DEFAULT 0,
                op_name TEXT DEFAULT ''
            )
        """)
        # 老 db 升级 (incremental ALTER, 老表缺啥列就加啥)
        cols = {row[1] for row in c.execute("PRAGMA table_info(jobs)").fetchall()}
        if "device_id" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN device_id INTEGER DEFAULT 0")
        if "alias" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN alias TEXT DEFAULT ''")
        if "phase" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN phase TEXT DEFAULT 'queued'")
        if "anti_hack_pass" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN anti_hack_pass INTEGER DEFAULT 0")
        if "anti_hack_fail" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN anti_hack_fail INTEGER DEFAULT 0")
        if "compile_done" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN compile_done INTEGER DEFAULT 0")
        if "compile_total" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN compile_total INTEGER DEFAULT 0")
        if "group_id" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN group_id TEXT DEFAULT ''")
        if "version" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN version INTEGER DEFAULT 0")
        if "op_name" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN op_name TEXT DEFAULT ''")
        # 给 group_id 加索引加速查 next version
        c.execute("CREATE INDEX IF NOT EXISTS idx_jobs_group_id ON jobs(group_id)")
        c.commit()
        _LOCAL.conn = c
    return _LOCAL.conn


def new_job(ops_count: int, device_id: int = 0, alias: str = "") -> str:
    """Insert a fresh queued job (无 group), return its id. 兼容老 human path."""
    job_id = uuid.uuid4().hex[:12]
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    c = _conn()
    c.execute(
        "INSERT INTO jobs (id, created_at, status, summary, ops_count, device_id, alias) "
        "VALUES (?, ?, 'queued', '', ?, ?, ?)",
        (job_id, now, ops_count, device_id, (alias or "").strip()[:80]),
    )
    c.commit()
    return job_id


def new_job_with_group(
    ops_count: int, device_id: int, alias: str, op_name: str,
) -> tuple[str, str, int]:
    """Agent 路径用: 算 group_id (alias::op_name), 取 next version, 插入 job.

    Returns (job_id, group_id, version). BEGIN IMMEDIATE 防止并发 submit 同
    group 时 version 抢号.
    """
    alias_clean = (alias or "").strip()[:80]
    op_clean = (op_name or "").strip()[:80]
    group_id = f"{alias_clean}::{op_clean}" if alias_clean else f"::{op_clean}"
    job_id = uuid.uuid4().hex[:12]
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    c = _conn()
    c.execute("BEGIN IMMEDIATE")
    try:
        row = c.execute(
            "SELECT MAX(version) FROM jobs WHERE group_id=?", (group_id,),
        ).fetchone()
        next_v = (row[0] + 1) if (row and row[0] is not None) else 0
        c.execute(
            "INSERT INTO jobs (id, created_at, status, summary, ops_count, "
            "device_id, alias, group_id, version, op_name) "
            "VALUES (?, ?, 'queued', '', ?, ?, ?, ?, ?, ?)",
            (job_id, now, ops_count, device_id, alias_clean,
             group_id, next_v, op_clean),
        )
        c.commit()
        return job_id, group_id, next_v
    except sqlite3.Error:
        c.rollback()
        raise


def update_status(job_id: str, status: str, summary: Optional[str] = None) -> None:
    c = _conn()
    if summary is None:
        c.execute("UPDATE jobs SET status=? WHERE id=?", (status, job_id))
    else:
        c.execute("UPDATE jobs SET status=?, summary=? WHERE id=?", (status, summary, job_id))
    c.commit()


def update_progress(
    job_id: str,
    *,
    phase: Optional[str] = None,
    anti_hack_pass: Optional[int] = None,
    anti_hack_fail: Optional[int] = None,
    compile_done: Optional[int] = None,
    compile_total: Optional[int] = None,
) -> None:
    """部分字段更新, None 的字段不动."""
    sets = []
    args = []
    for col, val in [
        ("phase", phase),
        ("anti_hack_pass", anti_hack_pass),
        ("anti_hack_fail", anti_hack_fail),
        ("compile_done", compile_done),
        ("compile_total", compile_total),
    ]:
        if val is not None:
            sets.append(f"{col}=?")
            args.append(val)
    if not sets:
        return
    args.append(job_id)
    c = _conn()
    c.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", args)
    c.commit()


def get_job(job_id: str) -> Optional[dict]:
    c = _conn()
    row = c.execute(
        "SELECT id, created_at, status, summary, ops_count, device_id, alias, phase, anti_hack_pass, anti_hack_fail, compile_done, compile_total, group_id, version, op_name FROM jobs WHERE id=?",
        (job_id,),
    ).fetchone()
    if not row:
        return None
    return dict(zip(("id", "created_at", "status", "summary", "ops_count", "device_id", "alias",
     "phase", "anti_hack_pass", "anti_hack_fail", "compile_done", "compile_total",
     "group_id", "version", "op_name"), row))


def list_jobs(limit: int = 200) -> list[dict]:
    c = _conn()
    rows = c.execute(
        "SELECT id, created_at, status, summary, ops_count, device_id, alias, phase, anti_hack_pass, anti_hack_fail, compile_done, compile_total, group_id, version, op_name FROM jobs ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(zip(("id", "created_at", "status", "summary", "ops_count", "device_id", "alias",
     "phase", "anti_hack_pass", "anti_hack_fail", "compile_done", "compile_total",
     "group_id", "version", "op_name"), r)) for r in rows]


def pop_queued() -> Optional[dict]:
    """Atomically grab one queued job and mark it running.

    Returns the job dict (with status='running') or None if queue empty.
    """
    c = _conn()
    c.execute("BEGIN IMMEDIATE")
    try:
        row = c.execute(
            "SELECT id, created_at, status, summary, ops_count, device_id, alias, phase, anti_hack_pass, anti_hack_fail, compile_done, compile_total, group_id, version, op_name FROM jobs "
            "WHERE status='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if not row:
            c.commit()
            return None
        job_id = row[0]
        c.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
        c.commit()
        return dict(zip(("id", "created_at", "status", "summary", "ops_count", "device_id", "alias",
     "phase", "anti_hack_pass", "anti_hack_fail", "compile_done", "compile_total",
     "group_id", "version", "op_name"), row))
    except sqlite3.Error:
        c.rollback()
        raise
