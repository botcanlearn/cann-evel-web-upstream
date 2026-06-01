"""SQLite job state — 'jobs' table + 'analysis_records' table.

Schema:
    jobs(id TEXT PK, created_at TEXT, status TEXT, summary TEXT, ops_count INT, ...)
        status ∈ {'queued', 'running', 'done', 'failed'}
        summary: short one-line for /jobs list (e.g. "8/10 ops passed")
        ops_count: total ops in this submission (parsed at upload time)

    analysis_records(id INTEGER PK AUTOINCREMENT, job_id TEXT, op_name TEXT, ...)
        L2 归因分析每个 op 一条, 用于 /analysis 统计页 (累计 AI 调用数 / 成本 /
        根因 top N / bucket 分布). 即使没启用 AI 也会写 (bucket+root_cause 由 L1 算).
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from typing import List, Optional

_DATA_ROOT = os.environ.get("CANN_EVAL_DATA", "/app/data")
DB_PATH = os.environ.get("CANN_EVAL_DB", os.path.join(_DATA_ROOT, "jobs.db"))
_LOCAL = threading.local()


def _conn() -> sqlite3.Connection:
    if not hasattr(_LOCAL, "conn"):
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
        # 多 worker 并发 + API 轮询读: WAL 让读不阻塞写、写不阻塞读; busy_timeout 兜底锁等待
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA busy_timeout=10000")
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
                op_name TEXT DEFAULT '',
                kind TEXT DEFAULT 'eval',
                debug_mode TEXT DEFAULT '',
                debug_of TEXT DEFAULT ''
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
        # debug 接口: kind 区分 eval/debug, debug_mode 记 plog/coredump/memcheck/run,
        # debug_of 记复用源码的那个 eval job_id (旁路评分: kind='debug' 不计 version/不进聚合)
        if "kind" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN kind TEXT DEFAULT 'eval'")
        if "debug_mode" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN debug_mode TEXT DEFAULT ''")
        if "debug_of" not in cols:
            c.execute("ALTER TABLE jobs ADD COLUMN debug_of TEXT DEFAULT ''")
        # 给 group_id 加索引加速查 next version
        c.execute("CREATE INDEX IF NOT EXISTS idx_jobs_group_id ON jobs(group_id)")

        # L2 归因分析记录表
        c.execute("""
            CREATE TABLE IF NOT EXISTS analysis_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                op_name TEXT NOT NULL,
                bucket TEXT NOT NULL,
                short_note TEXT,
                ai_called INTEGER DEFAULT 0,
                ai_cost_usd REAL DEFAULT 0.0,
                ai_duration_s REAL DEFAULT 0.0,
                hardware TEXT,
                root_cause TEXT DEFAULT '',
                first_error TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES jobs(id)
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_analysis_job_id ON analysis_records(job_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_analysis_bucket ON analysis_records(bucket)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_analysis_created_at ON analysis_records(created_at)")

        # analysis_records 表 ALTER 升级 (兼容老 db)
        ar_cols = {row[1] for row in c.execute("PRAGMA table_info(analysis_records)").fetchall()}
        if "root_cause" not in ar_cols:
            c.execute("ALTER TABLE analysis_records ADD COLUMN root_cause TEXT DEFAULT ''")
        if "first_error" not in ar_cols:
            c.execute("ALTER TABLE analysis_records ADD COLUMN first_error TEXT DEFAULT ''")

        c.commit()
        _LOCAL.conn = c
    return _LOCAL.conn


_JOB_COLS = ("id", "created_at", "status", "summary", "ops_count", "device_id", "alias",
             "phase", "anti_hack_pass", "anti_hack_fail", "compile_done", "compile_total",
             "group_id", "version", "op_name", "kind", "debug_mode", "debug_of")
_JOB_COLS_SQL = ", ".join(_JOB_COLS)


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


def new_debug_job(
    device_id: int, alias: str, op_name: str, debug_mode: str, debug_of: str = "",
) -> str:
    """Insert a queued debug job, return its id.

    旁路评分: kind='debug', 不计 version (不调 new_job_with_group 的 version 递增),
    不进 experiment 聚合 (list_aliases / jobs_by_aliases 已按 kind='eval' 过滤)。
    debug_of: 复用源码的那个 eval job_id (独立上传时为 '')。
    """
    job_id = uuid.uuid4().hex[:12]
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    c = _conn()
    c.execute(
        "INSERT INTO jobs (id, created_at, status, summary, ops_count, device_id, "
        "alias, op_name, kind, debug_mode, debug_of) "
        "VALUES (?, ?, 'queued', '', 1, ?, ?, ?, 'debug', ?, ?)",
        (job_id, now, device_id, (alias or "").strip()[:80],
         (op_name or "").strip()[:80], debug_mode, debug_of),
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
        f"SELECT {_JOB_COLS_SQL} FROM jobs WHERE id=?",
        (job_id,),
    ).fetchone()
    if not row:
        return None
    return dict(zip(_JOB_COLS, row))


def list_jobs(limit: int = 200) -> list[dict]:
    c = _conn()
    rows = c.execute(
        f"SELECT {_JOB_COLS_SQL} FROM jobs ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(zip(_JOB_COLS, r)) for r in rows]


def list_aliases() -> list[dict]:
    """所有非空实验名 (alias) + 各自 job 数, 按最近一次提交倒序。给实验报告选择器用。"""
    c = _conn()
    rows = c.execute(
        "SELECT alias, COUNT(*) AS n, MAX(created_at) AS last FROM jobs "
        "WHERE alias IS NOT NULL AND alias != '' AND kind='eval' "
        "GROUP BY alias ORDER BY last DESC"
    ).fetchall()
    return [{"alias": r[0], "count": r[1], "last": r[2]} for r in rows]


def jobs_by_aliases(aliases: list[str]) -> list[dict]:
    """取一组实验名下的所有 job (任意状态), 按 created_at 倒序。空列表则返 []。"""
    aliases = [a for a in (aliases or []) if a]
    if not aliases:
        return []
    c = _conn()
    placeholders = ", ".join("?" for _ in aliases)
    rows = c.execute(
        f"SELECT {_JOB_COLS_SQL} FROM jobs WHERE alias IN ({placeholders}) "
        f"AND kind='eval' ORDER BY created_at DESC",
        aliases,
    ).fetchall()
    return [dict(zip(_JOB_COLS, r)) for r in rows]


def pop_queued() -> Optional[dict]:
    """Atomically grab one queued job and mark it running.

    Returns the job dict (with status='running') or None if queue empty.
    """
    c = _conn()
    c.execute("BEGIN IMMEDIATE")
    try:
        row = c.execute(
            f"SELECT {_JOB_COLS_SQL} FROM jobs "
            "WHERE status='queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if not row:
            c.commit()
            return None
        job_id = row[0]
        c.execute("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
        c.commit()
        return dict(zip(_JOB_COLS, row))
    except sqlite3.Error:
        c.rollback()
        raise


def delete_job(job_id: str) -> bool:
    """删除 job 及关联的 analysis_records.

    Returns True 如果删除成功, False 如果 job 不存在.
    上层用 /jobs/<id>/delete 路由调.
    """
    c = _conn()
    row = c.execute("SELECT id FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        return False
    c.execute("DELETE FROM analysis_records WHERE job_id=?", (job_id,))
    c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    c.commit()
    return True


# ---------------- analysis_records helpers (L2) ---------------- #

def save_analysis_record(
    job_id: str,
    op_name: str,
    bucket: str,
    short_note: str,
    ai_called: bool,
    ai_cost_usd: float = 0.0,
    ai_duration_s: float = 0.0,
    hardware: Optional[str] = None,
    root_cause: Optional[str] = None,
    first_error: Optional[str] = None,
) -> None:
    """L2 worker 处理完 job 后逐 op 调一次."""
    c = _conn()
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    c.execute(
        "INSERT INTO analysis_records "
        "(job_id, op_name, bucket, short_note, ai_called, ai_cost_usd, ai_duration_s, "
        "hardware, root_cause, first_error, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, op_name, bucket, short_note, int(ai_called), float(ai_cost_usd),
         float(ai_duration_s), hardware or "", root_cause or "", first_error or "", now),
    )
    c.commit()


def list_analysis_records(limit: int = 200) -> List[dict]:
    """最近 N 条归因记录, 倒序. /analysis 页面用."""
    c = _conn()
    rows = c.execute(
        "SELECT id, job_id, op_name, bucket, short_note, ai_called, ai_cost_usd, "
        "ai_duration_s, hardware, root_cause, first_error, created_at "
        "FROM analysis_records ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    cols = ("id", "job_id", "op_name", "bucket", "short_note", "ai_called",
            "ai_cost_usd", "ai_duration_s", "hardware", "root_cause", "first_error",
            "created_at")
    return [dict(zip(cols, r)) for r in rows]


def get_analysis_stats() -> dict:
    """汇总 /analysis 统计页要的数:
       总数 / 最近 7d / bucket 分布 / 根因 top20 / AI 调用累计 + 总耗时 + 总成本.
    """
    from datetime import datetime, timedelta
    c = _conn()
    total = c.execute("SELECT COUNT(*) FROM analysis_records").fetchone()[0]

    bucket_rows = c.execute(
        "SELECT bucket, COUNT(*) FROM analysis_records GROUP BY bucket ORDER BY 2 DESC"
    ).fetchall()
    bucket_counts = {r[0]: r[1] for r in bucket_rows}

    rc_rows = c.execute(
        "SELECT root_cause, COUNT(*) FROM analysis_records "
        "WHERE root_cause != '' GROUP BY root_cause ORDER BY 2 DESC LIMIT 20"
    ).fetchall()
    root_cause_counts = {r[0]: r[1] for r in rc_rows}

    ai_row = c.execute(
        "SELECT COUNT(*), COALESCE(SUM(ai_cost_usd), 0), COALESCE(SUM(ai_duration_s), 0) "
        "FROM analysis_records WHERE ai_called=1"
    ).fetchone()
    ai_called_count, ai_total_cost, ai_total_duration = ai_row

    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    week_count = c.execute(
        "SELECT COUNT(*) FROM analysis_records WHERE created_at >= ?", (week_ago,)
    ).fetchone()[0]

    latest = c.execute("SELECT MAX(created_at) FROM analysis_records").fetchone()[0]

    return {
        "total": total,
        "week_count": week_count,
        "latest_date": latest,
        "bucket_counts": bucket_counts,
        "root_cause_counts": root_cause_counts,
        "ai_called_count": ai_called_count,
        "ai_total_cost": round(ai_total_cost, 4),
        "ai_total_duration": round(ai_total_duration, 1),
    }
