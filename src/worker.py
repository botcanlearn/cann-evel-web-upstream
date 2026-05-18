"""Background worker: pop queued jobs from sqlite, run eval, persist report.

Single-threaded — by design, since the underlying NPU + cann-bench workspace
is shared and not re-entrant. If you want parallelism, that's another design
discussion (each worker would need its own cann-bench checkout + NPU).
"""
from __future__ import annotations

import logging
import os
import time
import traceback
from pathlib import Path

from . import db
from . import eval_runner
from . import report_render

DATA_ROOT = Path(os.environ.get("CANN_EVAL_DATA", "/app/data"))
POLL_INTERVAL_SEC = float(os.environ.get("CANN_EVAL_POLL_SEC", "2"))
JOB_TIMEOUT_SEC = int(os.environ.get("CANN_EVAL_TIMEOUT_SEC", "1800"))

log = logging.getLogger("cann_eval_web.worker")


def _process_job(job: dict) -> None:
    job_id = job["id"]
    job_dir = DATA_ROOT / "jobs" / job_id
    log.info(f"[{job_id}] starting eval")

    uploads_dir = job_dir / "uploads"
    if not uploads_dir.is_dir() or not list(uploads_dir.glob("*.txt")):
        msg = "no .txt files in uploads/ dir"
        log.error(f"[{job_id}] {msg}")
        db.update_status(job_id, "failed", msg)
        return

    try:
        result = eval_runner.evaluate_submission(
            job_id=job_id,
            device_id=int(job.get("device_id") or 0),
            case_id=None,  # cann-bench: 跑所有 case; MKB 路径不看这字段
            timeout=JOB_TIMEOUT_SEC,
        )
        report_render.save_result_json(job_dir, result)
        # pack 全套 (uploads + eval_stdout + result + artifacts/) 进 artifacts.tar.gz
        # 必须在 save_result_json 之后, 否则 result.json 还没写入
        eval_runner.pack_artifacts(job_dir)
        db.update_progress(job_id, phase="done")
        db.update_status(job_id, "done", result.get("summary", ""))
        log.info(f"[{job_id}] done — {result.get('summary', '(no summary)')}")
    except Exception as e:
        tb = traceback.format_exc()
        log.error(f"[{job_id}] worker exception: {e}\n{tb}")
        # persist the traceback so user can see it
        report_render.save_result_json(job_dir, {
            "ops": [],
            "summary": f"worker error: {type(e).__name__}",
            "eval": {"exit_code": -1, "stdout": "", "stderr": tb, "timed_out": False},
            "_worker_exception": str(e),
        })
        db.update_progress(job_id, phase="failed")
        db.update_status(job_id, "failed", f"worker exception: {type(e).__name__}")


def run_forever() -> None:
    """Main loop. Poll sqlite for queued jobs, process them."""
    logging.basicConfig(
        level=os.environ.get("CANN_EVAL_LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log.info("worker started; poll interval %.1fs, job timeout %ds", POLL_INTERVAL_SEC, JOB_TIMEOUT_SEC)
    while True:
        try:
            job = db.pop_queued()
        except Exception as e:
            log.error("pop_queued error: %s", e)
            time.sleep(POLL_INTERVAL_SEC)
            continue
        if job is None:
            time.sleep(POLL_INTERVAL_SEC)
            continue
        _process_job(job)


if __name__ == "__main__":
    run_forever()
