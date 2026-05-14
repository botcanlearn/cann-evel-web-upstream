"""FastAPI app: upload + status + report + history + downloads.

Routes:
    GET  /                      → upload form
    POST /upload                → save file, enqueue, redirect to /jobs/<id>
    GET  /jobs                  → list of jobs
    GET  /jobs/<id>             → status page (auto-refreshes if not done)
    GET  /report/<id>           → report page (only meaningful if status=done)
    GET  /download/<id>/<path>  → static file from job dir (logs/source/json)
    GET  /api/jobs/<id>         → job status as JSON (for the status page poller)
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import db, eval_runner, report_render, worker

DATA_ROOT = Path(os.environ.get("CANN_EVAL_DATA", "/app/data"))
TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"

log = logging.getLogger("cann_eval_web.app")

app = FastAPI(title="cann-bench eval service")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
def _start_worker_thread() -> None:
    """Spin up the background worker as a daemon thread alongside uvicorn."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    t = threading.Thread(target=worker.run_forever, name="cann-eval-worker", daemon=True)
    t.start()
    log.info("background worker thread started")


# ---------------- pages ---------------- #

@app.get("/", response_class=HTMLResponse)
def upload_page(request: Request):
    return templates.TemplateResponse(request, "upload.html", {})


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    if not name.endswith((".tar.gz", ".tgz", ".tar", ".zip")):
        raise HTTPException(400, "Only .tar.gz / .tgz / .tar / .zip are accepted")

    # save first, then peek at op count for db record
    tmp_id = "_tmp_" + os.urandom(4).hex()
    tmp_dir = DATA_ROOT / "jobs" / tmp_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ext = ".tar.gz" if name.endswith(".tar.gz") else ("." + name.rsplit(".", 1)[-1])
    upload_path = tmp_dir / f"upload{ext}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    # peek at op count by extracting briefly to a side dir
    peek_dir = tmp_dir / "_peek"
    try:
        eval_runner.extract_upload(upload_path, peek_dir)
        ops = eval_runner.discover_ops(peek_dir)
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(400, f"failed to read upload: {e}")
    finally:
        # we don't need the peek extraction anymore; worker will re-extract clean
        if peek_dir.exists():
            shutil.rmtree(peek_dir, ignore_errors=True)

    if not ops:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(400, "No valid csrc/ops/<op>/{op_kernel,op_plugin,CMakeLists.txt} found in upload")

    # create real job, rename dir
    job_id = db.new_job(ops_count=len(ops))
    final_dir = DATA_ROOT / "jobs" / job_id
    tmp_dir.rename(final_dir)
    log.info(f"[{job_id}] queued — {len(ops)} ops: {ops}")
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@app.get("/jobs", response_class=HTMLResponse)
def jobs_list(request: Request):
    rows = db.list_jobs(limit=200)
    return templates.TemplateResponse(request, "jobs.html", {"jobs": rows})


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_status_page(request: Request, job_id: str):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return templates.TemplateResponse(request, "job_status.html", {"job": job})


@app.get("/api/jobs/{job_id}")
def job_status_api(job_id: str):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return JSONResponse(job)


@app.get("/report/{job_id}", response_class=HTMLResponse)
def report_page(request: Request, job_id: str):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    job_dir = DATA_ROOT / "jobs" / job_id
    result = report_render.load_result_json(job_dir)
    if not result:
        # not done yet; bounce back to status
        return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)
    ctx = report_render.render_context(job_id, result, job_dir / "artifacts")
    ctx["job"] = job
    return templates.TemplateResponse(request, "report.html", ctx)


@app.get("/download/{job_id}/{rel_path:path}")
def download(job_id: str, rel_path: str):
    job_dir = (DATA_ROOT / "jobs" / job_id).resolve()
    target = (job_dir / rel_path).resolve()
    # path traversal guard
    try:
        target.relative_to(job_dir)
    except ValueError:
        raise HTTPException(400, "invalid path")
    if not target.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(str(target))
