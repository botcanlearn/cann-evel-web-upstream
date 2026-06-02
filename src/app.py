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

import json
import logging
import os
import threading
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import anti_hack, db, debug_runner, experiment_report, report_render, worker

DATA_ROOT = Path(os.environ.get("CANN_EVAL_DATA", "/app/data"))
DEFAULT_DEVICE_ID = int(os.environ.get("EVAL_NPU_DEVICE_ID", "0"))

# 服务角色: 'human' (默认) 给团队成员浏览器用, 含上传表单;
# 'agent' 给程序用, 上传页改成 API 文档 + 历史只读, POST /upload 返 403
SERVICE_ROLE = os.environ.get("SERVICE_ROLE", "human").lower()
if SERVICE_ROLE not in ("human", "agent"):
    log.warning(f"unknown SERVICE_ROLE={SERVICE_ROLE!r}, falling back to 'human'")
    SERVICE_ROLE = "human"

# 公网/内网可达的 URL — 用在 /api/v1/help 和模板的 curl 示例 / 跨服务链接里
# 部署时设成实际可达的 URL (如 http://your-host:8765);
# 不设则 fallback 到 localhost:<port> (走 SSH 隧道时用)
_self_port = os.environ.get("CANN_EVAL_PORT", "8765")
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", f"http://localhost:{_self_port}").rstrip("/")
PEER_BASE_URL = os.environ.get("PEER_BASE_URL", "").rstrip("/")  # 没配就在模板里隐藏跨链
TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"

log = logging.getLogger("cann_eval_web.app")

app = FastAPI(title="kernel evaluation service")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# 注入到所有模板渲染时可用的全局变量
templates.env.globals["service_role"] = SERVICE_ROLE
templates.env.globals["service_label"] = (
    "Agent 服务 · 只读 + API" if SERVICE_ROLE == "agent" else "人提交"
)
templates.env.globals["self_url"] = PUBLIC_BASE_URL
templates.env.globals["peer_url"] = PEER_BASE_URL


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
    """SERVICE_ROLE 决定渲染哪个模板:
    - human: upload.html (含上传表单)
    - agent: upload_agent.html (只展示 API 文档, 无表单)
    """
    template = "upload_agent.html" if SERVICE_ROLE == "agent" else "upload.html"
    return templates.TemplateResponse(
        request, template,
        {"default_device_id": DEFAULT_DEVICE_ID,
         "device_pool": worker.DEVICE_POOL},
    )


_OP_NAME_RE = __import__("re").compile(r"^[a-z][a-z0-9_]*$")


@app.post("/upload")
async def upload(
    files: List[UploadFile] = File(...),
    device_id: int = Form(...),
    alias: str = Form(""),
):
    if SERVICE_ROLE == "agent":
        raise HTTPException(
            403,
            "本服务为 Agent (API only), 不接受网页表单上传. "
            "Agent 程序请走 POST /api/v1/submit (multipart/form-data, 同样字段).",
        )
    """接受 1 个或多个 .txt 文件 + NPU 板号. 每个文件 = 一个算子, op 名 = 文件名 stem.

    校验:
      - 至少 1 个文件
      - device_id 在 0-15 之间
      - 每个文件名必须是 <op>.txt, op 满足 ^[a-z][a-z0-9_]*$
      - 文件名不重复
    成功后落到 data/jobs/<id>/uploads/<op>.txt 并入队 (绑定到指定 device_id).
    """
    if not files:
        raise HTTPException(400, "至少要上传 1 个 .txt")
    if device_id < 0 or device_id > 15:
        raise HTTPException(400, f"device_id 必须在 0-15 之间, 收到 {device_id}")

    ops_seen: dict[str, str] = {}   # op_name → original filename, 用于查重
    saved: list[tuple[str, bytes]] = []   # [(op_name, content_bytes)]
    for f in files:
        name = (f.filename or "").strip()
        if not name.lower().endswith(".txt"):
            raise HTTPException(400, f"'{name}' 不是 .txt 文件")
        op_name = os.path.basename(name)[:-4]   # strip .txt
        if not _OP_NAME_RE.match(op_name):
            raise HTTPException(
                400, f"算子名 '{op_name}' 不合法 (要 ^[a-z][a-z0-9_]*$); 文件名: {name}",
            )
        if op_name in ops_seen:
            raise HTTPException(400, f"算子名 '{op_name}' 重复 (已有 {ops_seen[op_name]})")
        ops_seen[op_name] = name
        content = await f.read()
        saved.append((op_name, content))

    # 在落盘前: 解析 + detect format + 强制单 format
    formats: dict[str, str] = {}
    for op_name, content in saved:
        try:
            _, fmt = anti_hack.parse_txt(content.decode("utf-8", errors="replace"), f"<{op_name}.txt>")
        except ValueError as e:
            raise HTTPException(400, f"算子 '{op_name}' 的 .txt 解析失败: {e}")
        formats[op_name] = fmt
    distinct_fmts = set(formats.values())
    if len(distinct_fmts) > 1:
        raise HTTPException(
            400,
            "本次提交混传了多种格式 (cann-bench 4-string 和 MKB 6-string), "
            f"必须分两次提. 检测到: {formats}",
        )

    # 落盘 + 入队。
    # 多文件 且 本服务开了卡池 → 拆成「一文件一 job」, device_id 在卡池上轮询分配,
    # worker 池就能把它们铺到多张卡上并行 (一个 job 内部是串行的, 拆开才并行)。
    # 单文件 / 无卡池 (单 worker 模式) → 沿用单 job 老行为, 绑定表单选的 device_id。
    pool = worker.DEVICE_POOL
    if len(saved) > 1 and pool:
        job_ids: list[str] = []
        for i, (op_name, content) in enumerate(saved):
            dev = pool[i % len(pool)]
            jid = db.new_job(ops_count=1, device_id=dev, alias=alias)
            uploads = DATA_ROOT / "jobs" / jid / "uploads"
            uploads.mkdir(parents=True, exist_ok=True)
            (uploads / f"{op_name}.txt").write_bytes(content)
            job_ids.append(jid)
            log.info(f"[{jid}] queued{(' (' + alias + ')') if alias else ''} — op {op_name} on NPU {dev}")
        log.info(f"多文件上传: {len(saved)} 个 txt 拆成 {len(job_ids)} 个 job, "
                 f"轮询铺到卡池 {pool} 并行")
        # N 个 job 无法跳到单个 job 页, 跳到列表 (会按 op 炸成 N 行)
        return RedirectResponse(url="/jobs", status_code=303)

    job_id = db.new_job(ops_count=len(saved), device_id=device_id, alias=alias)
    job_dir = DATA_ROOT / "jobs" / job_id
    uploads = job_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    for op_name, content in saved:
        (uploads / f"{op_name}.txt").write_bytes(content)
    log.info(f"[{job_id}] queued{(' (' + alias + ')') if alias else ''} — {len(saved)} ops on NPU {device_id}: {sorted(ops_seen.keys())}")
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@app.post("/api/v1/precheck")
async def precheck(files: List[UploadFile] = File(...)):
    """批量提交前预检 (不落盘/不入队): 复用与 /upload 完全相同的校验链
    (.txt 后缀 → op 名合法 → 重名 → anti_hack.parse_txt 解析 → 混格式),
    返回每个文件 ok/原因 + 是否混格式。给上传页前端在提交前精确剔除会报错的文件,
    判定与最终 /upload 一致 (正则前端预筛抓不到语法错等问题, 这里能)。"""
    results: list[dict] = []
    ops_seen: dict[str, str] = {}
    fmts: set[str] = set()
    for f in files:
        name = (f.filename or "").strip()
        op = os.path.basename(name)[:-4] if name.lower().endswith(".txt") else name
        entry = {"filename": name, "op": op, "ok": False, "fmt": None, "reason": None}
        if not name.lower().endswith(".txt"):
            entry["reason"] = f"'{name}' 不是 .txt 文件"
        elif not _OP_NAME_RE.match(op):
            entry["reason"] = f"算子名 '{op}' 不合法 (要 ^[a-z][a-z0-9_]*$)"
        elif op in ops_seen:
            entry["reason"] = f"算子名 '{op}' 重复 (已有 {ops_seen[op]})"
        else:
            ops_seen[op] = name
            content = await f.read()
            try:
                _, fmt = anti_hack.parse_txt(content.decode("utf-8", errors="replace"), f"<{op}.txt>")
                entry["ok"] = True
                entry["fmt"] = fmt
                fmts.add(fmt)
            except ValueError as e:
                entry["reason"] = f"解析失败: {e}"
        results.append(entry)
    return JSONResponse({
        "results": results,
        "formats": sorted(fmts),
        "mixed_format": len(fmts) > 1,
    })


@app.get("/jobs", response_class=HTMLResponse)
def jobs_list(request: Request):
    """Per-op view: 1 行 = 1 个 op 的结果. 多 op 一次提交 → 炸成 N 行共享 job 元信息.

    没 result.json 的 (queued/running/早期失败) 渲染 1 个 placeholder 行, op_name
    用 jobs 表里的 op_name (单 op 提交时有, 多 op 时空).
    """
    jobs = db.list_jobs(limit=200)
    # 没 result.json 的 job 用同 shape 的占位 (模板访问 v.compiled / v.performance_ms 等)
    empty_verdict = report_render.extract_single_op_verdict(DATA_ROOT / "__nonexistent__")
    rows = []
    for j in jobs:
        job_dir = DATA_ROOT / "jobs" / j["id"]
        per_op = report_render.extract_all_op_verdicts(job_dir)
        if not per_op:
            row = dict(j)
            row["op_name"] = j.get("op_name") or ""
            row["verdict_info"] = empty_verdict
            rows.append(row)
            continue
        for v in per_op:
            row = dict(j)
            row["op_name"] = v.get("op_name") or j.get("op_name") or ""
            row["verdict_info"] = v
            rows.append(row)
    return templates.TemplateResponse(request, "jobs.html", {"jobs": rows})


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_status_page(request: Request, job_id: str):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return templates.TemplateResponse(request, "job_status.html", {"job": job})


@app.post("/jobs/{job_id}/delete")
def delete_job_route(job_id: str):
    """删 job + 关联 analysis_records, 重定向回历史列表."""
    if not db.delete_job(job_id):
        raise HTTPException(404, "job not found")
    return RedirectResponse(url="/jobs", status_code=303)


@app.get("/analysis", response_class=HTMLResponse)
def analysis_stats_page(request: Request):
    """L2 归因统计页: 根因 top N + bucket 分布 + AI 调用累计 + 最近记录."""
    stats = db.get_analysis_stats()
    records = db.list_analysis_records(limit=200)
    return templates.TemplateResponse(request, "analysis.html",
                                       {"stats": stats, "records": records})


@app.get("/experiments", response_class=HTMLResponse)
def experiments_page(
    request: Request,
    alias: List[str] = Query(default=[]),
    mode: str = "best",
):
    """实验报告: 选一个或多个实验名 (alias) → 跨 job 聚合统计 (全局分析).

    mode=best (每算子取最优版本, 默认) | latest (每算子取最新版本) | all (所有提交).
    """
    mode = mode if mode in ("best", "latest", "all") else "best"
    all_aliases = db.list_aliases()
    selected = [a for a in alias if a]
    report = (
        experiment_report.build_report(selected, mode, DATA_ROOT)
        if selected else None
    )
    # 恰好选 2 个实验 → 额外给一份「交集算子左右对比」(固定 best 口径)
    comparison = (
        experiment_report.build_comparison(selected[0], selected[1], DATA_ROOT)
        if len(selected) == 2 else None
    )
    return templates.TemplateResponse(request, "experiments.html", {
        "all_aliases": all_aliases,
        "selected": selected,
        "report": report,
        "comparison": comparison,
        "mode": mode,
    })


@app.get("/experiments/download")
def experiments_download(
    alias: List[str] = Query(default=[]),
    mode: str = "best",
):
    """把选中实验 (alias) 按当前 mode 去重后的每个算子打成一个 zip 现下。

    口径与 /experiments 页面完全一致 (best/latest/all)。每个算子含源码 + per-op
    日志 + report.json, 另附 _summary.csv / _summary.json。
    """
    mode = mode if mode in ("best", "latest", "all") else "best"
    selected = [a for a in alias if a]
    if not selected:
        raise HTTPException(400, "未选择任何实验 (alias)")
    built = experiment_report.build_experiment_zip(selected, mode, DATA_ROOT)
    if built is None:
        raise HTTPException(404, "选中的实验没有可打包的算子记录 (可能还没跑完 / 无 result.json)")
    data, filename = built
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/jobs/{job_id}")
def job_status_api(job_id: str):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return JSONResponse(job)


# ====================================================================
# JSON API for programmatic agents (SSH tunnel + curl).
# Versioned under /api/v1/* so HTML routes & old /api/jobs/<id> stay stable.
# 设计: 完全异步 (submit 返 job_id, agent polling), 复用同一队列, 不引入 session.
# ====================================================================

@app.post("/api/v1/submit")
async def api_v1_submit(
    files: List[UploadFile] = File(...),
    device_id: int = Form(...),
    alias: str = Form(""),
):
    """Agent-friendly 提交接口. 跟 /upload 同样语义, 但返 JSON (job_id) 不重定向.

    Agent role (SERVICE_ROLE=agent) 下:
      - **每次只允许 1 个 .txt** (1 算子)
      - 强制 alias 非空 (用作 group key)
      - group_id = alias::op_name, version 自动递增
      - 返回 { job_id, group_id, version, ... }

    Human role 下: 不限文件数, 不算 group/version (兼容老行为).
    """
    if not files:
        raise HTTPException(400, "至少要上传 1 个 .txt")
    if device_id < 0 or device_id > 15:
        raise HTTPException(400, f"device_id 必须在 0-15 之间, 收到 {device_id}")

    # Agent 角色: 1 文件 + 强制 alias
    if SERVICE_ROLE == "agent":
        if len(files) != 1:
            raise HTTPException(
                400,
                f"Agent 服务每次提交只允许 1 个 .txt (1 算子, 1 个版本), 收到 {len(files)} 个文件. "
                "如需并行多版本探索, 多次调 /api/v1/submit, 同一 alias 同一算子的提交会自动 v0/v1/v2... 递增"
            )
        if not alias.strip():
            raise HTTPException(
                400,
                "Agent 服务必须指定 alias (作为 agent 标识 + group key 一部分). "
                "建议: alias 用 agent 自己的标识 (如 'my_agent' 或 'team_X-experiment')"
            )

    ops_seen: dict[str, str] = {}
    saved: list[tuple[str, bytes]] = []
    for f in files:
        name = (f.filename or "").strip()
        if not name.lower().endswith(".txt"):
            raise HTTPException(400, f"'{name}' 不是 .txt 文件")
        op_name = os.path.basename(name)[:-4]
        if not _OP_NAME_RE.match(op_name):
            raise HTTPException(400, f"算子名 '{op_name}' 不合法 (要 ^[a-z][a-z0-9_]*$)")
        if op_name in ops_seen:
            raise HTTPException(400, f"算子名 '{op_name}' 重复")
        ops_seen[op_name] = name
        content = await f.read()
        saved.append((op_name, content))

    formats: dict[str, str] = {}
    for op_name, content in saved:
        try:
            _, fmt = anti_hack.parse_txt(content.decode("utf-8", errors="replace"), f"<{op_name}.txt>")
        except ValueError as e:
            raise HTTPException(400, f"算子 '{op_name}' 的 .txt 解析失败: {e}")
        formats[op_name] = fmt
    distinct_fmts = set(formats.values())
    if len(distinct_fmts) > 1:
        raise HTTPException(400, f"混传了多种格式: {formats}")

    # 走 group/version 路径 (agent role) 还是普通 (human role)
    if SERVICE_ROLE == "agent":
        single_op = saved[0][0]
        job_id, group_id, version = db.new_job_with_group(
            ops_count=1, device_id=device_id, alias=alias, op_name=single_op,
        )
    else:
        job_id = db.new_job(ops_count=len(saved), device_id=device_id, alias=alias)
        group_id, version = "", 0

    job_dir = DATA_ROOT / "jobs" / job_id
    uploads = job_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    for op_name, content in saved:
        (uploads / f"{op_name}.txt").write_bytes(content)
    log.info(
        f"[{job_id}] (api {SERVICE_ROLE}) queued{(' (' + alias + ')') if alias else ''} — "
        f"{len(saved)} ops on NPU {device_id}"
        f"{f' [{group_id} v{version}]' if SERVICE_ROLE == 'agent' else ''}: "
        f"{sorted(ops_seen.keys())}"
    )
    resp = {
        "job_id": job_id,
        "status_url": f"/api/v1/jobs/{job_id}",
        "result_url": f"/api/v1/jobs/{job_id}/result",
        "report_url": f"/report/{job_id}",
        "ops": sorted(ops_seen.keys()),
        "device_id": device_id,
        "alias": alias,
    }
    if SERVICE_ROLE == "agent":
        resp["group_id"] = group_id
        resp["version"] = version
    return JSONResponse(resp, status_code=202)


@app.get("/api/v1/jobs/{job_id}")
def api_v1_job_status(job_id: str):
    """轮询用. 返当前 status / phase / 进度计数.

    Agent 用法: while True: r = curl /api/v1/jobs/<id>; if r.status in ('done', 'failed'): break.
    """
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return JSONResponse(job)


@app.get("/api/v1/help", response_class=HTMLResponse)
def api_v1_help():
    """Agent 自助文档. 返简明 markdown / 文本格式说明:
        - 这服务是干啥的, 当前角色 (human/agent)
        - 提交 / 轮询 / 取结果三步骤 + curl 示例
        - 响应字段说明
        - 常见错误 + 修法

    Agent skill 里只需一句: "先 GET /api/v1/help 学会用法, 然后按文档跑".
    更详细的 OpenAPI spec 在 /openapi.json.
    """
    role = SERVICE_ROLE
    is_agent = role == "agent"
    md = f"""# kernel evaluation — Agent Quick Start

服务角色: **{role}** ({'API only, 网页表单上传被禁' if is_agent else '人 + API 都接'})
完整 OpenAPI spec: GET /openapi.json (机器可读)
Swagger UI:        GET /docs (人浏览)

## 三步评测

### Step 1. 提交一个算子
POST /api/v1/submit  (multipart/form-data)
  - files:     单个 .txt (文件名 = 算子名, 例 `rms_norm.txt` → op=rms_norm)
{('  - alias:     **必填**, agent 标识 (例 "my_agent" / "team_X-exp")' if is_agent else '  - alias:     可选, 任务别名 (例 "team-A-round-3")')}
  - device_id: 0-15, NPU 卡号

curl -s -X POST {PUBLIC_BASE_URL}/api/v1/submit \\
    -F "files=@/path/to/rms_norm.txt" \\
    -F "device_id=3" \\
    -F "alias=my_agent"

响应 (HTTP 202):
{{
  "job_id":     "abc123def456",
  "status_url": "/api/v1/jobs/abc123def456",
  "result_url": "/api/v1/jobs/abc123def456/result",
  "report_url": "/report/abc123def456"{(',' + chr(10) + '  "group_id":   "my_agent::rms_norm"  // alias::op_name 自动算' + chr(10) + '  "version":    0                       // 同 group 第几次, 自增') if is_agent else ''}
}}

### Step 2. 轮询状态
GET /api/v1/jobs/<job_id>  →
{{
  "status":           "queued | running | done | failed",
  "phase":            "queued | anti_hack | compiling | collecting | done | failed",
  "anti_hack_pass":   N, "anti_hack_fail": N,
  "compile_done":     N, "compile_total":  N,
  ...
}}
(每 5-10 秒 poll, 直到 status in {{done, failed}})

### Step 3. 取结果
GET /api/v1/jobs/<job_id>/result  →
{{
  "job":    {{ ... 同 status ... }},
  "result": {{
    "ops": [{{
      "op":        "<算子名>",
      "backend":   "mkb | cann_bench",   // 决定 raw 字段 schema, 见下
      "verdict":   "passed | accuracy_fail | compile_fail | runtime_fail | timeout_fail | anti_hack_fail | eval_aborted",
      "summary":   "<一句话原因>",
      "case_pass": N,                    // 通过 case 数 (两种 backend 都有)
      "case_total": N,                   // 总 case 数
      "violations": [...],               // anti-hack 违规列表 (anti_hack_fail 时非空; cann-bench 路径不做 web 校验, 永远空)
      "log_url":   "<URL>",              // 两种 backend 语义不同, 见下
      "raw":       {{ ... 见下 }}
    }}],
    "summary": "X/Y ops passed",
    "backend": "mkb | cann_bench"
  }}
}}

#### raw 字段 — 按 backend 不同 schema

**backend = "mkb"** (AscendCKernelBench 评测器原始输出):
{{
  "compiled":         true|false,
  "correctness":      true|false,
  "performance":      {{mean, std, min, max, count}}|null,   // 单位 ms
  "compile_info":     "<C++ 编译错位, cpp:行号:列号: error ...>",
  "correctness_info": "<精度/timeout 原因>",
  "failure_stage":    "compile_error | runtime_error | precision_error | timeout | segfault | runner_crash | fatal_config | null",
  "duration_sec":     12.34,
  "log_path":         "op_logs/<op>.log"
}}

**backend = "cann_bench"** (cann-bench OperatorReport 透传):
{{
  "rel_path":                "level1/sigmoid",        // 末段 = op 名 (snake_case)
  "operator":                "Sigmoid",                // PascalCase, proto.yaml 的 name
  "total_cases":             N,
  "passed_cases":            N,
  "failed_cases":            N,
  "pass_rate":               0.7,                      // passed/total
  "avg_speedup":             0.14,                     // 相对 baseline 平均加速比
  "score":                   53.10,                    // 综合得分 (0-100), w_c·δ_pass + w_f·acc + w_p·perf
  "cases": [{{
    "case_id":     "level1/sigmoid_1",
    "status":      "success | failed",                 // (无 skipped, cann-bench 当前只发这俩)
    "elapsed_us":  24.6,                                // candidate kernel 实测耗时
    "error_msg":   "<失败原因, success 时 null>",
    "accuracy":    {{...}},                             // 精度对比详情, success 时也有
    "perf":        {{elapsed_us, speedup, perf_score, ...}},
    "baseline_perf_us": ...,
    "t_hw_us":     ...,                                 // 硬件理论下界
    ...
  }}],
  "compilation_error":         "<编译错, 编译挂时才有>",
  "subprocess_failure_reason": "<子进程崩, 极少出现>"
}}

⚠️ 解析时**先看 `backend` 字段**再决定读 raw 哪些字段, 否则 KeyError.

#### log_url 字段 — 按 backend 不同语义

- **backend = "mkb"**: `log_url` = `/api/v1/jobs/<id>/logs/<op>`, 返回**单算子**详细日志
  (msopgen / build.sh / Deploy / pybind 各阶段 + CANN runtime 错误栈)
- **backend = "cann_bench"**: `log_url` = `/download/<id>/eval_stdout.log`, 返回
  **整 job 完整 subprocess 输出** (cann-bench 不按算子拆日志; 这里包含 build.sh
  全过程 + cann-bench cli 评测过程 + 每个 case 的 PASS/FAIL 行)
- 部分 verdict (anti_hack_fail / parse error) 没产物, `log_url` 不出现

### Step 4. (可选) 拉单算子详细日志
GET /api/v1/jobs/<job_id>/logs/<op>  →  text/plain
内容: 该算子的 [BEGIN]/[END] 段内子进程合并输出, 含
  - msopgen / build.sh / Deploy / pybind 各阶段 [ts] [INFO]/[ERROR] 行
  - torch_npu warning, CANN 运行时错误栈 (合并自 stderr)
失败诊断时直接喂给 LLM 分析。同一 alias 多次提交 (group_id::op 相同)
得到不同 job_id, 每个 job_id 各自独立的 log URL — 可横向对比多版本。

## 算子 .txt 格式

支持两种, **服务自动识别**, agent 选其一即可:

- **MultiKernelBench / AscendCKernelBench** (6 字符串):
  顶层赋值 6 个变量: project_json_src, host_tiling_src, host_operator_src,
  kernel_src, python_bind_src, model_src

- **CANN-Bench** (4 字符串):
  顶层赋值 4 个变量: kernel_src, launch_h_src, plugin_src, cmake_src

(算子名规则: `^[a-z][a-z0-9_]*$`)

## 多轮迭代

agent 每轮:
1. 生成 .txt v_N
2. POST /api/v1/submit (用同 alias + 同 op 文件)
3. 轮询 → 拿 result
4. 解析 violations / raw.compile_info / correctness_info → 喂下一轮 prompt
5. 生成 v_{{N+1}} → 重复
{('每轮共享 group_id (= alias::op_name), version 自增 (v0/v1/v2/...). /jobs 历史按版本展开.' if is_agent else '')}

## 上板 Debug (旁路, 不计分)

拿到 fail verdict 后, 可触发真实上板诊断拿"病因"。debug **不计 version、不进实验聚合**。

POST /api/v1/debug  (multipart/form-data)
  - mode:      plog (卡死/挂起) | coredump (崩溃) | run (原样跑抓 stdout, 配合 PRINTF/DumpTensor) | memcheck (内存检测, 开发中)
  - device_id: 0-15
  - job_id:    复用某个已评测 job 的源码 (推荐, 不用重传); 该 job 多算子时再加 op=<算子名>
  - 或 files:  独立上传 1 个 <op>.txt

curl -s -X POST {PUBLIC_BASE_URL}/api/v1/debug \\
    -F "mode=plog" -F "device_id=3" -F "job_id=<失败的job_id>"
→ 202 {{ "debug_id": "...", "status_url": "...", "result_url": "..." }}

轮询 GET /api/v1/debug/<debug_id> 到 status=done, 再 GET /api/v1/debug/<debug_id>/result:
{{
  "result": {{
    "mode": "plog", "verdict": "hang|crash|memory_error|clean|inconclusive",
    "summary": "<一句话病因>",
    "findings": [{{ "type": "Buffer死锁", "kind": "deadlock", "hint": "检查 EnQue/DeQue 配对", "evidence": [...] }}],
    "raw_log_url": "/download/<debug_id>/debug/<raw>.log"
  }}
}}

verdict → 选 mode: timeout_fail→plog; runtime_fail/崩溃→coredump; accuracy_fail→run(插 DumpTensor 看数值)/memcheck。

## 常见错误

- 400 "算子名不合法":     文件名要 ^[a-z][a-z0-9_]*$
- 400 "解析失败":         .txt exec 时报错, 检查 6/4 字符串顶层赋值
- 400 "混传了多种格式":   一次提交只能全 mkb 或全 cann-bench
{('- 400 "Agent 服务每次提交只允许 1 个 .txt": 多文件改成多次 POST' + chr(10) + '- 400 "Agent 服务必须指定 alias":         alias 字段必填' if is_agent else '')}
- 425 "job not finished":  GET result 时 status 还没 done, 继续 poll

## 帮助

- 历史 + 报告 (浏览器调试): {PUBLIC_BASE_URL}/jobs
- OpenAPI spec:               {PUBLIC_BASE_URL}/openapi.json
- Swagger UI:                 {PUBLIC_BASE_URL}/docs
"""
    return HTMLResponse(content=md, media_type="text/plain; charset=utf-8")


# 校验单算子名 (用于 /api/v1/jobs/{job_id}/logs/{op} 的路径段)
# MKB / cann-bench 双方约定算子名都满足 ^[a-z][a-z0-9_]*$
import re as _re
_OP_NAME_RE = _re.compile(r"^[a-z][a-z0-9_]*$")


@app.get("/api/v1/jobs/{job_id}/result")
def api_v1_job_result(job_id: str):
    """status=done 后取完整 result.json (含每个 op verdict + violations + raw + 编译错位
    + log_url 指向 per-op 详细日志).

    status 还没 done 时返 425 Too Early; 不存在返 404.
    """
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    if job.get("status") not in ("done", "failed"):
        raise HTTPException(425, f"job not finished, current status={job.get('status')}, phase={job.get('phase')}")
    job_dir = DATA_ROOT / "jobs" / job_id
    result = report_render.load_result_json(job_dir)
    if not result:
        raise HTTPException(404, "result.json not found (worker may have crashed)")
    # 给每个 op 注入 log_url. 两种 backend 语义不同, 用显式 backend 守护
    # 避免两边状态串味:
    #   mkb: raw.log_path 指向 op_logs/<op>.log (per-op 详细日志), URL 走
    #        /api/v1/jobs/<id>/logs/<op>
    #   cann_bench: 不写 op_logs, 但有完整 subprocess 输出 eval_stdout.log,
    #        URL 走通用 /download/<id>/eval_stdout.log 端点
    #   anti_hack_fail / 其它没产物的 verdict 不注入 log_url
    eval_stdout = job_dir / "eval_stdout.log"
    has_eval_stdout = eval_stdout.is_file()
    for op in (result.get("ops") or []):
        raw = op.get("raw") or {}
        backend = op.get("backend") or ""
        if backend == "mkb" and raw.get("log_path") and _OP_NAME_RE.match(op.get("op", "")):
            op["log_url"] = f"/api/v1/jobs/{job_id}/logs/{op['op']}"
        elif backend == "cann_bench" and has_eval_stdout:
            op["log_url"] = f"/download/{job_id}/eval_stdout.log"
    return JSONResponse({"job": job, "result": result})


@app.get("/api/v1/jobs/{job_id}/logs/{op}")
def api_v1_op_log(job_id: str, op: str):
    """获取单算子的详细日志 (text/plain, 含 Begin build/Deploy/Pybind 输出 +
    CANN 运行时错误栈). 通过同 group 不同 job_id 可以对比同算子多个 LLM
    实现的日志, 见 /api/v1/help。
    """
    if not _OP_NAME_RE.match(op):
        raise HTTPException(400, "invalid op name")
    target = DATA_ROOT / "jobs" / job_id / "op_logs" / f"{op}.log"
    if not target.is_file():
        raise HTTPException(404, f"log not found for op '{op}' in job '{job_id}'")
    return FileResponse(str(target), media_type="text/plain")


@app.post("/api/v1/debug")
async def api_v1_debug(
    mode: str = Form(...),
    device_id: int = Form(...),
    job_id: str = Form(""),
    op: str = Form(""),
    alias: str = Form(""),
    files: List[UploadFile] = File(default=[]),
):
    """触发上板 debug (旁路评分). 给 cc 多轮 agent 拿到 fail verdict 后调。

    两种输入二选一:
      - job_id: 复用某个已评测 job 的源码 (推荐, 闭环, 不用重传)
      - files:  独立上传 1 个 <op>.txt
    mode ∈ {plog, coredump, memcheck, run}. 异步: 返 202 {debug_id}, 之后轮询。
    旁路: kind='debug', 不计 version、不进 experiment 聚合。
    """
    if mode not in debug_runner.VALID_MODES:
        raise HTTPException(400, f"mode 必须是 {debug_runner.VALID_MODES} 之一, 收到 '{mode}'")
    if device_id < 0 or device_id > 15:
        raise HTTPException(400, f"device_id 必须在 0-15 之间, 收到 {device_id}")

    # 取源码: job_id 复用 或 files 上传 → (op_name, content_bytes)
    op_name = ""
    content: bytes = b""
    debug_of = ""
    if job_id:
        src_job = db.get_job(job_id)
        if src_job is None:
            raise HTTPException(404, f"复用的 job '{job_id}' 不存在")
        up = DATA_ROOT / "jobs" / job_id / "uploads"
        txts = sorted(up.glob("*.txt")) if up.is_dir() else []
        if not txts:
            raise HTTPException(400, f"job '{job_id}' 没有可复用的源码 (.txt)")
        if op:
            pick = [t for t in txts if t.stem == op]
            if not pick:
                raise HTTPException(400, f"job '{job_id}' 里没有算子 '{op}', 有: {[t.stem for t in txts]}")
            chosen = pick[0]
        elif len(txts) == 1:
            chosen = txts[0]
        else:
            raise HTTPException(400, f"job '{job_id}' 有多个算子 {[t.stem for t in txts]}, 请用 op= 指定一个")
        op_name = chosen.stem
        content = chosen.read_bytes()
        debug_of = job_id
        if not alias:
            alias = src_job.get("alias") or ""
    elif files:
        if len(files) != 1:
            raise HTTPException(400, f"debug 每次只针对 1 个算子, 收到 {len(files)} 个文件")
        f = files[0]
        name = (f.filename or "").strip()
        if not name.lower().endswith(".txt"):
            raise HTTPException(400, f"'{name}' 不是 .txt")
        op_name = os.path.basename(name)[:-4]
        if not _OP_NAME_RE.match(op_name):
            raise HTTPException(400, f"算子名 '{op_name}' 不合法 (要 ^[a-z][a-z0-9_]*$)")
        content = await f.read()
    else:
        raise HTTPException(400, "必须提供 job_id (复用源码) 或 files (上传 1 个 .txt) 之一")

    # 解析校验 (脏源码直接拒, 不浪费上板)
    try:
        anti_hack.parse_txt(content.decode("utf-8", errors="replace"), f"<{op_name}.txt>")
    except ValueError as e:
        raise HTTPException(400, f"算子 '{op_name}' 源码解析失败: {e}")

    debug_id = db.new_debug_job(device_id=device_id, alias=alias, op_name=op_name,
                                debug_mode=mode, debug_of=debug_of)
    uploads = DATA_ROOT / "jobs" / debug_id / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    (uploads / f"{op_name}.txt").write_bytes(content)
    log.info(f"[{debug_id}] (debug {mode}) queued op={op_name} on NPU {device_id}"
             f"{f' (reuse {debug_of})' if debug_of else ''}")
    return JSONResponse({
        "debug_id": debug_id,
        "status_url": f"/api/v1/debug/{debug_id}",
        "result_url": f"/api/v1/debug/{debug_id}/result",
        "mode": mode,
        "op": op_name,
        "device_id": device_id,
        "debug_of": debug_of,
    }, status_code=202)


@app.get("/api/v1/debug/{debug_id}")
def api_v1_debug_status(debug_id: str):
    """轮询 debug job 状态 (status/phase)。"""
    job = db.get_job(debug_id)
    if job is None:
        raise HTTPException(404, "debug job not found")
    return JSONResponse(job)


@app.get("/api/v1/debug/{debug_id}/result")
def api_v1_debug_result(debug_id: str):
    """取 debug 结构化结果 (debug_result.json)。未跑完返 409。"""
    job = db.get_job(debug_id)
    if job is None:
        raise HTTPException(404, "debug job not found")
    result_path = DATA_ROOT / "jobs" / debug_id / "debug_result.json"
    if not result_path.is_file():
        raise HTTPException(409, f"debug 尚未完成 (status={job.get('status')}, phase={job.get('phase')})")
    try:
        result = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise HTTPException(500, f"debug_result.json 读取失败: {e}")
    return JSONResponse({"job": job, "result": result})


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
