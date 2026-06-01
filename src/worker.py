"""Background worker: pop queued jobs from sqlite, run eval, persist report.

并发模型 (CANN_EVAL_DEVICE_POOL 控制):
  - 多 worker 模式 (CANN_EVAL_DEVICE_POOL 非空, 如 human="0,..,7" / agent="8,..,15"):
    起 N 路 worker 线程 (N = CANN_EVAL_WORKERS, 0/未设 => 卡池大小, 上限 16)。
    每个 job 跑在它**提交的 device_id** 上 (由 cpk-gen 显式指定卡); device_id 不在本
    服务卡池(白名单)内则夹回池内, 防越界占别的服务的卡。每张物理卡一把锁
    (_CARD_LOCKS), 保证同一张卡同时最多一个 eval —— 防两个 profiling 互相污染性能。
    每个 job 的工作区/安装目录/报告目录 per-job 隔离 (eval_runner.prepare_job_workspace_cb
    + cann-bench CANN_BENCH_INSTALL_PREFIX), 故同容器多路并发互不踩。
  - 单 worker 模式 (卡池为空, 向后兼容): 一个 worker 串行处理, device 取 job 自带。
  pop_queued() 用 BEGIN IMMEDIATE 原子领取, 多线程不会抢到同一个 job。

L2 归因分析: 评测完后可选触发 analyse_op_error.py (AI) + 写 analysis_records
表给 /analysis 页统计. 由 env 开关:
  CANN_EVAL_ANALYSIS_ENABLED  默认 true   总开关 (写 db 记录, 永远跑)
  CANN_EVAL_ANALYSIS_USE_AI   默认 true   是否真调 LLM (失败自动降级规则化)
  CANN_EVAL_ANALYSIS_TIMEOUT  默认 240    AI 子进程超时秒
  CANN_EVAL_ANALYSIS_MAX_AI_OPS  默认 10  一次最多对几个 op 调 AI 防爆 token
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Optional, Tuple

from . import db
from . import debug_runner
from . import eval_runner
from . import report_render

DATA_ROOT = Path(os.environ.get("CANN_EVAL_DATA", "/app/data"))
POLL_INTERVAL_SEC = float(os.environ.get("CANN_EVAL_POLL_SEC", "2"))
JOB_TIMEOUT_SEC = int(os.environ.get("CANN_EVAL_TIMEOUT_SEC", "1800"))

# 本服务允许的卡 (白名单 + 越界夹回的目标): 非空 => 多 worker 模式。空 => 单 worker 兼容。
DEVICE_POOL = [int(x) for x in os.environ.get("CANN_EVAL_DEVICE_POOL", "").replace(" ", "").split(",") if x.strip()]
# worker 数: 0/未设 => 等于卡池大小; 硬上限 16。
N_WORKERS_REQ = int(os.environ.get("CANN_EVAL_WORKERS", "0"))
WORKERS_HARD_CAP = 16

# 每张物理卡一把锁: 同卡同时最多一个 eval (防两个 profiling 互相污染性能)。
_CARD_LOCKS = {card: threading.Lock() for card in DEVICE_POOL}
# device_id 越界时轮转夹回池内用的计数器
_clamp_lock = threading.Lock()
_clamp_idx = 0

# L2 归因分析配置
ANALYSIS_ENABLED = os.environ.get("CANN_EVAL_ANALYSIS_ENABLED", "true").lower() in ("true", "1", "yes")
ANALYSIS_USE_AI = os.environ.get("CANN_EVAL_ANALYSIS_USE_AI", "true").lower() in ("true", "1", "yes")
ANALYSIS_TIMEOUT = int(os.environ.get("CANN_EVAL_ANALYSIS_TIMEOUT", "240"))
ANALYSIS_MAX_AI_OPS = int(os.environ.get("CANN_EVAL_ANALYSIS_MAX_AI_OPS", "10"))

log = logging.getLogger("cann_eval_web.worker")


# verdict → bucket 字符串映射 (analysis_records.bucket 字段, /analysis 页面分组用)
_BUCKET_MAP = {
    "passed":          "OK",
    "compile_fail":    "COMPILE_FAIL",
    "accuracy_fail":   "CORR_MISMATCH",
    "runtime_fail":    "CORR_RUNTIME",
    "timeout_fail":    "CORR_TIMEOUT",
    "eval_aborted":    "EVAL_ABORTED",
    "build_aborted":   "BUILD_ABORTED",
    "anti_hack_fail":  "ANTI_HACK_FAIL",
    "unknown":         "UNKNOWN",
}


def _convert_result_for_analysis(result: dict) -> dict:
    """把 v8 result.json 的 ops[] 转成 analyse_op_error 期望的 {op: {...}} 字典."""
    out = {}
    for op_item in result.get("ops") or []:
        op_name = op_item.get("op", "")
        raw = op_item.get("raw") or {}
        out[op_name] = {
            "compiled":          raw.get("compiled"),
            "correctness":       raw.get("correctness"),
            "performance":       raw.get("performance"),
            "compile_info":      raw.get("compile_info") or "",
            "correctness_info":  raw.get("correctness_info") or "",
            "hardware":          raw.get("hardware"),
        }
    return out


def _run_analysis(job_dir: Path, result: dict) -> Tuple[Optional[Path], Optional[Path], str]:
    """触发 analyse_op_error.py, 生成 md/html. AI 失败自动降级 --no-ai.

    Returns:
        (md_path, html_path, status_msg)
    """
    if not ANALYSIS_ENABLED:
        return None, None, "归因分析未启用"

    analysis_input = _convert_result_for_analysis(result)
    if not analysis_input:
        return None, None, "无算子数据"

    in_json = job_dir / "analysis_input.json"
    in_json.write_text(json.dumps(analysis_input, indent=2, ensure_ascii=False, default=str))

    script = Path(__file__).parent / "analyse_op_error.py"
    if not script.is_file():
        return None, None, f"分析脚本不存在: {script}"

    # ---- 第一轮: 尝试 AI 分析 ----
    ai_ok = False
    ai_err = ""
    if ANALYSIS_USE_AI:
        cmd = ["python3", str(script), str(in_json),
               "--ai-timeout", str(ANALYSIS_TIMEOUT),
               "--out-dir", str(job_dir)]
        if ANALYSIS_MAX_AI_OPS > 0:
            cmd += ["--max-ai-ops", str(ANALYSIS_MAX_AI_OPS)]
        log.info(f"[{job_dir.name}] L2 AI 归因: {' '.join(cmd)}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=ANALYSIS_TIMEOUT + 30)
            if proc.returncode == 0:
                ai_ok = True
                status = "AI 归因完成"
            else:
                lo = proc.stderr.lower()
                if any(k in lo for k in ("clinotfounderror", "modulenotfounderror", "no module named", "connection")):
                    ai_err = "Claude SDK 未连通"
                else:
                    ai_err = f"AI 失败 exit={proc.returncode}"
                log.warning(f"[{job_dir.name}] {ai_err}, 降级 --no-ai: {proc.stderr[:200]}")
        except subprocess.TimeoutExpired:
            ai_err = "AI 超时"
        except Exception as e:
            ai_err = f"AI 异常 {type(e).__name__}"

    # ---- 第二轮: --no-ai 兜底 ----
    if not ai_ok:
        cmd = ["python3", str(script), str(in_json), "--no-ai", "--out-dir", str(job_dir)]
        log.info(f"[{job_dir.name}] L2 规则化归因: {' '.join(cmd)}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                return None, None, f"规则化分析失败: {proc.stderr[:200]}"
            status = f"规则化分析完成 ({ai_err})" if ai_err else "规则化分析完成 (--no-ai)"
        except subprocess.TimeoutExpired:
            return None, None, "规则化分析超时"
        except Exception as e:
            return None, None, f"规则化分析异常 {type(e).__name__}"

    # ---- 重命名产物 + 清临时输入 ----
    md = job_dir / "analysis_input.report.md"
    html = job_dir / "analysis_input.report.html"
    if md.is_file() and html.is_file():
        final_md = job_dir / "analysis.report.md"
        final_html = job_dir / "analysis.report.html"
        md.rename(final_md)
        html.rename(final_html)
        in_json.unlink(missing_ok=True)
        return final_md, final_html, status
    return None, None, f"报告未生成 (md={md.is_file()}, html={html.is_file()})"


def _save_analysis_to_db(job_id: str, result: dict, ai_reports_exist: bool) -> None:
    """逐 op 把 verdict / root_cause / first_error / AI 标记写到 analysis_records."""
    for op_item in result.get("ops") or []:
        op_name = op_item.get("op", "")
        verdict = op_item.get("verdict", "unknown")
        summary = op_item.get("summary", "")
        raw = op_item.get("raw") or {}
        bucket = _BUCKET_MAP.get(verdict, "UNKNOWN")
        # AI 实际跑 = compile_fail 且报告生成 (analyse_op_error 只对 compile_fail 调 AI)
        ai_called = (verdict == "compile_fail") and ai_reports_exist
        try:
            db.save_analysis_record(
                job_id=job_id,
                op_name=op_name,
                bucket=bucket,
                short_note=(summary or "")[:200],
                ai_called=ai_called,
                ai_cost_usd=0.0,
                ai_duration_s=raw.get("duration_sec") or 0.0,
                hardware=raw.get("hardware"),
                root_cause=op_item.get("root_cause") or "",
                first_error=op_item.get("first_error") or "",
            )
        except Exception as e:
            log.error(f"[{job_id}] save_analysis_record({op_name}) failed: {e}")


def _process_job(job: dict, device_id: int) -> None:
    job_id = job["id"]
    job_dir = DATA_ROOT / "jobs" / job_id
    log.info(f"[{job_id}] starting eval on NPU card {device_id}")

    uploads_dir = job_dir / "uploads"
    if not uploads_dir.is_dir() or not list(uploads_dir.glob("*.txt")):
        msg = "no .txt files in uploads/ dir"
        log.error(f"[{job_id}] {msg}")
        db.update_status(job_id, "failed", msg)
        return

    try:
        result = eval_runner.evaluate_submission(
            job_id=job_id,
            device_id=device_id,  # 由 worker 分配 (卡池模式=该 worker 独占的卡; 单 worker=job 自带)
            case_id=None,  # cann-bench: 跑所有 case; MKB 路径不看这字段
            timeout=JOB_TIMEOUT_SEC,
        )

        # L2 归因分析 (可选): 生成 md/html, 写 analysis_records
        md, html, status = _run_analysis(job_dir, result)
        result["_analysis_status"] = status

        report_render.save_result_json(job_dir, result)
        # 永远写 analysis_records (即使 AI 没跑, bucket+root_cause 由 L1 已经填好)
        ai_reports_exist = (md is not None and md.is_file())
        _save_analysis_to_db(job_id, result, ai_reports_exist)

        # pack 全套. analyse_op_error 的 md/html 跟其它产物一起进 artifacts.tar.gz
        eval_runner.pack_artifacts(job_dir)
        db.update_progress(job_id, phase="done")
        db.update_status(job_id, "done", result.get("summary", ""))
        log.info(f"[{job_id}] done — {result.get('summary', '(no summary)')} [{status}]")
    except Exception as e:
        tb = traceback.format_exc()
        log.error(f"[{job_id}] worker exception: {e}\n{tb}")
        report_render.save_result_json(job_dir, {
            "ops": [],
            "summary": f"worker error: {type(e).__name__}",
            "eval": {"exit_code": -1, "stdout": "", "stderr": tb, "timed_out": False},
            "_worker_exception": str(e),
        })
        db.update_progress(job_id, phase="failed")
        db.update_status(job_id, "failed", f"worker exception: {type(e).__name__}")


def _resolve_device(job: dict) -> int:
    """决定 job 跑哪张卡: 优先用提交的 device_id (cpk-gen 显式指定); 若不在本服务
    白名单 DEVICE_POOL 内, 轮转夹回池内, 防越界占别的服务的卡。卡池为空则原样返回。"""
    dev = int(job.get("device_id") or 0)
    if not DEVICE_POOL or dev in DEVICE_POOL:
        return dev
    global _clamp_idx
    with _clamp_lock:
        chosen = DEVICE_POOL[_clamp_idx % len(DEVICE_POOL)]
        _clamp_idx += 1
    log.warning("job %s device_id=%d 不在本服务卡池 %s, 夹到 card %d",
                job.get("id"), dev, DEVICE_POOL, chosen)
    return chosen


def _worker_loop(worker_idx: int) -> None:
    """单个 worker: 循环领 job → 解析卡 → 持该卡锁跑 eval。

    卡锁保证同一张物理卡同时最多一个 eval (防两个 profiling 互相污染性能);
    正常 cpk-gen 一卡一在途时不会真等锁, 它只是安全网。
    """
    tag = f"worker[{worker_idx}]"
    log.info("%s started", tag)
    while True:
        try:
            job = db.pop_queued()
        except Exception as e:
            log.error("%s pop_queued error: %s", tag, e)
            time.sleep(POLL_INTERVAL_SEC)
            continue
        if job is None:
            time.sleep(POLL_INTERVAL_SEC)
            continue
        dev = _resolve_device(job)
        lock = _CARD_LOCKS.get(dev)
        # 按 kind 分发: eval → eval_runner, debug → debug_runner。共用卡池/卡锁,
        # 同卡同时最多一个上板任务 (debug 跑会挂的代码, 卡锁尤其重要)。
        runner = (debug_runner.process_debug_job if job.get("kind") == "debug"
                  else _process_job)
        try:
            if lock is not None:
                with lock:
                    runner(job, device_id=dev)
            else:
                runner(job, device_id=dev)
        except Exception:
            # runner 内部已兜底写 failed; 这里只防线程意外退出
            log.error("%s job runner crashed:\n%s", tag, traceback.format_exc())


def _recover_orphan_jobs() -> int:
    """启动自检: 清理上次进程遗留的孤儿 running job。

    本服务的 worker 全部跑在 web 进程内的线程里。run_forever() 起 worker 之前的
    这一刻, 还没有任何 worker 在领/跑 job, 所以 DB 里任何 status='running' 都必然
    是上一个进程崩溃 / 被 kill (如 inotify EMFILE、OOM) 时遗留、永远不会被回写的
    孤儿任务 —— 前端会对它一直轮询转圈。此时直接标 failed 是安全的, 不会误杀在途
    任务。queued 的不动 (正常会被 worker 领取)。

    Returns: 清理掉的孤儿数。
    """
    import sqlite3
    try:
        conn = sqlite3.connect(db.DB_PATH, timeout=10)
        try:
            ids = [r[0] for r in conn.execute(
                "SELECT id FROM jobs WHERE status='running'")]
        finally:
            conn.close()
    except Exception as e:
        log.error("启动自检: 读取 running job 失败: %s", e)
        return 0

    for jid in ids:
        try:
            db.update_progress(jid, phase="failed")
            db.update_status(
                jid, "failed",
                "孤儿任务: 服务重启时检测到上次未完成的在途评测 (启动自检自动清理)")
        except Exception as e:
            log.error("启动自检: 回写 %s 失败: %s", jid, e)

    if ids:
        log.warning("启动自检: 清理 %d 个孤儿 running job: %s", len(ids), ", ".join(ids))
    else:
        log.info("启动自检: 无遗留孤儿 running job")
    return len(ids)


def run_forever() -> None:
    """启动 worker 池 (多 worker 模式) 或单 worker (兼容模式)。"""
    logging.basicConfig(
        level=os.environ.get("CANN_EVAL_LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 启动自检: 清理上次进程崩溃遗留的孤儿 running job (此刻还没 worker 在跑, 安全)
    _recover_orphan_jobs()

    if not DEVICE_POOL:
        # 兼容模式: 单 worker, device 取 job 自带
        log.info("single worker (no device pool); poll %.1fs, job timeout %ds, L2 analysis=%s use_ai=%s",
                 POLL_INTERVAL_SEC, JOB_TIMEOUT_SEC, ANALYSIS_ENABLED, ANALYSIS_USE_AI)
        _worker_loop(0)
        return

    # 多 worker 模式: N = 请求数 (0 => 卡池大小), 硬上限 16
    n = N_WORKERS_REQ if N_WORKERS_REQ > 0 else len(DEVICE_POOL)
    if n > WORKERS_HARD_CAP:
        log.warning("CANN_EVAL_WORKERS=%d > 硬上限 %d, 收敛到 %d", N_WORKERS_REQ, WORKERS_HARD_CAP, WORKERS_HARD_CAP)
        n = WORKERS_HARD_CAP
    log.info("worker pool: %d 路并发, 允许卡池=%s; poll %.1fs, job timeout %ds, L2 analysis=%s use_ai=%s",
             n, DEVICE_POOL, POLL_INTERVAL_SEC, JOB_TIMEOUT_SEC, ANALYSIS_ENABLED, ANALYSIS_USE_AI)
    threads = []
    for i in range(n):
        t = threading.Thread(target=_worker_loop, args=(i,),
                             daemon=True, name=f"eval-worker-{i}")
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


if __name__ == "__main__":
    run_forever()
