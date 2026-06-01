"""Debug runner — 上板诊断 (旁路评分).

给 cc 多轮 agent 在拿到 fail verdict 后调用, 对它**自己提交的 kernel** 做真实上板
诊断, 返回结构化"病因"。和 eval 共用 worker 池 + 卡池 + per-job 工作区隔离, 但走
这条独立链路, 不计分、不进 experiment 聚合 (见 db.new_debug_job)。

mode (对应 cannbot-skills ascendc-crash-debug 的 crash_workflow.md):
  - plog     : 卡死/挂起 — SLOG 打屏跑 + 硬 timeout, 解析超时/死锁标志
  - coredump : 崩溃 — ulimit -c unlimited 跑, 崩了 gdb 抓 backtrace
  - run      : 原样跑抓全 stdout (给模型自己插 PRINTF/DumpTensor 看数值)
  - memcheck : 内存错误 — Phase 2 (注入 sanitizer 重编译 + mssanitizer), 当前返 inconclusive

复用资料 parse_plog.py: 若 env CANN_DEBUG_PARSE_PLOG 指向 cannbot 的脚本则调它拿原始
报告 (只读借鉴, 不改原仓); 同时本模块自带轻量分类兜底。

Phase 1 仅支持 cann_bench 格式 (MKB 返 inconclusive note)。
"""
from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import anti_hack, db
from .eval_runner import (
    CANN_BENCH_REPO,
    CANN_SET_ENV,
    DATA_ROOT,
    assemble_cb,
    prepare_job_workspace_cb,
)

log = logging.getLogger("cann_eval_web.debug_runner")

VALID_MODES = ("plog", "coredump", "memcheck", "run")

# cannbot ascendc-crash-debug 的 parse_plog.py 路径 (部署时挂进来, 只读)。空则用内置分类。
PARSE_PLOG = os.environ.get("CANN_DEBUG_PARSE_PLOG", "")

# ---------------- 输出分类 (与 parse_plog.py 的事件分类对齐) ---------------- #

# 只匹配"真·失败事件"信号, 不匹配配置行 (如 "(timeout 240s)") 或正常 API 名
# (如 EnQue/DeQue/AllocTensor —— 它们在正常 kernel 日志里到处都是, 不能当死锁证据)。
_EVENT_PATTERNS = [
    ("信号崩溃", "crash", "error",
     re.compile(r"SIGSEGV|SIGABRT|segmentation fault|segment fault|core dumped|"
                r"\bAborted\b|killed by signal|\bFatal error\b", re.I)),
    ("硬件异常(aic error)", "aic_error", "error",
     re.compile(r"\b507035\b|aic\s*error|vector core exception|aicore.*exception", re.I)),
    ("内存/死锁", "deadlock", "error",
     re.compile(r"dead\s?lock|illegal (read|write)|out of bound|buffer overflow|use after free", re.I)),
    ("超时挂起", "hang", "error",
     re.compile(r"timed out|TIMEOUT after|no response|\bhang(s|ing|ung)?\b|(wait|execute)\s+timeout", re.I)),
]

# 针对挂起/精度的具体 hint (按 crash_workflow.md 的症状-原因表)
_HINTS = [
    (re.compile(r"alloctensor|freetensor", re.I), "Buffer 未释放? 检查循环内 AllocTensor/FreeTensor 配对"),
    (re.compile(r"enque|deque", re.I), "队列死锁? 检查 EnQue/DeQue 配对"),
    (re.compile(r"datacopy|data copy", re.I), "DataCopy 长度/对齐? 检查 size 与 32B 对齐"),
    (re.compile(r"507035|aic error", re.I), "AIC error 常由 GM/UB 越界或非对齐访问触发"),
]


def _classify_output(text: str, max_evidence: int = 3) -> List[dict]:
    """对捕获到的运行输出做事件分类, 返回 findings 列表。"""
    if not text:
        return []
    findings: Dict[str, dict] = {}
    for line in text.splitlines():
        for label, ftype, sev, pat in _EVENT_PATTERNS:
            if pat.search(line):
                f = findings.setdefault(ftype, {
                    "type": label, "kind": ftype, "severity": sev,
                    "hint": "", "evidence": [],
                })
                if len(f["evidence"]) < max_evidence:
                    f["evidence"].append(line.strip()[:200])
    # 补 hint
    for f in findings.values():
        joined = " ".join(f["evidence"])
        for pat, hint in _HINTS:
            if pat.search(joined) and not f["hint"]:
                f["hint"] = hint
    return list(findings.values())


def _call_parse_plog(plog_file: Path) -> str:
    """若配了 cannbot parse_plog.py 就调它拿原始报告, 否则返空串。"""
    if not PARSE_PLOG or not Path(PARSE_PLOG).is_file() or not plog_file.is_file():
        return ""
    try:
        proc = subprocess.run(
            ["python3", PARSE_PLOG, str(plog_file)],
            capture_output=True, text=True, timeout=60,
        )
        return proc.stdout
    except Exception as e:  # noqa: BLE001 — 解析脚本异常不该 break 调试
        return f"(parse_plog.py 调用失败: {type(e).__name__}: {e})"


# ---------------- 上板执行 (进程组强杀, 防挂死占卡) ---------------- #

def _run_cmd(cmd_str: str, timeout: int, extra_env: Optional[dict] = None) -> Dict:
    """bash -c 跑一条命令, 用新会话 (setsid) 起, 超时整组 SIGKILL。

    debug 跑的就是会挂的代码, 必须保证超时后被测进程链被整组杀掉, 否则泄漏进程占着卡。
    返回 {exit_code, output, timed_out}。output = stdout+stderr 合并。
    """
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        ["bash", "-c", cmd_str],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return {"exit_code": proc.returncode, "output": out or "", "timed_out": False}
    except subprocess.TimeoutExpired:
        # 整组杀: 先 TERM 给清理机会, 再 KILL
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            time.sleep(2)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out = ""
        return {"exit_code": -1, "output": (out or "") + f"\n[TIMEOUT after {timeout}s — 进程组已强杀]",
                "timed_out": True}


def _eval_cmd(workspace: Path, reports_dir: Path, install_prefix: Path, device_id: int) -> str:
    """复用 eval 的 run_evaluation.sh 上板入口 (debug 一律 --no-perf, 更快)。"""
    return (
        f"source {CANN_SET_ENV} && "
        f"export CANN_BENCH_INSTALL_PREFIX={install_prefix} && "
        f"cd {CANN_BENCH_REPO} && "
        f"bash scripts/run_evaluation.sh "
        f"--source-dir {workspace} --reports-dir {reports_dir} "
        f"--no-perf --device-id {device_id}"
    )


# ---------------- mode handlers ---------------- #

def _debug_plog(base_cmd: str, dbg_dir: Path, timeout: int) -> Dict:
    """卡死/挂起: SLOG 打屏 + 硬 timeout, 解析超时/死锁标志。"""
    res = _run_cmd(base_cmd, timeout, extra_env={
        "ASCEND_SLOG_PRINT_TO_STDOUT": "1",
        "ASCEND_GLOBAL_LOG_LEVEL": "3",
    })
    cap = dbg_dir / "plog_capture.log"
    cap.write_text(res["output"], errors="replace")
    findings = _classify_output(res["output"])
    parsed = _call_parse_plog(cap)
    if parsed:
        (dbg_dir / "plog_parsed.txt").write_text(parsed, errors="replace")
    verdict = "hang" if (res["timed_out"] or any(f["kind"] == "hang" for f in findings)) else \
              ("inconclusive" if not findings else "memory_error")
    summary = ("超时挂起 — 进程在 %ds 内未跑完" % timeout) if res["timed_out"] else \
              (f"{len(findings)} 类异常信号" if findings else "未捕获到明显挂起/异常信号")
    return {"verdict": verdict, "summary": summary, "findings": findings,
            "timed_out": res["timed_out"]}


def _debug_coredump(base_cmd: str, dbg_dir: Path, workspace: Path, timeout: int) -> Dict:
    """崩溃: ulimit -c unlimited 跑, 崩了 gdb 抓 backtrace。"""
    core_pat = dbg_dir / "core"
    cmd = f"ulimit -c unlimited; cd {dbg_dir}; " + base_cmd
    res = _run_cmd(cmd, timeout)
    (dbg_dir / "run_capture.log").write_text(res["output"], errors="replace")
    # 找 core (dbg_dir / workspace / cwd)
    cores = list(dbg_dir.glob("core*")) + list(workspace.rglob("core")) + list(workspace.rglob("core.*"))
    findings = _classify_output(res["output"])
    bt = ""
    if cores:
        core = cores[0]
        gdb = subprocess.run(
            ["bash", "-c", f"gdb -batch -ex bt -ex 'bt full' python3 {core} 2>&1"],
            capture_output=True, text=True, timeout=120,
        )
        bt = gdb.stdout
        (dbg_dir / "gdb_bt.txt").write_text(bt, errors="replace")
        findings.insert(0, {"type": "崩溃调用栈", "kind": "crash", "severity": "error",
                            "hint": "见 backtrace 定位崩溃帧", "evidence": bt.splitlines()[:20]})
    verdict = "crash" if (cores or any(f["kind"] == "crash" for f in findings)) else \
              ("inconclusive" if not findings else "memory_error")
    summary = ("捕获 core, 已抓 backtrace" if cores else
               ("检出崩溃信号但无 core (ulimit/core_pattern?)" if findings else "未崩溃 / 未捕获 core"))
    return {"verdict": verdict, "summary": summary, "findings": findings,
            "core_found": bool(cores)}


def _debug_run(base_cmd: str, dbg_dir: Path, timeout: int) -> Dict:
    """原样跑, 抓全 stdout (PRINTF / DumpTensor 输出在里面)。

    run 模式的全部意义是把 stdout 给模型看, 所以把末尾 tail 直接放进 summary
    (经 cpk 的 _summarize_debug_result 透传给模型), 而不是只丢一句"见 raw_log"
    —— 模型 fetch 不了 raw_log URL。
    """
    res = _run_cmd(base_cmd, timeout)
    (dbg_dir / "run_capture.log").write_text(res["output"], errors="replace")
    tail = "\n".join(res["output"].splitlines()[-60:])
    findings = _classify_output(res["output"])
    if res["timed_out"]:
        verdict, head = "hang", f"上板运行超时 ({timeout}s 内未跑完)"
    else:
        verdict, head = "inconclusive", "已原样上板运行完成 (run 模式不判根因, 看下面 stdout 末尾)"
    summary = f"{head}。stdout 末尾:\n{tail}"
    return {"verdict": verdict, "summary": summary,
            "findings": findings, "stdout_tail": tail, "timed_out": res["timed_out"]}


# ---------------- 总入口 ---------------- #

def run_debug(job_id: str, device_id: int, mode: str, timeout: int = 1800) -> Dict:
    """对 job_id 的源码做 mode 调试, 返回结构化结果并落 debug_result.json。"""
    job_dir = DATA_ROOT / "jobs" / job_id
    dbg_dir = job_dir / "debug"
    dbg_dir.mkdir(parents=True, exist_ok=True)

    def _finish(result: Dict) -> Dict:
        result.setdefault("mode", mode)
        result.setdefault("findings", [])
        result["device_id"] = device_id
        (job_dir / "debug_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return result

    if mode not in VALID_MODES:
        return _finish({"verdict": "inconclusive", "summary": f"未知 mode: {mode}"})

    uploads = job_dir / "uploads"
    txts = sorted(uploads.glob("*.txt")) if uploads.is_dir() else []
    if not txts:
        return _finish({"verdict": "inconclusive", "summary": "uploads/ 下没有 .txt 源码"})
    txt = txts[0]
    op_name = txt.stem
    try:
        parts, fmt = anti_hack.parse_txt(txt.read_text(encoding="utf-8", errors="replace"),
                                         f"<{op_name}.txt>")
    except ValueError as e:
        return _finish({"verdict": "inconclusive", "summary": f"源码解析失败: {e}"})

    if fmt != "cann_bench":
        return _finish({"verdict": "inconclusive",
                        "summary": f"{fmt} 格式的 debug 暂未支持 (Phase 1 仅 cann_bench)"})
    if mode == "memcheck":
        return _finish({"verdict": "inconclusive",
                        "summary": "memcheck 待 Phase 2 上板 PoC (注入 sanitizer 重编译 + mssanitizer)"})

    t0 = time.time()
    workspace = prepare_job_workspace_cb(job_dir)
    assemble_cb(workspace, op_name, parts)
    reports_dir = job_dir / "cann_reports"
    install_prefix = job_dir / "pyenv"
    base_cmd = _eval_cmd(workspace, reports_dir, install_prefix, device_id)

    log.info(f"[{job_id}] debug mode={mode} op={op_name} on NPU {device_id}")
    if mode == "plog":
        result = _debug_plog(base_cmd, dbg_dir, timeout)
    elif mode == "coredump":
        result = _debug_coredump(base_cmd, dbg_dir, workspace, timeout)
    else:  # run
        result = _debug_run(base_cmd, dbg_dir, timeout)

    result["op"] = op_name
    result["duration_s"] = round(time.time() - t0, 1)
    result["raw_log_url"] = f"/download/{job_id}/debug/{_RAW_LOG.get(mode, 'run_capture.log')}"
    return _finish(result)


_RAW_LOG = {"plog": "plog_capture.log", "coredump": "gdb_bt.txt", "run": "run_capture.log"}


def process_debug_job(job: dict, device_id: int) -> None:
    """worker 入口 (对标 worker._process_job 的 eval 分支)。"""
    job_id = job["id"]
    mode = job.get("debug_mode") or "run"
    try:
        result = run_debug(job_id, device_id=device_id, mode=mode,
                           timeout=int(os.environ.get("CANN_DEBUG_TIMEOUT", "1800")))
        db.update_progress(job_id, phase="done")
        db.update_status(job_id, "done", result.get("summary", ""))
        log.info(f"[{job_id}] debug done — {result.get('verdict')}: {result.get('summary')}")
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        log.error(f"[{job_id}] debug worker exception: {e}\n{tb}")
        (DATA_ROOT / "jobs" / job_id / "debug_result.json").write_text(
            json.dumps({"verdict": "inconclusive", "mode": mode,
                        "summary": f"debug worker error: {type(e).__name__}",
                        "findings": []}, indent=2, ensure_ascii=False))
        db.update_progress(job_id, phase="failed")
        db.update_status(job_id, "failed", f"debug worker exception: {type(e).__name__}")
