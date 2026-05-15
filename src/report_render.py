"""Build the data dict consumed by report.html template.

Decoupled from web framework — pure transform: eval_runner.evaluate_submission
result + on-disk archive paths → template context.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


VERDICT_BADGE = {
    "passed":          ("✅", "ok",   "通过"),
    "accuracy_fail":   ("❌", "fail", "精度不达标"),
    "compile_fail":    ("❌", "fail", "编译失败"),
    "runtime_fail":    ("❌", "fail", "运行时错误"),
    "timeout_fail":    ("⏱️", "fail", "评测超时"),
    "anti_hack_fail":  ("🛑", "fail", "未通过 anti-hack 校验"),
    "eval_aborted":    ("⚠️", "warn", "评测中断"),
    "unknown":         ("❓", "warn", "未知状态"),
}

BACKEND_BADGE = {
    "cann_bench": ("backend-cb",  "cann-bench"),
    "mkb":        ("backend-mkb", "MKB"),
    "unknown":    ("backend-unk", "?"),
}


def render_context(job_id: str, result: Dict, job_archive: Path) -> Dict:
    """Returns dict for jinja2 report.html render."""
    ops = result.get("ops", [])
    summary = result.get("summary", "")
    eval_meta = result.get("eval", {})

    # decorate per-op with badge + backend badge + per-op log link
    decorated = []
    for o in ops:
        badge, css_cls, label = VERDICT_BADGE.get(o.get("verdict", "unknown"), VERDICT_BADGE["unknown"])
        bcss, blabel = BACKEND_BADGE.get(o.get("backend", "unknown"), BACKEND_BADGE["unknown"])
        # 如果 MKB 评测时给了 log_path (raw.log_path), 暴露详细日志链接
        raw = o.get("raw") or {}
        log_url = None
        log_rel = raw.get("log_path")
        if log_rel:
            log_url = f"/download/{job_id}/{log_rel}"
        decorated.append({
            **o,
            "badge": badge,
            "css": css_cls,
            "verdict_label": label,
            "backend_css": bcss,
            "backend_label": blabel,
            "duration_sec": raw.get("duration_sec"),
            "failure_stage": raw.get("failure_stage"),
            "log_url": log_url,
        })

    # available downloads — 精简列表, 用户上传的 .txt 和每个失败 op 的源码都打进
    # bundle (artifacts.tar.gz) 里, 不再逐项列, 避免 40-op 时下拉超长.
    downloads = []
    job_dir = job_archive.parent

    def _add(rel_or_abs: str, label: str, primary: bool = False) -> None:
        p = job_dir / rel_or_abs
        if p.exists() and p.is_file():
            downloads.append({
                "url": f"/download/{job_id}/{rel_or_abs}",
                "label": label,
                "size_kb": max(1, p.stat().st_size // 1024),
                "primary": primary,
            })

    # 1. **完整打包** (推荐) — 含 uploads + 编译日志 + 失败源码 + 报告 + eval_stdout + result.json
    _add("artifacts.tar.gz", "📦 完整打包 (含上传 .txt + 编译日志 + 失败源码 + 报告)", primary=True)

    # 2. 快查单文件 (不想下整包时用)
    _add("eval_stdout.log", "评测脚本完整 stdout/stderr")
    _add("artifacts/_compile_logs/compile_round_1.log", "编译日志 round 1")
    _add("artifacts/_compile_logs/compile_round_2.log", "编译日志 round 2")
    _add("result.json", "聚合结果 result.json")

    # 用户上传的 .txt 数, 给一个总数提示 (不逐项链接)
    uploads_dir = job_dir / "uploads"
    uploads_count = len(list(uploads_dir.glob("*.txt"))) if uploads_dir.is_dir() else 0
    # 失败 op 源码数, 同样只给统计
    quarantine = job_archive / "_quarantine"
    quarantine_count = sum(
        1 for op_dir in (quarantine.iterdir() if quarantine.is_dir() else [])
        if op_dir.is_dir() and (op_dir / "op_kernel" / f"{op_dir.name}_kernel.cpp").is_file()
    )

    # find latest eval json
    reports_dir = job_archive / "reports"
    eval_json_url = None
    if reports_dir.is_dir():
        jsons = sorted(reports_dir.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if jsons:
            rel = f"artifacts/reports/{jsons[0].name}"
            eval_json_url = f"/download/{job_id}/{rel}"

    # crash excerpt if eval aborted — mkb backend now returns merged `output`,
    # cann_bench backend still returns `stdout`
    crash_excerpt = None
    if any(o["verdict"] == "eval_aborted" for o in decorated):
        stream = eval_meta.get("output") or eval_meta.get("stdout") or ""
        lines = stream.rstrip().splitlines()
        crash_excerpt = "\n".join(lines[-30:])

    passed_n = sum(1 for o in decorated if o["verdict"] == "passed")
    anti_hack_fail_n = sum(1 for o in decorated if o["verdict"] == "anti_hack_fail")
    compile_fail_n  = sum(1 for o in decorated if o["verdict"] == "compile_fail")
    accuracy_fail_n = sum(1 for o in decorated if o["verdict"] == "accuracy_fail")
    runtime_fail_n  = sum(1 for o in decorated if o["verdict"] == "runtime_fail")
    timeout_fail_n  = sum(1 for o in decorated if o["verdict"] == "timeout_fail")
    aborted_n       = sum(1 for o in decorated if o["verdict"] == "eval_aborted")
    failed_n = (anti_hack_fail_n + compile_fail_n + accuracy_fail_n
                + runtime_fail_n + timeout_fail_n)

    backend = result.get("backend", "unknown")
    bcss, blabel = BACKEND_BADGE.get(backend, BACKEND_BADGE["unknown"])
    return {
        "job_id": job_id,
        "summary": summary,
        "passed_n": passed_n,
        "anti_hack_fail_n": anti_hack_fail_n,
        "compile_fail_n": compile_fail_n,
        "accuracy_fail_n": accuracy_fail_n,
        "runtime_fail_n": runtime_fail_n,
        "timeout_fail_n": timeout_fail_n,
        "failed_n": failed_n,
        "aborted_n": aborted_n,
        "total_n": len(decorated),
        "ops": decorated,
        "downloads": downloads,
        "eval_json_url": eval_json_url,
        "crash_excerpt": crash_excerpt,
        "eval_exit_code": eval_meta.get("exit_code"),
        "eval_timed_out": eval_meta.get("timed_out", False),
        "backend": backend,
        "backend_css": bcss,
        "backend_label": blabel,
        "uploads_count": uploads_count,
        "quarantine_count": quarantine_count,
    }


def save_result_json(job_dir: Path, result: Dict) -> None:
    """Persist the full evaluate_submission result as result.json under job dir."""
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def load_result_json(job_dir: Path) -> Dict:
    p = job_dir / "result.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text())


def extract_single_op_verdict(job_dir: Path) -> Dict:
    """Agent 单 op 提交快速提取关键字段, 给 jobs_agent.html 行渲染用.

    Returns:
        {
            "verdict": str,         # passed / accuracy_fail / compile_fail / anti_hack_fail / eval_aborted / unknown
            "compiled": bool|None,   # raw.compiled
            "correctness": bool|None, # raw.correctness
            "performance_ms": float|None,
            "summary": str,
        }
    没 result.json 时返空 verdict 用于 running/queued 行.
    """
    out = {"verdict": "", "compiled": None, "correctness": None, "performance_ms": None, "summary": ""}
    p = job_dir / "result.json"
    if not p.is_file():
        return out
    try:
        d = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return out
    ops = d.get("ops") or []
    if not ops:
        return out
    o = ops[0]   # 单 op 场景, 取第一个
    out["verdict"] = o.get("verdict", "unknown")
    out["summary"] = o.get("summary", "")
    raw = o.get("raw") or {}
    out["compiled"] = raw.get("compiled")
    out["correctness"] = raw.get("correctness")
    perf = raw.get("performance")
    # MKB 的 performance 是 dict {mean, std, min, max, count} 或 None
    if isinstance(perf, dict):
        out["performance_ms"] = perf.get("mean")
    elif isinstance(perf, (int, float)):
        out["performance_ms"] = perf
    return out
