"""Build the data dict consumed by report.html template.

Decoupled from web framework — pure transform: eval_runner.evaluate_submission
result + on-disk archive paths → template context.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List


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
            # 预格式化原始 eval JSON: indent + ensure_ascii=False 让中文 error_msg
            # 直接可读 (jinja 的 tojson 会把中文转成 \uXXXX). 模板优先用这个。
            "raw_pretty": (json.dumps(o.get("raw"), indent=2, ensure_ascii=False,
                                      default=str) if o.get("raw") else None),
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
    # 这一份就是该报告的全部产物, 报告页用它做置顶「一键打包下载全部内容」大按钮。
    bundle_url = None
    bundle_size_kb = None
    bundle_path = job_dir / "artifacts.tar.gz"
    if bundle_path.is_file():
        bundle_url = f"/download/{job_id}/artifacts.tar.gz"
        bundle_size_kb = max(1, bundle_path.stat().st_size // 1024)

    # 2. 快查单文件 (不想下整包时用)
    _add("eval_stdout.log", "评测脚本完整 stdout/stderr")
    _add("artifacts/_compile_logs/compile_round_1.log", "编译日志 round 1")
    _add("artifacts/_compile_logs/compile_round_2.log", "编译日志 round 2")
    _add("result.json", "聚合结果 result.json")

    # 用户上传的 kernel .txt: op 数不多时逐个直链 (单 op 版本化 job 最常见, 方便直接拿那一版
    # 源码); op 多 (如 40) 时只给总数提示走打包, 避免下拉超长。
    uploads_dir = job_dir / "uploads"
    upload_txts = sorted(uploads_dir.glob("*.txt")) if uploads_dir.is_dir() else []
    uploads_count = len(upload_txts)
    if uploads_count <= 10:
        for tx in upload_txts:
            _add(f"uploads/{tx.name}", f"⬇ kernel 源码: {tx.name}")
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

    # crash excerpt if eval aborted/build aborted — mkb backend returns merged
    # `output`; cann_bench returns stdout + stderr 分开。真正的崩溃原因 (如 torch
    # schema 解析 abort: "invalid numeric default value" / "terminate called") 往往
    # 只在 stderr 里, 必须并进来, 否则前端 excerpt 看不到根因。
    crash_excerpt = None
    if any(o["verdict"] in ("eval_aborted", "build_aborted") for o in decorated):
        out = eval_meta.get("output") or eval_meta.get("stdout") or ""
        err = eval_meta.get("stderr") or ""
        stream = out + (f"\n--- stderr ---\n{err}" if err.strip() else "")
        lines = stream.rstrip().splitlines()
        crash_excerpt = "\n".join(lines[-40:])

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
        "bundle_url": bundle_url,
        "bundle_size_kb": bundle_size_kb,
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


_EMPTY_VERDICT = {
    "verdict": "", "backend": "", "compiled": None, "correctness": None,
    "performance_ms": None, "case_pass": None, "case_total": None,
    "score": None, "summary": "", "rel_path": "", "level": "",
}


def _level_from_rel_path(rel_path: str) -> str:
    """从 cann-bench rel_path (如 'level1/sigmoid') 取 level 段; 取不到返 ''。"""
    if not rel_path:
        return ""
    head = rel_path.split("/", 1)[0].strip().lower()
    return head if re.fullmatch(r"level[1-4]", head) else ""


def _map_op_to_verdict(o: Dict, default_backend: str = "") -> Dict:
    """把 result.ops[i] 一个 op 的 raw 字段映射成 jobs 列表行用的 verdict_info.

    两种 backend raw schema 完全不同:
      MKB raw:        {compiled, correctness, performance: {mean,...}, compile_info, ...}
      cann-bench raw: {rel_path, operator, total_cases, passed_cases, score, cases[], compilation_error?, ...}
    """
    out = dict(_EMPTY_VERDICT)
    out["verdict"] = o.get("verdict", "unknown")
    out["summary"] = o.get("summary", "")
    out["backend"] = o.get("backend") or default_backend or ""
    # case_pass/case_total 是 web 内部统一字段, 两种 backend 都有
    out["case_pass"] = o.get("case_pass")
    out["case_total"] = o.get("case_total")
    raw = o.get("raw") or {}

    if out["backend"] == "cann_bench":
        compile_err = raw.get("compilation_error")
        out["compiled"] = (compile_err is None) if raw else None
        total = raw.get("total_cases")
        passed = raw.get("passed_cases")
        if total is not None and passed is not None:
            out["correctness"] = (passed == total and total > 0)
        out["score"] = raw.get("score")
        out["rel_path"] = raw.get("rel_path") or ""
        out["level"] = _level_from_rel_path(out["rel_path"])
        # cann-bench 不直接吐 performance_ms; raw.avg_speedup 是相对 baseline 的比例
        # 留 None. 想看 case 级时间得遍历 raw.cases[].elapsed_us.
    else:
        out["compiled"] = raw.get("compiled")
        out["correctness"] = raw.get("correctness")
        perf = raw.get("performance")
        if isinstance(perf, dict):
            out["performance_ms"] = perf.get("mean")
        elif isinstance(perf, (int, float)):
            out["performance_ms"] = perf

    return out


def extract_all_op_verdicts(job_dir: Path) -> List[Dict]:
    """从 result.json 提取每个 op 的关键字段, 给 jobs 列表 (per-op 行) 渲染用.

    Returns:
        list of dicts, 每个 op 一个:
            {
                "op_name":         str,           # 来自 result.ops[i].op
                "verdict":         str,           # passed / accuracy_fail / compile_fail / ...
                "backend":         str,
                "compiled":        bool|None,
                "correctness":     bool|None,
                "performance_ms":  float|None,
                "case_pass":       int|None,
                "case_total":      int|None,
                "score":           float|None,
                "summary":         str,
            }
        没 result.json 时返 []. 上层应该 fallback 渲染 1 行 (placeholder, 用 job.op_name).
    """
    p = job_dir / "result.json"
    if not p.is_file():
        return []
    try:
        d = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    ops = d.get("ops") or []
    default_backend = d.get("backend", "")
    rows = []
    for o in ops:
        row = _map_op_to_verdict(o, default_backend)
        row["op_name"] = o.get("op") or ""
        rows.append(row)
    return rows


def extract_single_op_verdict(job_dir: Path) -> Dict:
    """Backward-compat: 取第一个 op 的 verdict_info (不带 op_name).

    新代码用 extract_all_op_verdicts.
    """
    rows = extract_all_op_verdicts(job_dir)
    if not rows:
        return dict(_EMPTY_VERDICT)
    row = dict(rows[0])
    row.pop("op_name", None)
    return row
