"""Build the data dict consumed by report.html template.

Decoupled from web framework — pure transform: eval_runner.evaluate_submission
result + on-disk archive paths → template context.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


VERDICT_BADGE = {
    "passed":         ("✅", "ok",   "通过"),
    "accuracy_fail":  ("❌", "fail", "精度失败"),
    "compile_fail":   ("❌", "fail", "编译失败"),
    "eval_aborted":   ("⚠️", "warn", "评测中断"),
    "unknown":        ("❓", "warn", "未知状态"),
}


def render_context(job_id: str, result: Dict, job_archive: Path) -> Dict:
    """Returns dict for jinja2 report.html render."""
    ops = result.get("ops", [])
    summary = result.get("summary", "")
    eval_meta = result.get("eval", {})

    # decorate per-op with badge
    decorated = []
    for o in ops:
        badge, css_cls, label = VERDICT_BADGE.get(o.get("verdict", "unknown"), VERDICT_BADGE["unknown"])
        decorated.append({
            **o,
            "badge": badge,
            "css": css_cls,
            "verdict_label": label,
        })

    # available downloads
    downloads = []
    for rel, label in [
        ("upload.tar.gz",        "原始上传"),
        ("upload.zip",           "原始上传"),
        ("artifacts/_compile_logs/compile_round_1.log", "编译日志 round 1"),
        ("artifacts/_compile_logs/compile_round_2.log", "编译日志 round 2"),
    ]:
        p = job_archive.parent / rel
        if p.exists():
            downloads.append({
                "url": f"/download/{job_id}/{rel}",
                "label": label,
                "size_kb": p.stat().st_size // 1024,
            })

    # find latest eval json
    reports_dir = job_archive / "reports"
    eval_json_url = None
    if reports_dir.is_dir():
        jsons = sorted(reports_dir.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if jsons:
            rel = f"artifacts/reports/{jsons[0].name}"
            eval_json_url = f"/download/{job_id}/{rel}"

    # crash excerpt if eval aborted
    crash_excerpt = None
    if any(o["verdict"] == "eval_aborted" for o in decorated):
        stdout = eval_meta.get("stdout", "")
        # last 30 lines; user can download full
        lines = stdout.rstrip().splitlines()
        crash_excerpt = "\n".join(lines[-30:])

    passed_n = sum(1 for o in decorated if o["verdict"] == "passed")
    failed_n = sum(1 for o in decorated if o["verdict"] in ("compile_fail", "accuracy_fail"))
    aborted_n = sum(1 for o in decorated if o["verdict"] == "eval_aborted")

    return {
        "job_id": job_id,
        "summary": summary,
        "passed_n": passed_n,
        "failed_n": failed_n,
        "aborted_n": aborted_n,
        "total_n": len(decorated),
        "ops": decorated,
        "downloads": downloads,
        "eval_json_url": eval_json_url,
        "crash_excerpt": crash_excerpt,
        "eval_exit_code": eval_meta.get("exit_code"),
        "eval_timed_out": eval_meta.get("timed_out", False),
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
