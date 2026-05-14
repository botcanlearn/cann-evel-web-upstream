"""Local-execution version of the cann-bench eval pipeline.

End-to-end flow for one job (called by worker.py):
    1. Untar the user upload to data/jobs/<id>/extracted/
    2. Validate it has csrc/ops/<op>/{op_kernel, op_plugin, CMakeLists.txt}
    3. Reset the cann-bench example workspace (rm non-baseline ops + build artifacts)
    4. Lay down user ops into examples/direct_launch_example/csrc/ops/
    5. Run scripts/run_evaluation.sh with --no-perf --case-id 1 (configurable)
    6. Collect: reports/eval_*.{md,json}, _compile_logs/, _quarantine/
    7. Archive collected artifacts under data/jobs/<id>/artifacts/
    8. Return a per-op verdict dict for report rendering

Design choices:
- Single shared workspace (we serialize jobs through one worker, no race)
- After eval, restore workspace (delete user ops, restore build dirs)
- Per-op verdicts derived from: (a) presence in csrc/ops/ vs _quarantine/ for compile,
  (b) eval_*.json for accuracy. If eval crashed before generating json, all
  compiled-pass ops show up as "eval_aborted" with the crash reason attached.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

CANN_BENCH_REPO = Path(os.environ.get("CANN_BENCH_REPO", "/cann-bench"))
DATA_ROOT = Path(os.environ.get("CANN_EVAL_DATA", "/app/data"))
CANN_SET_ENV = os.environ.get("CANN_SET_ENV", "/home/developer/Ascend/cann/set_env.sh")
EXAMPLE_DIR = CANN_BENCH_REPO / "examples" / "direct_launch_example"
BASELINE_OPS = {"add", "sqrt"}  # 不要碰 example 自带的算子


def extract_upload(upload_path: Path, dest: Path) -> None:
    """Untar/unzip user upload. Raises if neither tar nor zip."""
    dest.mkdir(parents=True, exist_ok=True)
    name = upload_path.name.lower()
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(upload_path) as t:
            t.extractall(dest)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(upload_path) as z:
            z.extractall(dest)
    else:
        raise ValueError(f"Unsupported upload format: {name}")


def discover_ops(extracted: Path) -> List[str]:
    """Find user op directories within the extraction.

    Looks for any directory matching csrc/ops/<op>/op_kernel/. Returns op names
    sorted. The user can submit either a flat csrc/ops/<op>/ tree OR a wrapping
    dir; we recurse to find the structure.
    """
    ops = []
    for kernel_dir in extracted.rglob("op_kernel"):
        op_dir = kernel_dir.parent
        # require sibling op_plugin/ + CMakeLists.txt to qualify
        if (op_dir / "op_plugin").is_dir() and (op_dir / "CMakeLists.txt").is_file():
            op_name = op_dir.name
            if op_name not in BASELINE_OPS:
                ops.append((op_name, op_dir))
    # de-dup by name (first wins)
    seen = set()
    out = []
    for name, _ in ops:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return sorted(out)


def reset_workspace() -> None:
    """Restore example workspace to its baseline (only add/sqrt, no build artifacts)."""
    csrc = EXAMPLE_DIR / "csrc" / "ops"
    if csrc.is_dir():
        for child in csrc.iterdir():
            if child.is_dir() and child.name not in BASELINE_OPS:
                shutil.rmtree(child)
    for d in ("build", "dist", "_quarantine", "_compile_logs"):
        p = EXAMPLE_DIR / d
        if p.exists():
            shutil.rmtree(p)
    # remove any *.egg-info
    for p in EXAMPLE_DIR.glob("*.egg-info"):
        shutil.rmtree(p)


def lay_down_ops(extracted: Path, op_names: List[str]) -> List[str]:
    """Copy each user op dir into example workspace's csrc/ops/. Return successfully-copied names."""
    csrc = EXAMPLE_DIR / "csrc" / "ops"
    csrc.mkdir(parents=True, exist_ok=True)
    laid = []
    for op in op_names:
        for kernel_dir in extracted.rglob("op_kernel"):
            op_src = kernel_dir.parent
            if op_src.name == op:
                dest = csrc / op
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(op_src, dest)
                laid.append(op)
                break
    return laid


def run_eval(case_id: Optional[int] = 1, timeout: int = 1800) -> Dict:
    """Invoke cann-bench's evaluator. Returns dict with status/exit_code/stdout/stderr.

    Wraps the full bash invocation so cann env is sourced first.
    """
    cmd_str = (
        f"source {CANN_SET_ENV} && "
        f"cd {CANN_BENCH_REPO} && "
        f"pip uninstall -y cann_bench cann_bench_golden 2>&1 | tail -1; "
        f"bash scripts/run_evaluation.sh "
        f"--source-dir examples/direct_launch_example "
        f"--no-perf --device-id 0"
    )
    if case_id is not None:
        cmd_str += f" --case-id {case_id}"
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd_str],
            capture_output=True, text=True, timeout=timeout,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as e:
        return {
            "exit_code": -1,
            "stdout": e.stdout or "",
            "stderr": (e.stderr or "") + f"\n[TIMEOUT after {timeout}s]",
            "timed_out": True,
        }


def collect_artifacts(job_archive_dir: Path) -> None:
    """Copy reports + compile logs + quarantine source into job archive.

    Mirrors the skill step-6 logic but local (no ssh/tar).
    Excludes prof_data and *.cpp.o per skill.
    """
    job_archive_dir.mkdir(parents=True, exist_ok=True)
    src_to_dst = [
        (CANN_BENCH_REPO / "reports", job_archive_dir / "reports"),
        (EXAMPLE_DIR / "_compile_logs", job_archive_dir / "_compile_logs"),
        (EXAMPLE_DIR / "_quarantine", job_archive_dir / "_quarantine"),
        (EXAMPLE_DIR / "csrc" / "ops", job_archive_dir / "csrc_ops"),
    ]
    for src, dst in src_to_dst:
        if not src.exists():
            continue
        if dst.exists():
            shutil.rmtree(dst)
        # ignore_patterns: prof_data, *.cpp.o (skill step 6 design)
        ignore = shutil.ignore_patterns("*prof_data*", "*.cpp.o", "CMakeFiles")
        shutil.copytree(src, dst, ignore=ignore)


def parse_eval_reports(job_archive_dir: Path) -> List[Dict]:
    """Parse reports/eval_*.json into per-op verdicts.

    Returns list of {operator, level, total_cases, passed_cases, ...}.
    Empty list if no report (eval crashed before reporting).
    """
    reports_dir = job_archive_dir / "reports"
    if not reports_dir.is_dir():
        return []
    # latest by mtime
    jsons = sorted(reports_dir.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not jsons:
        return []
    try:
        data = json.loads(jsons[0].read_text())
    except (json.JSONDecodeError, OSError):
        return []
    # cann-bench eval json schema (best-effort guess; structure may vary)
    op_results = data.get("operators") or data.get("op_results") or data.get("results") or []
    if isinstance(op_results, dict):
        op_results = list(op_results.values())
    return op_results


def parse_compile_errors(job_archive_dir: Path) -> Dict[str, str]:
    """Per-quarantined-op, extract the first compile error line from round-1 log.

    Returns {op_name: short_error_excerpt}. Empty if logs missing.
    """
    log = job_archive_dir / "_compile_logs" / "compile_round_1.log"
    if not log.is_file():
        return {}
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return {}
    out: Dict[str, str] = {}
    pat = re.compile(
        r"csrc/ops/(?P<op>[a-z_0-9]+)/[^:]+\.cpp:\d+:\d+:\s*error:\s*(?P<msg>[^\n]+)"
    )
    for m in pat.finditer(text):
        op = m.group("op")
        if op not in out:
            out[op] = m.group("msg").strip()
    # also catch ld.lld errors and clang frontend errors not matching above
    if "fatal error: error in backend: not support bf16 type cast" in text:
        for op in re.findall(r"csrc/ops/([a-z_0-9]+)/op_kernel/[a-z_0-9]+_kernel\.cpp\.o", text):
            out.setdefault(op, "fatal error: not support bf16 type cast (clang exit 70)")
    if "ld.lld: error: Error: the type of kernel function" in text:
        for op in re.findall(r"csrc/ops/([a-z_0-9]+)/op_kernel/[a-z_0-9]+_kernel\.cpp\.o", text):
            out.setdefault(op, "ld.lld: kernel function type auto derivate failed (need [aicore] attribute)")
    return out


def extract_error_context(job_archive_dir: Path, op: str, lines_around: int = 5) -> Optional[str]:
    """For a quarantined op, find the source line of first error and return ±N lines."""
    log = job_archive_dir / "_compile_logs" / "compile_round_1.log"
    if not log.is_file():
        return None
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return None
    m = re.search(
        rf"csrc/ops/{re.escape(op)}/op_kernel/{re.escape(op)}_kernel\.cpp:(\d+):\d+:\s*error:",
        text,
    )
    if not m:
        return None
    err_line = int(m.group(1))
    src = job_archive_dir / "_quarantine" / op / "op_kernel" / f"{op}_kernel.cpp"
    if not src.is_file():
        return None
    try:
        lines = src.read_text(errors="replace").splitlines()
    except OSError:
        return None
    start = max(0, err_line - 1 - lines_around)
    end = min(len(lines), err_line - 1 + lines_around + 1)
    snippet = []
    for i in range(start, end):
        marker = ">>" if i == err_line - 1 else "  "
        snippet.append(f"{marker} {i+1:4d}  {lines[i]}")
    return "\n".join(snippet)


def evaluate_submission(
    upload_path: Path,
    job_id: str,
    case_id: Optional[int] = 1,
    timeout: int = 1800,
) -> Dict:
    """Top-level entry point. Returns a result dict suitable for report rendering."""
    job_dir = DATA_ROOT / "jobs" / job_id
    extracted = job_dir / "extracted"
    archive = job_dir / "artifacts"

    extract_upload(upload_path, extracted)
    op_names = discover_ops(extracted)
    if not op_names:
        return {
            "ops": [],
            "summary": "0/0 ops (no valid csrc/ops/<op>/ found in upload)",
            "eval": {"exit_code": None, "stdout": "", "stderr": "", "timed_out": False},
        }

    reset_workspace()
    laid = lay_down_ops(extracted, op_names)
    eval_result = run_eval(case_id=case_id, timeout=timeout)
    collect_artifacts(archive)
    op_results = parse_eval_reports(archive)
    compile_errors = parse_compile_errors(archive)

    # per-op verdict aggregation
    per_op = []
    csrc_dirs = {p.name for p in (archive / "csrc_ops").iterdir() if p.is_dir()} if (archive / "csrc_ops").is_dir() else set()
    quarantine_dirs = {p.name for p in (archive / "_quarantine").iterdir() if p.is_dir()} if (archive / "_quarantine").is_dir() else set()
    by_name_eval = {r.get("operator", r.get("name", "")).lower(): r for r in op_results if isinstance(r, dict)}

    for op in laid:
        if op in quarantine_dirs:
            err = compile_errors.get(op, "compile failed (no error message extracted)")
            ctx = extract_error_context(archive, op)
            per_op.append({
                "op": op,
                "verdict": "compile_fail",
                "summary": err,
                "context": ctx,
                "case_pass": 0,
                "case_total": 0,
            })
        elif op in csrc_dirs:
            # compiled OK; check eval
            eval_record = by_name_eval.get(op.lower()) or by_name_eval.get(op.replace("_", "").lower())
            if eval_record:
                cases = eval_record.get("cases") or []
                passed = sum(1 for c in cases if c.get("passed"))
                total = len(cases)
                verdict = "passed" if passed == total and total > 0 else "accuracy_fail"
                per_op.append({
                    "op": op,
                    "verdict": verdict,
                    "summary": f"{passed}/{total} cases passed",
                    "case_pass": passed,
                    "case_total": total,
                    "raw": eval_record,
                })
            else:
                # compiled but no eval record — eval crashed or skipped
                crash_hint = ""
                if "RuntimeError:" in eval_result["stdout"]:
                    m = re.search(r"RuntimeError:[^\n]+", eval_result["stdout"])
                    if m:
                        crash_hint = m.group(0)[:200]
                per_op.append({
                    "op": op,
                    "verdict": "eval_aborted",
                    "summary": crash_hint or "compiled but no eval result (eval may have crashed)",
                    "case_pass": 0,
                    "case_total": 0,
                })
        else:
            per_op.append({
                "op": op,
                "verdict": "unknown",
                "summary": "op disappeared (neither built nor quarantined)",
                "case_pass": 0,
                "case_total": 0,
            })

    passed_n = sum(1 for o in per_op if o["verdict"] == "passed")
    summary = f"{passed_n}/{len(per_op)} ops passed"

    # cleanup workspace so the next job starts clean
    reset_workspace()

    return {
        "ops": per_op,
        "summary": summary,
        "eval": eval_result,
    }
