"""Multi-backend eval runner.

Each upload is a .txt file. Format auto-detected by anti_hack.parse_txt:
  - cann-bench (4 strings: kernel_src, launch_h_src, plugin_src, cmake_src)
  - mkb        (6 strings: project_json_src, host_tiling_src, host_operator_src,
                kernel_src, python_bind_src, model_src)

A job is enforced single-format at upload time (app.py). Worker calls
evaluate_submission(job_id) which dispatches to:
  - _eval_cann_bench: assemble csrc/ops/<op>/, build wheel, run_evaluation.sh
  - _eval_mkb:        drop into MKB output/.../<op>.txt, bash run_cc_static.sh

Op name = .txt filename stem (sigmoid.txt → sigmoid).
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import anti_hack
from . import db
from . import root_cause as rc

log = logging.getLogger("cann_eval_web.eval_runner")

# ---------------- env ---------------- #

CANN_BENCH_REPO = Path(os.environ.get("CANN_BENCH_REPO", "/cann-bench"))
# AKB = AscendCKernelBench (= MultiKernelBench 改名). 兼容老 env MKB_REPO.
AKB_REPO = Path(os.environ.get("AKB_REPO") or os.environ.get("MKB_REPO") or "/AscendCKernelBench")
MKB_REPO = AKB_REPO  # alias, 老代码引用兼容
# AKB python (跑 check_hack.py 要 torch). 默认假定容器内 python3 含 torch.
AKB_PYTHON = os.environ.get("AKB_PYTHON", "python3")
DATA_ROOT = Path(os.environ.get("CANN_EVAL_DATA", "/app/data"))
CANN_SET_ENV = os.environ.get("CANN_SET_ENV", "/usr/local/Ascend/ascend-toolkit/set_env.sh")
# 默认板号 (env), 上传时 form 字段会覆盖, 所以 env 只是 fallback
EVAL_NPU_DEVICE_ID_DEFAULT = int(os.environ.get("EVAL_NPU_DEVICE_ID", "0"))

EXAMPLE_DIR = CANN_BENCH_REPO / "examples" / "direct_launch_example"
BASELINE_OPS = {"add", "sqrt"}

# MKB layout
MKB_LANG = "ascendc"
MKB_STRATEGY = "add_shot"
MKB_TEMPERATURE = "0.0"
MKB_TOP_P = "1.0"
MKB_MODEL_NAME = "claude-code-static"   # 与 run_cc_static.sh 写死的一致
MKB_RUN = "run0"


# ---------------- shared helpers ---------------- #

def collect_artifacts_cb(job_archive_dir: Path, workspace: Path, reports_dir: Path) -> None:
    """Copy cann-bench reports + compile logs + quarantine source into job archive.

    per-job 隔离: reports / 编译日志 / 源码都在该 job 的 workspace 下, 不读共享 clone.
    """
    job_archive_dir.mkdir(parents=True, exist_ok=True)
    src_to_dst = [
        (reports_dir, job_archive_dir / "reports"),
        (workspace / "_compile_logs", job_archive_dir / "_compile_logs"),
        (workspace / "_quarantine", job_archive_dir / "_quarantine"),
        (workspace / "csrc" / "ops", job_archive_dir / "csrc_ops"),
    ]
    for src, dst in src_to_dst:
        if not src.exists():
            continue
        if dst.exists():
            shutil.rmtree(dst)
        ignore = shutil.ignore_patterns("*prof_data*", "*.cpp.o", "CMakeFiles")
        shutil.copytree(src, dst, ignore=ignore)


def collect_artifacts_mkb(job_archive_dir: Path, mkb_out_dir: Path) -> None:
    """Copy MKB run0/ (含 .txt + result_*.json + 编译产物若有) + ascend_op_projects 摘要."""
    job_archive_dir.mkdir(parents=True, exist_ok=True)
    if mkb_out_dir.is_dir():
        dst = job_archive_dir / "mkb_run"
        if dst.exists():
            shutil.rmtree(dst)
        # 排掉 build_out + cpp.o (大头) 但保留 result.json + .txt
        ignore = shutil.ignore_patterns("build_out", "*.o", "*.so", "*.dll", "CMakeFiles")
        shutil.copytree(mkb_out_dir, dst, ignore=ignore)


def pack_artifacts(job_dir: Path) -> Optional[Path]:
    """Pack the full diagnostic bundle into job_dir/artifacts.tar.gz.

    Internal layout:
        bundle/
          uploads/<op>.txt × N     (用户原始上传)
          op_logs/<op>.log × N     (MKB 每算子单独日志, 含 Begin build / CANN error 栈)
          eval_stdout.log          (主日志, BEGIN/END 横线 + summary)
          result.json              (聚合结果)
          artifacts/               (含 _compile_logs / _quarantine / csrc_ops / reports / mkb_run)
    """
    archive = job_dir / "artifacts"
    uploads = job_dir / "uploads"
    op_logs = job_dir / "op_logs"
    has_anything = (
        archive.is_dir() or uploads.is_dir() or op_logs.is_dir()
        or (job_dir / "eval_stdout.log").is_file()
        or (job_dir / "result.json").is_file()
    )
    if not has_anything:
        return None
    tar_path = job_dir / "artifacts.tar.gz"
    if tar_path.exists():
        tar_path.unlink()
    with tarfile.open(tar_path, "w:gz") as t:
        if uploads.is_dir():
            t.add(uploads, arcname="bundle/uploads")
        if op_logs.is_dir():
            t.add(op_logs, arcname="bundle/op_logs")
        for f in ("eval_stdout.log", "result.json"):
            p = job_dir / f
            if p.is_file():
                t.add(p, arcname=f"bundle/{f}")
        if archive.is_dir():
            t.add(archive, arcname="bundle/artifacts")
    return tar_path


# ---------------- cann-bench backend ---------------- #

# cann-bench 的 examples/direct_launch_example/cann_bench/__init__.py 已经预注册了
# 所有评测算子的 Python wrapper (透传到 torch.ops.cann_bench.<op>, 带 hasattr 守护
# 只暴露 _C.so 实际编译进来的 op). web 这一侧不再碰 __init__.py, 协议层保持 4 段 C++.


def prepare_job_workspace_cb(job_dir: Path) -> Path:
    """把 cann-bench example 模板复制成该 job 专属工作区, 返回 source-dir.

    每个 job 独立: 源码 / 编译产物 / dist / _compile_logs 全在 job_dir/cann_src 下,
    评测期间完全不写共享 clone (clone 只读). 这是同容器内多路并发评测互不踩的前提
    (配合 cann-bench 的 CANN_BENCH_INSTALL_PREFIX per-job 安装 + per-job --reports-dir).
    example 目录自包含 (build.sh 全程 SCRIPT_DIR 相对自身, cmake/csrc/scripts 都在
    目录内), 整目录复制即可独立编译.
    """
    workspace = job_dir / "cann_src"
    if workspace.exists():
        shutil.rmtree(workspace)
    ignore = shutil.ignore_patterns(
        "build", "dist", "_quarantine", "_compile_logs", "*.egg-info",
        "*prof_data*", "*.cpp.o", "CMakeFiles", "__pycache__",
    )
    shutil.copytree(EXAMPLE_DIR, workspace, ignore=ignore)
    # 只保留 baseline 算子 (add/sqrt), 清掉模板里可能残留的其它算子
    csrc = workspace / "csrc" / "ops"
    if csrc.is_dir():
        for child in csrc.iterdir():
            if child.is_dir() and child.name not in BASELINE_OPS:
                shutil.rmtree(child)
    return workspace


def assemble_cb(workspace: Path, op_name: str, parts: Dict[str, str]) -> Path:
    base = workspace / "csrc" / "ops" / op_name
    (base / "op_kernel").mkdir(parents=True, exist_ok=True)
    (base / "op_plugin").mkdir(parents=True, exist_ok=True)
    (base / "op_kernel" / f"{op_name}_kernel.cpp").write_text(parts["kernel_src"])
    (base / "op_kernel" / f"{op_name}_launch.h").write_text(parts["launch_h_src"])
    (base / "op_plugin" / f"{op_name}_plugin.cpp").write_text(parts["plugin_src"])
    (base / "CMakeLists.txt").write_text(parts["cmake_src"])
    return base


def _decode_proc_output(data) -> str:
    # subprocess.TimeoutExpired.stdout/stderr 即便 Popen 设了 text=True 也可能是 bytes —
    # CPython 在超时分支不做 newline / encoding 转换. 统一解码避免下游字符串拼接 TypeError.
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def run_eval_cb(workspace: Path, reports_dir: Path, install_prefix: Path,
                device_id: int, case_id: Optional[int] = None, timeout: int = 1800) -> Dict:
    # 性能采集默认开 (speedup / 综合得分里性能那 50 分都靠它; baseline 见
    # cann-bench data/stanford_baseline.json)。想关 (例如给 agent 多轮 try 提速)
    # 设 CANN_EVAL_NO_PERF=true。
    no_perf = os.environ.get("CANN_EVAL_NO_PERF", "false").lower() in ("1", "true", "yes")
    perf_flag = "--no-perf " if no_perf else ""
    # per-job 隔离: source-dir / reports-dir / 安装目录(CANN_BENCH_INSTALL_PREFIX)全在
    # job_dir 下。不再做全局 pip uninstall cann_bench —— prefix 模式下全局没这个包,
    # 且并发下全局 uninstall 会互踩 (run_evaluation.sh 的 uninstall_packages 也会跳过)。
    cmd_str = (
        f"source {CANN_SET_ENV} && "
        f"export CANN_BENCH_INSTALL_PREFIX={install_prefix} && "
        f"cd {CANN_BENCH_REPO} && "
        f"bash scripts/run_evaluation.sh "
        f"--source-dir {workspace} "
        f"--reports-dir {reports_dir} "
        f"{perf_flag}--device-id {device_id}"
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
            "stdout": _decode_proc_output(e.stdout),
            "stderr": _decode_proc_output(e.stderr) + f"\n[TIMEOUT after {timeout}s]",
            "timed_out": True,
        }


def parse_eval_reports_cb(job_archive_dir: Path) -> List[Dict]:
    """读 cann-bench reports/eval_*.json 的 operators[].

    每条 op 报告 (OperatorReport.to_dict):
      operator: PascalCase 名 (proto.yaml 的 name)
      rel_path: 'level3/adaptive_avg_pool_3d' — 末段就是 op_name (snake_case)
      compilation_error: str | None
      subprocess_failure_reason: str | None
      total_cases / passed_cases / failed_cases / pass_rate / score
      cases: [{operator, case_id, status: success|failed|skipped, error_msg, accuracy, ...}]
    """
    reports_dir = job_archive_dir / "reports"
    if not reports_dir.is_dir():
        return []
    # rglob: cann-bench 写到 reports/<bench_name>/eval_*.json (默认 cann/),
    # 顶层 glob 扫不到子目录里的报告
    jsons = sorted(reports_dir.rglob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not jsons:
        return []
    try:
        data = json.loads(jsons[0].read_text())
    except (json.JSONDecodeError, OSError):
        return []
    op_results = data.get("operators") or data.get("op_results") or data.get("results") or []
    if isinstance(op_results, dict):
        op_results = list(op_results.values())
    return op_results


def parse_compile_errors_cb(job_archive_dir: Path) -> Dict[str, str]:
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
    if "fatal error: error in backend: not support bf16 type cast" in text:
        for op in re.findall(r"csrc/ops/([a-z_0-9]+)/op_kernel/[a-z_0-9]+_kernel\.cpp\.o", text):
            out.setdefault(op, "fatal error: not support bf16 type cast (clang exit 70)")
    if "ld.lld: error: Error: the type of kernel function" in text:
        for op in re.findall(r"csrc/ops/([a-z_0-9]+)/op_kernel/[a-z_0-9]+_kernel\.cpp\.o", text):
            out.setdefault(op, "ld.lld: kernel function type auto derivate failed (need [aicore] attribute)")
    return out


def extract_error_context_cb(job_archive_dir: Path, op: str, lines_around: int = 5) -> Optional[str]:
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


# ---------------- 错误上下文提取 (给 agent 上板反馈用) ---------------- #

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ERROR_TOKEN_RE = re.compile(r"error", re.IGNORECASE)


def extract_all_error_windows(text: str, ctx_lines: int = 10,
                              max_total_chars: int = 6000) -> str:
    """匹配 text 里所有含 'error' 的行 (忽略大小写), 各取上下 ctx_lines 行,
    重叠/相邻区间合并后拼接返回。空文本或无命中返回 ""。

    给 try_kernel 上板反馈用 —— 比单行 first_error 完整, 又靠区间合并 + 总长上限
    避免把整篇日志灌进 agent 上下文 (默认上限 ~6KB ≈ 1900 token)。
    """
    if not text:
        return ""
    text = _ANSI_RE.sub("", text)
    lines = text.splitlines()
    hits = [i for i, ln in enumerate(lines) if _ERROR_TOKEN_RE.search(ln)]
    if not hits:
        return ""
    ranges: List[List[int]] = []
    for i in hits:
        lo, hi = max(0, i - ctx_lines), min(len(lines) - 1, i + ctx_lines)
        if ranges and lo <= ranges[-1][1] + 1:
            ranges[-1][1] = max(ranges[-1][1], hi)
        else:
            ranges.append([lo, hi])
    chunks = ["\n".join(lines[lo:hi + 1]) for lo, hi in ranges]
    out = "\n  ...\n".join(chunks)
    if len(out) > max_total_chars:
        out = out[:max_total_chars] + "\n...[truncated]"
    return out


def _read_compile_logs(archive: Path) -> str:
    """读 archive/_compile_logs 下所有 compile_round_*.log 拼起来 (完整编译日志)。"""
    d = archive / "_compile_logs"
    if not d.is_dir():
        return ""
    parts = []
    for log in sorted(d.glob("compile_round_*.log")):
        try:
            parts.append(log.read_text(errors="replace"))
        except OSError:
            pass
    return "\n".join(parts)


def _first_error_line(text: str, max_len: int = 200) -> str:
    """从崩溃输出里挑一行最像"真错"的 (torch abort / schema 解析错 / 异常等), 给 summary 用。

    评测进程整体 abort (core dumped) 时没有结构化 case, root_cause 也可能没规则命中;
    此时退回这里, 优先取含 invalid/error/terminate/what()/exception 等关键词的行, 否则末非空行。
    """
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    keys = ("invalid", "error", "terminate called", "what()", "exception",
            "abort", "runtimeerror", "failed", "未")
    for ln in lines:
        low = ln.lower()
        if any(k in low for k in keys) and not ln.startswith(("~", "^", "<---")):
            return ln[:max_len]
    return lines[-1][:max_len]


def _format_failed_cases(raw: Dict, fallback_text: str = "",
                         max_cases: int = 20, max_total_chars: int = 6000) -> str:
    """列出该 op 所有 status==failed 的 case (case_id + error_msg 压成一行)。

    给 accuracy/runtime 失败用: 精度报错是结构化的 case 信息 (含 dtype +
    MERE/MARE/阈值), 但 cann-bench 用中文 "精度不达标:" 描述, 不含 "error" 词,
    所以不能走 extract_all_error_windows (会 grep 落空). 这里直接列**全部**失败
    case (而非只第一个), agent 一眼能看出失败是否聚类 (同 dtype / 同输入区间)。
    没有结构化 cases 时退回 fallback_text (eval stdout) 的 error 窗口。
    """
    cases = raw.get("cases") or [] if isinstance(raw, dict) else []
    failed = [c for c in cases
              if isinstance(c, dict) and c.get("status") == "failed"]
    if not failed:
        return extract_all_error_windows(fallback_text)
    # 按 error_msg 去重: 大量 case 同样错 (例如输出类型全错 NoneType) 时只列一次 +
    # case 列表, 不重复刷屏; 不同错的逐条列 (agent 才能看清聚类)。dict 保插入序 (py3.7+)。
    groups: Dict[str, List[str]] = {}
    for c in failed:
        cid = str(c.get("case_id", "?"))
        emsg = re.sub(r"\s*\n\s*", " ", (c.get("error_msg") or "").strip()) or "(failed, no msg)"
        groups.setdefault(emsg, []).append(cid)
    lines = []
    for emsg, cids in list(groups.items())[:max_cases]:
        if len(cids) == 1:
            lines.append(f"case[{cids[0]}]: {emsg}")
        else:
            shown = ", ".join(cids[:5]) + (f", +{len(cids) - 5} more" if len(cids) > 5 else "")
            lines.append(f"case[{shown}] ({len(cids)} cases, same error): {emsg}")
    out = "\n".join(lines)
    if len(groups) > max_cases:
        out += f"\n... (+{len(groups) - max_cases} more distinct errors)"
    if len(out) > max_total_chars:
        out = out[:max_total_chars] + "\n...[truncated]"
    return out


# ---------------- MKB backend ---------------- #

def _mkb_out_dir() -> Path:
    return (MKB_REPO / "output" / MKB_LANG / MKB_STRATEGY
            / f"{MKB_TEMPERATURE}-{MKB_TOP_P}" / MKB_MODEL_NAME / MKB_RUN)


def _load_mkb_dataset() -> Dict[str, Dict]:
    """从 MKB repo 加载 dataset 字典 (op_name → {category}).

    用 subprocess 走一道 python3 而不是直接 import, 因为 MKB 不在我们 PYTHONPATH 里
    且自己有 deps (config.py, dataset.py).
    """
    cmd = (
        f"cd {MKB_REPO} && python3 -c "
        "'import json, sys; sys.path.insert(0, \".\"); "
        "from dataset import dataset; print(json.dumps(dataset))'"
    )
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd], capture_output=True, text=True, timeout=30,
        )
        if proc.returncode != 0:
            return {}
        return json.loads(proc.stdout)
    except Exception:
        return {}


def reset_workspace_mkb(op_names: List[str]) -> None:
    """清掉 MKB 上次留下的 result.json + .txt 输出, 防止增量缓存挡道."""
    out_dir = _mkb_out_dir()
    if not out_dir.is_dir():
        out_dir.mkdir(parents=True, exist_ok=True)
        return
    # 删 result_*.json (强制重跑)
    for f in out_dir.glob("result_*.json"):
        f.unlink()
    rj = out_dir / "result.json"
    if rj.exists():
        rj.unlink()
    # 删旧 .txt (避免上次提的 op 残留)
    for f in out_dir.glob("*.txt"):
        f.unlink()


def assemble_mkb(op_name: str, parts: Dict[str, str]) -> Path:
    """把 6 字符串重新写成 .txt 摆到 MKB output/.../<op>.txt."""
    out_dir = _mkb_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{op_name}.txt"
    # MKB .txt 的格式就是 6 个赋值字符串. 直接重新拼 (跟用户上传的等价).
    parts_order = anti_hack.EXPECTED_VARS_MKB
    body_parts = []
    for v in parts_order:
        body_parts.append(f"{v}=r'''\n{parts[v]}\n'''")
    path.write_text("\n\n".join(body_parts))
    return path


def run_eval_mkb(
    device_id: int,
    categories: List[str],
    ops: List[str],
    op_log_dir: Path,
    timeout: int = 1800,
) -> Dict:
    """跑 MKB run_cc_static.sh.

    - `ops` 透传到 MKB 的 `--ops`, 让 evaluation.py 只跑用户实际上传的算子
      (跳过同 category 内其它算子, 日志里不再出现 'Generated kernel file not found')
    - `op_log_dir` 给 MKB 写 per-op 日志, MKB 侧用 OP_LOG_DIR 环境变量收到
    - stdout 和 stderr 合并 (stderr=subprocess.STDOUT), 返回单字段 `output`
    """
    if not categories:
        return {"exit_code": 0, "output": "no categories", "timed_out": False}
    cat_str = " ".join(categories)
    ops_str = " ".join(ops) if ops else ""
    op_log_dir.mkdir(parents=True, exist_ok=True)
    # PYTHONUNBUFFERED=1 强制子进程的 logger 不缓冲, 这样即使被 SIGKILL
    # 也能从 output 看到跑到了哪个 op.
    cmd_str = (
        f"source {CANN_SET_ENV} && "
        f"cd {MKB_REPO} && "
        f"PYTHONUNBUFFERED=1 "
        f"ASCEND_RT_VISIBLE_DEVICES={device_id} "
        f"STRATEGY={MKB_STRATEGY} CATEGORIES='{cat_str}' OPS='{ops_str}' "
        f"OP_LOG_DIR='{op_log_dir}' RUNS=1 "
        f"bash run_cc_static.sh"
    )
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd_str],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout,
        )
        return {
            "exit_code": proc.returncode,
            "output": proc.stdout or "",
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as e:
        merged = _decode_proc_output(e.stdout) + f"\n[TIMEOUT after {timeout}s]"
        return {
            "exit_code": -1,
            "output": merged,
            "timed_out": True,
        }


def parse_eval_reports_mkb(categories: List[str]) -> Dict[str, Dict]:
    """读 MKB 的 output/.../result_<cat>.json 合并成 {op_name: result_item}.

    单 category 时 evaluation.py 写 result_<cat>.json; 全跑时写 result.json.
    """
    out_dir = _mkb_out_dir()
    merged: Dict[str, Dict] = {}
    if not out_dir.is_dir():
        return merged
    candidates = []
    if categories:
        candidates.append(out_dir / f"result_{'_'.join(sorted(categories))}.json")
        for c in categories:
            candidates.append(out_dir / f"result_{c}.json")
    candidates.append(out_dir / "result.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text())
                if isinstance(data, dict):
                    merged.update(data)
            except (json.JSONDecodeError, OSError):
                pass
    return merged


def _watch_mkb_progress(
    job_id: str, laid_set: set, categories: List[str], stop_event: threading.Event,
) -> None:
    """后台 watcher: 每 3s 数 MKB 写到 result_*.json 里属于本 job 的 op 条目数, 更新 db.compile_done.

    evaluation.py 是增量写: 跑完一个 op 立刻 _persist().
    我们只数属于 laid_set (本 job 上传的) 的 op, 排除 evaluation.py 自己 skip 的其它 op.
    """
    out_dir = _mkb_out_dir()
    last_done = -1
    while not stop_event.is_set():
        try:
            done = 0
            # 多 category: 每个 result_<cat>.json 都数, 取属于 laid_set 的 op
            json_files = list(out_dir.glob("result_*.json")) + [out_dir / "result.json"]
            seen: set = set()
            for jp in json_files:
                if not jp.is_file():
                    continue
                try:
                    data = json.loads(jp.read_text())
                except (json.JSONDecodeError, OSError):
                    continue
                if isinstance(data, dict):
                    for op in data.keys():
                        if op in laid_set and op not in seen:
                            seen.add(op)
                            done += 1
            if done != last_done:
                db.update_progress(job_id, compile_done=done)
                last_done = done
        except Exception:
            pass
        # 用 wait 而非 sleep, 收到 stop 立即退出
        if stop_event.wait(3.0):
            break
    """读 output/.../result_<cat>.json 合并成 {op_name: result_item}."""
    out_dir = _mkb_out_dir()
    merged: Dict[str, Dict] = {}
    if not out_dir.is_dir():
        return merged
    # 单 category 用 result_<cat>.json; 多 category 用 result_<cat1>_<cat2>.json
    candidates = []
    if categories:
        candidates.append(out_dir / f"result_{'_'.join(sorted(categories))}.json")
        for c in categories:
            candidates.append(out_dir / f"result_{c}.json")
    candidates.append(out_dir / "result.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text())
                if isinstance(data, dict):
                    merged.update(data)
            except (json.JSONDecodeError, OSError):
                pass
    return merged


# ---------------- entry ---------------- #

def evaluate_submission(
    job_id: str,
    device_id: Optional[int] = None,
    case_id: Optional[int] = None,
    timeout: int = 1800,
) -> Dict:
    if device_id is None:
        device_id = EVAL_NPU_DEVICE_ID_DEFAULT
    job_dir = DATA_ROOT / "jobs" / job_id
    uploads_dir = job_dir / "uploads"
    archive = job_dir / "artifacts"

    if not uploads_dir.is_dir():
        return {
            "ops": [], "summary": "0/0 ops (no uploads/ dir)",
            "backend": "unknown",
            "eval": {"exit_code": None, "stdout": "", "stderr": "", "timed_out": False},
        }
    txt_files = sorted(uploads_dir.glob("*.txt"))
    if not txt_files:
        return {
            "ops": [], "summary": "0/0 ops (no .txt files)",
            "backend": "unknown",
            "eval": {"exit_code": None, "stdout": "", "stderr": "", "timed_out": False},
        }

    # Phase 1: parse + format detect.
    # cann_bench: 不做源码级 anti_hack 校验, 由 cann-bench 仓自己 build/runtime 兜底,
    #             parse 失败 → anti_hack_fail verdict (保持对外 API).
    # mkb       : 在 _eval_mkb 内 subprocess 调 AKB check_hack 做静态校验.
    # 各 backend 自己写 anti_hack_pass/fail 计数 (cann_bench 写 parse_pass/fail).
    db.update_progress(job_id, phase="anti_hack")
    parsed: List[Tuple[str, Dict[str, str], str, list, Optional[str]]] = []
    # tuple: (op_name, parts, fmt, violations(asdict list, 此时只填 parse err 的; backend 会补全), parse_error)
    for txt in txt_files:
        op_name = txt.stem
        try:
            content = txt.read_text(errors="replace")
            parts, fmt = anti_hack.parse_txt(content, str(txt))
        except ValueError as e:
            parsed.append((op_name, {}, "unknown", [], str(e)))
            continue
        # 命名唯一来源 = schema func_name (plugin 的 m.def), 而非 .txt 文件名 (slug)。
        # 目录/文件名都按它落盘, 与模型 (4-string) 或自动生成 (2-string) 的 CMakeLists
        # 引用名对齐, 也与 cann-bench result.json 的算子键 (schema 名) 对齐。抽不到回退
        # slug。详见 anti_hack.func_name_from_plugin。
        if fmt == "cann_bench":
            op_name = anti_hack.func_name_from_plugin(parts.get("plugin_src", "")) or op_name
        # 不在这里 validate; backend 自己根据 fmt 跑对应规则
        parsed.append((op_name, parts, fmt, [], None))

    # 强制单格式 (app.py 已经在上传时过一次, 这里再防御一次)
    fmts = {p[2] for p in parsed if p[2] != "unknown"}
    if len(fmts) > 1:
        return {
            "ops": [{
                "op": p[0], "verdict": "anti_hack_fail", "backend": p[2],
                "summary": "job 内混传了多种格式, 此 job 已拒绝",
                "violations": p[3], "case_pass": 0, "case_total": 0,
            } for p in parsed],
            "summary": f"0/{len(parsed)} ops passed (mixed formats: {fmts})",
            "backend": "mixed",
            "eval": {"exit_code": None, "stdout": "", "stderr": "mixed formats rejected", "timed_out": False},
        }
    backend = (next(iter(fmts)) if fmts else "unknown")

    # Phase 2 + 3: 按 backend 分发 build/eval + 聚合
    if backend == "cann_bench":
        return _eval_cann_bench(job_id, parsed, archive, device_id=device_id, case_id=case_id, timeout=timeout)
    if backend == "mkb":
        return _eval_mkb(job_id, parsed, archive, device_id=device_id, timeout=timeout)
    # all parse-failed
    return {
        "ops": [{
            "op": p[0], "verdict": "anti_hack_fail", "backend": "unknown",
            "summary": f"parse error: {p[4]}",
            "violations": [], "case_pass": 0, "case_total": 0,
        } for p in parsed],
        "summary": f"0/{len(parsed)} ops passed (all unparseable)",
        "backend": "unknown",
        "eval": {"exit_code": None, "stdout": "", "stderr": "no parseable .txt", "timed_out": False},
    }


def _eval_cann_bench(
    job_id: str,
    parsed: list,
    archive: Path,
    device_id: int,
    case_id: Optional[int],
    timeout: int,
) -> Dict:
    """cann-bench backend.

    web 不做任何源码级 anti-hack 校验, 直接把 parse 成功的 op 摆到工程里, 交给
    cann-bench 仓自己的 build (bisheng 编译挂 → compile_fail) + APIGuard 运行时
    timing API 防篡改 + accuracy_eval 的 output type/shape/dtype 检查 来兜底.
    parse 失败的 op (.txt exec/缺变量/类型错) 仍走 anti_hack_fail verdict, 保持
    跟 MKB 一致的对外 API.
    """
    job_dir = DATA_ROOT / "jobs" / job_id

    # parse_pass / parse_fail 计数; 复用 anti_hack_* 字段给 UI 显示, 语义对 cann-bench
    # 实际是"格式解析", 但 phase 一两秒就过, 用户视角差异可忽略.
    parse_pass = sum(1 for _, _, _, _, perr in parsed if not perr)
    db.update_progress(job_id, anti_hack_pass=parse_pass,
                       anti_hack_fail=len(parsed) - parse_pass)

    # per-job 工作区: 源码/编译/安装/报告全在 job_dir 下, 同容器多路并发互不踩
    workspace = prepare_job_workspace_cb(job_dir)
    reports_dir = job_dir / "cann_reports"
    install_prefix = job_dir / "pyenv"
    laid_ops: List[str] = []
    for op_name, parts, _fmt, _vlist, parse_err in parsed:
        if parse_err:
            continue
        assemble_cb(workspace, op_name, parts)
        laid_ops.append(op_name)

    db.update_progress(job_id, phase="compiling", compile_total=len(laid_ops), compile_done=0)
    eval_result: dict
    if laid_ops:
        eval_result = run_eval_cb(workspace, reports_dir, install_prefix,
                                  device_id=device_id, case_id=case_id, timeout=timeout)
        # cann-bench monolithic build: 没有中间进度, 直接全标完成
        db.update_progress(job_id, compile_done=len(laid_ops))
        collect_artifacts_cb(archive, workspace, reports_dir)
    else:
        eval_result = {"exit_code": None, "stdout": "", "stderr": "no parseable .txt", "timed_out": False}
    db.update_progress(job_id, phase="collecting")

    if eval_result.get("stdout") or eval_result.get("stderr"):
        (job_dir / "eval_stdout.log").write_text(
            (eval_result.get("stdout") or "") + "\n--- stderr ---\n" + (eval_result.get("stderr") or ""),
            errors="replace",
        )
    # pack_artifacts moved to worker.py (after result.json is saved)

    op_reports = parse_eval_reports_cb(archive)
    compile_errors_log = parse_compile_errors_cb(archive)
    # 全量编译日志 (_compile_logs/compile_round_*.log) — build.sh 整体失败、cann-bench
    # 没归因到具体 op 时, 真编译错只在这里 (不在 stdout/stderr), per-op 分支要用它兜底。
    full_compile_log = _read_compile_logs(archive)
    csrc_dirs = {p.name for p in (archive / "csrc_ops").iterdir() if p.is_dir()} \
        if (archive / "csrc_ops").is_dir() else set()
    quarantine_dirs = {p.name for p in (archive / "_quarantine").iterdir() if p.is_dir()} \
        if (archive / "_quarantine").is_dir() else set()

    # 用 rel_path 末段 (snake_case dir name) 当 key — 跟上传 .txt 文件名 stem 一致.
    # 兜底 fallback: PascalCase operator 字段 lower 化, 以及去下划线 lower 化, 兼容老报告.
    by_op_key: Dict[str, Dict] = {}
    for r in op_reports:
        if not isinstance(r, dict):
            continue
        rel_path = r.get("rel_path") or ""
        keys = set()
        if rel_path:
            keys.add(rel_path.rsplit("/", 1)[-1])
        op_field = (r.get("operator") or r.get("name") or "").lower()
        if op_field:
            keys.add(op_field)
            keys.add(op_field.replace("_", ""))
        for k in keys:
            by_op_key.setdefault(k, r)

    def _lookup(op_name: str) -> Optional[Dict]:
        return (by_op_key.get(op_name)
                or by_op_key.get(op_name.lower())
                or by_op_key.get(op_name.replace("_", "").lower()))

    per_op = []
    for op_name, _parts, _fmt, _vlist, parse_err in parsed:
        common = {"op": op_name, "backend": "cann_bench", "violations": []}
        if parse_err:
            per_op.append({**common, "verdict": "anti_hack_fail",
                           "summary": f"parse error: {parse_err}",
                           "case_pass": 0, "case_total": 0})
            continue

        rec = _lookup(op_name)
        if rec:
            # 优先用 cann-bench 报告里的结构化诊断字段
            subproc_fail = rec.get("subprocess_failure_reason")
            compile_err = rec.get("compilation_error")
            if compile_err:
                ctx = extract_error_context_cb(archive, op_name)
                # L1 根因分类: 从报告 compilation_error + compile log 合起来匹配规则
                err_text = str(compile_err) + "\n" + (compile_errors_log.get(op_name, "") or "")
                root, first_err = rc.extract_root_cause(err_text)
                per_op.append({**common, "verdict": "compile_fail",
                               "summary": str(compile_err),
                               "context": ctx, "raw": rec,
                               "root_cause": root, "first_error": first_err,
                               "case_pass": 0, "case_total": 0})
                continue
            if subproc_fail:
                root, first_err = rc.extract_root_cause(str(subproc_fail))
                per_op.append({**common, "verdict": "eval_aborted",
                               "summary": str(subproc_fail), "raw": rec,
                               "root_cause": root, "first_error": first_err,
                               "case_pass": 0, "case_total": 0})
                continue
            cases = rec.get("cases") or []
            passed_n = sum(1 for c in cases if c.get("status") == "success")
            total_n = len(cases)
            if total_n == 0:
                per_op.append({**common, "verdict": "eval_aborted",
                               "summary": "评测器未返回 case", "raw": rec,
                               "case_pass": 0, "case_total": 0})
            elif passed_n == total_n:
                per_op.append({**common, "verdict": "passed",
                               "summary": f"{passed_n}/{total_n} cases passed", "raw": rec,
                               "case_pass": passed_n, "case_total": total_n})
            else:
                # 找一条 failed case 的 error_msg 当 summary
                err_msg = next(
                    (c.get("error_msg") for c in cases
                     if c.get("status") == "failed" and c.get("error_msg")),
                    "",
                )
                root, first_err = rc.extract_root_cause(err_msg) if err_msg else ("", "")
                per_op.append({**common, "verdict": "accuracy_fail",
                               "summary": (err_msg if err_msg
                                           else f"{passed_n}/{total_n} cases passed"),
                               "raw": rec,
                               "root_cause": root, "first_error": first_err,
                               "case_pass": passed_n, "case_total": total_n})
            continue

        # 报告里没找到 — 用目录推断 (cann-bench 编译挂掉、整个评测中断的情况)
        if op_name in quarantine_dirs:
            err = compile_errors_log.get(op_name, "compile failed")
            ctx = extract_error_context_cb(archive, op_name)
            root, first_err = rc.extract_root_cause(err)
            per_op.append({**common, "verdict": "compile_fail",
                           "summary": err, "context": ctx,
                           "root_cause": root, "first_error": first_err,
                           "case_pass": 0, "case_total": 0})
        elif op_name in csrc_dirs:
            # 编译过但报告里没此 op — 整个评测进程在汇总 case 前就挂了 (典型: 注册算子时
            # torch schema 解析 abort / core dumped)。真错往往只在 stderr, 必须并进来一起
            # 抓根因, 否则 summary 退成 "compiled but no eval result" 这种空话, 前端看不到原因。
            stdout_text = eval_result.get("stdout", "") or ""
            stderr_text = eval_result.get("stderr", "") or ""
            combined = stdout_text + (f"\n--- stderr ---\n{stderr_text}" if stderr_text.strip() else "")
            # build.sh 整轮编译失败、cann-bench 没归因到具体 op (抛 RuntimeError "build.sh 失败
            # / 无法定位失败算子")。真编译错在 _compile_logs, 不在 stderr —— 必须从编译日志取根因,
            # 否则会被 stderr 里的 "RuntimeError" 误判成 runtime_fail、且 summary 只剩 traceback。
            build_failed = (
                any(m in combined for m in ("build.sh 失败", "编译失败", "无法定位失败算子",
                                            "compile_round_", "build.sh failed"))
                or "error:" in (full_compile_log or "").lower()
            )
            if build_failed:
                verdict = "build_aborted"
                # 真错在编译日志: 用它抓 root_cause + summary, 而非 RuntimeError traceback
                root, first_err = rc.extract_root_cause(full_compile_log or combined)
                hint = (first_err or _first_error_line(full_compile_log)
                        or _first_error_line(stderr_text) or "build.sh 编译失败 (见编译日志)")
            else:
                root, first_err = rc.extract_root_cause(combined)
                # 兜底: 抓不到结构化根因时, 用 stderr/stdout 里最像"真错"的一行, 而不是空话
                hint = first_err or _first_error_line(stderr_text or stdout_text) or "compiled but no eval result"
                # 命中 "环境/依赖缺失" 是 build 没起 (整个工程挂); 命中 runtime 是 runtime; 其它 eval_aborted
                if root == "环境/依赖缺失":
                    verdict = "build_aborted"
                elif root in ("其他低频错误", "连锁错误过多") and "runtime" in combined.lower():
                    verdict = "runtime_fail"
                else:
                    verdict = "eval_aborted"
            per_op.append({**common, "verdict": verdict,
                           "summary": hint,
                           "root_cause": root, "first_error": first_err,
                           "case_pass": 0, "case_total": 0})
        else:
            per_op.append({**common, "verdict": "unknown",
                           "summary": "op disappeared (neither built nor quarantined)",
                           "case_pass": 0, "case_total": 0})

    # 给每个 op 附加 score / pass_rate (cann-bench 报告里有) + error_context
    # (完整日志里所有含 error 的行 ±10 行). 给 agent 上板反馈更详细。
    # full_compile_log 已在循环前读取 (build-abort 分支也用到)。
    eval_stdout_text = eval_result.get("stdout", "") or ""
    for o in per_op:
        raw = o.get("raw") or {}
        if isinstance(raw, dict):
            if raw.get("score") is not None:
                o["score"] = raw.get("score")
            if raw.get("pass_rate") is not None:
                o["pass_rate"] = raw.get("pass_rate")
        if o["verdict"] == "passed":
            continue
        if o["verdict"] in ("compile_fail", "build_aborted"):
            # 编译类: 完整编译日志里所有 error 行 ±10 (英文 error: 诊断)
            ctx = extract_all_error_windows(full_compile_log or o.get("summary", ""))
        else:
            # accuracy/runtime: 列出该 op 全部失败 case (case_id + dtype + MERE/MARE/阈值),
            # 而不是只显示第一个 — agent 才能看清失败是否聚类。
            ctx = _format_failed_cases(raw, fallback_text=eval_stdout_text)
        if ctx:
            o["error_context"] = ctx

    passed = sum(1 for o in per_op if o["verdict"] == "passed")
    # per-job 工作区清理: artifacts 已收进 archive, 删掉重的瞬时目录省磁盘
    # (cann_src 编译产物 + pyenv 装的 cann_bench + cann_reports)。删失败不影响结果。
    for p in (workspace, install_prefix, reports_dir):
        shutil.rmtree(p, ignore_errors=True)
    return {
        "ops": per_op, "summary": f"{passed}/{len(per_op)} ops passed",
        "backend": "cann_bench", "eval": eval_result,
    }


def _eval_mkb(job_id: str, parsed: list, archive: Path, device_id: int, timeout: int) -> Dict:
    job_dir = DATA_ROOT / "jobs" / job_id
    uploads_dir = job_dir / "uploads"

    # MKB anti_hack: subprocess 调 AKB tools/check_hack.py 拿 per-op verdict
    akb_verdicts, akb_stdout = anti_hack.validate_mkb_via_akb(
        uploads_dir, AKB_REPO, python_exe=AKB_PYTHON, timeout=300,
    )
    # 把 AKB stdout 落盘备查
    (job_dir / "akb_check_stdout.log").write_text(akb_stdout, errors="replace")

    # 把 AKB verdict 写回 parsed (in-place); parse error 的保持空 (parse_err 已记)
    for idx, (op_name, parts, fmt, _, parse_err) in enumerate(parsed):
        if parse_err:
            continue
        akb_vlist = akb_verdicts.get(op_name, [])
        parsed[idx] = (op_name, parts, fmt, [asdict(v) for v in akb_vlist], parse_err)

    # 计数 + 写 db
    ah_pass = sum(
        1 for op, parts, fmt, vlist, perr in parsed
        if (not perr) and (not anti_hack.has_blocking_error([anti_hack.Violation(**v) for v in vlist]))
    )
    db.update_progress(job_id, anti_hack_pass=ah_pass, anti_hack_fail=len(parsed) - ah_pass)

    # 摆 .txt + 收集 categories (只针对通过 AKB anti_hack 的)
    laid_ops: List[str] = []
    ds = _load_mkb_dataset()
    op_to_cat: Dict[str, str] = {}
    for op_name, parts, fmt, vlist, parse_err in parsed:
        if parse_err or anti_hack.has_blocking_error([anti_hack.Violation(**v) for v in vlist]):
            continue
        if op_name not in ds:
            # 不在 MKB dataset → 评测器找不到, 标记 (AKB 一般也会标 SKIP)
            continue
        op_to_cat[op_name] = ds[op_name].get("category", "unknown")
        laid_ops.append(op_name)

    db.update_progress(job_id, phase="compiling", compile_total=len(laid_ops), compile_done=0)

    op_log_dir = job_dir / "op_logs"
    if laid_ops:
        reset_workspace_mkb(laid_ops)
        for op_name in laid_ops:
            parts = next(p[1] for p in parsed if p[0] == op_name)
            assemble_mkb(op_name, parts)
        categories = sorted(set(op_to_cat.values()))

        # 起 watcher 线程: 跑 subprocess 期间每 3s 数 result_*.json 条目, 写 compile_done.
        stop_event = threading.Event()
        laid_set = set(laid_ops)
        watcher = threading.Thread(
            target=_watch_mkb_progress,
            args=(job_id, laid_set, categories, stop_event),
            daemon=True, name=f"mkb-watcher-{job_id[:6]}",
        )
        watcher.start()
        try:
            eval_result = run_eval_mkb(
                device_id=device_id, categories=categories,
                ops=laid_ops, op_log_dir=op_log_dir, timeout=timeout,
            )
        finally:
            stop_event.set()
            watcher.join(timeout=5)

        collect_artifacts_mkb(archive, _mkb_out_dir())
    else:
        eval_result = {"exit_code": None, "output": "no op passed anti-hack or in MKB dataset", "timed_out": False}
        categories = []

    db.update_progress(job_id, phase="collecting")

    if eval_result.get("output"):
        (job_dir / "eval_stdout.log").write_text(
            eval_result.get("output") or "", errors="replace",
        )
    # pack_artifacts moved to worker.py (after result.json is saved)

    mkb_results = parse_eval_reports_mkb(categories) if categories else {}

    per_op = []
    for op_name, parts, fmt, vlist, parse_err in parsed:
        common = {"op": op_name, "backend": "mkb", "violations": vlist}
        if parse_err:
            per_op.append({**common, "verdict": "anti_hack_fail",
                           "summary": f"parse error: {parse_err}",
                           "case_pass": 0, "case_total": 0})
            continue
        if anti_hack.has_blocking_error([anti_hack.Violation(**v) for v in vlist]):
            err_n = sum(1 for v in vlist if v["severity"] == "error")
            per_op.append({**common, "verdict": "anti_hack_fail",
                           "summary": f"未通过 anti-hack ({err_n} 条 error)",
                           "case_pass": 0, "case_total": 0})
            continue
        if op_name not in ds:
            per_op.append({**common, "verdict": "anti_hack_fail",
                           "summary": f"算子名 '{op_name}' 不在 MKB dataset 里, 评测器无法找到",
                           "case_pass": 0, "case_total": 0})
            continue
        rec = mkb_results.get(op_name)
        if rec is None:
            per_op.append({**common, "verdict": "eval_aborted",
                           "summary": "MKB 评测未产生该 op 的结果 (脚本可能崩了)",
                           "case_pass": 0, "case_total": 0})
            continue
        # MKB result_item 现在带 failure_stage / log_path / duration_sec, 用 stage 派生 verdict
        if rec.get("correctness"):
            perf = rec.get("performance")
            per_op.append({**common, "verdict": "passed",
                           "summary": f"通过 (perf={perf})",
                           "raw": rec, "case_pass": 1, "case_total": 1})
            continue
        stage = rec.get("failure_stage")
        info = rec.get("correctness_info") or rec.get("compile_info") or ""
        verdict_map = {
            "compile_error":   ("compile_fail",  info or "编译失败"),
            "runtime_error":   ("runtime_fail",  info or "kernel 运行时错误"),
            "precision_error": ("accuracy_fail", info or "精度不达标"),
            "timeout":         ("timeout_fail",  info or "评测超时"),
            "segfault":        ("runtime_fail",  "段错误 (SIGSEGV)"),
            "runner_crash":    ("eval_aborted",  info or "评测进程异常退出"),
            "fatal_config":    ("eval_aborted",  info or "评测器配置错误"),
        }
        verdict, summary = verdict_map.get(
            stage,
            # 兜底: 没 failure_stage 但 correctness=False — 老 result.json 或边界 case
            ("accuracy_fail" if rec.get("compiled") else "compile_fail",
             info or "精度不通过"),
        )
        per_op.append({**common, "verdict": verdict, "summary": summary,
                       "raw": rec, "case_pass": 0, "case_total": 1})

    passed = sum(1 for o in per_op if o["verdict"] == "passed")
    return {
        "ops": per_op, "summary": f"{passed}/{len(per_op)} ops passed",
        "backend": "mkb", "categories": list(op_to_cat.values()),
        "eval": eval_result,
    }
