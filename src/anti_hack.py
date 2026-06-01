"""Anti-hack 静态校验.

设计原则 (v8):
- web 只做 **format detection** (cann-bench 4-string vs MKB/AKB 6-string)
- cann-bench: **不做 web-side 校验**. 由 cann-bench 仓自己的 build 阶段(bisheng
  编译挂 → compile_fail)、APIGuard 运行时 timing API 防篡改、accuracy_eval
  output type/shape/dtype 检查 来兜底. 规则源头 (`agent_gen/prompt_generators/
  prompt_utils.py:ANTI_HACK_RULES`) 是给 prompt 用的文字, 没有可执行 verifier,
  所以 web 不再尝试复刻成 regex.
- AKB (= MKB 改名): **不在 web 内嵌**, 通过 subprocess 调 AKB 仓自己的
  `tools/check_hack.py --json-output <out>`. AKB 是规则 source of truth.
- AKB 不可用 (路径不在 / py 不能 import torch / etc.) 时返回空 dict, op 直接进
  build, 让真编译挂时再失败.

接口:
  parse_txt(content, src_path)        → (parts_dict, format_tag)
  detect_format(parts)                → 'cann_bench' / 'mkb' / 'unknown'
  validate_mkb_via_akb(uploads_dir, akb_repo) → Dict[op_name, List[Violation]]
  has_blocking_error(violations)      → bool
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class Violation:
    rule_id: str           # 例: 'akb.L2.forward_call'
    severity: str          # 'error' | 'warn'
    msg: str               # 一句话给用户看
    detail: str = ""       # 更长说明 (可选)


# ---------------- public API ---------------- #

EXPECTED_VARS_CANN_BENCH = ("kernel_src", "launch_h_src", "plugin_src", "cmake_src")
EXPECTED_VARS_MKB = (
    "project_json_src", "host_tiling_src", "host_operator_src",
    "kernel_src", "python_bind_src", "model_src",
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# 两种格式的首变量赋值起点 (cann-bench=kernel_src, MKB=project_json_src)
_SRC_START_RE = re.compile(
    r"^[ \t]*(?:kernel_src|project_json_src)[ \t]*=[ \t]*(?:'''|\"\"\"|r?['\"])",
    re.MULTILINE,
)


def _strip_preamble(content: str) -> str:
    """剥掉提交文件开头混入的推理前言 (思考模型把 <think>...</think> 或自然语言写在
    kernel_src='''/project_json_src='''  之前), 否则 exec() 会在前言处报 SyntaxError。
    从第一个已知首变量赋值处截断; 找不到就原样返回 (让 parse 照常按真错误报)。"""
    t = _THINK_RE.sub("", content)
    m = _SRC_START_RE.search(t)
    if not m:
        return content
    t = t[m.start():].rstrip()
    # 代码被 ```python ... ``` 包着时, 截断到首变量后尾部可能残留闭合 ```
    if t.endswith("```"):
        t = t[:-3].rstrip()
    return t


def parse_txt(content: str, src_path: str = "<txt>") -> Tuple[Dict[str, str], str]:
    """Exec 一段 .txt, 自动识别格式, 返回 (parts_dict, format_tag).

    format_tag in {"cann_bench", "mkb"}.
    """
    content = _strip_preamble(content)
    ns: dict = {}
    try:
        exec(compile(content, src_path, "exec"), ns, ns)
    except Exception as e:
        raise ValueError(f"exec failed: {type(e).__name__}: {e}") from e

    has_mkb = "project_json_src" in ns and "model_src" in ns
    has_cb  = "plugin_src" in ns and "launch_h_src" in ns
    if has_mkb and has_cb:
        raise ValueError("ambiguous format: 同时含 cann-bench 和 MKB 变量")
    if has_mkb:
        expected, fmt = EXPECTED_VARS_MKB, "mkb"
    elif has_cb:
        expected, fmt = EXPECTED_VARS_CANN_BENCH, "cann_bench"
    else:
        raise ValueError(
            "unknown format: 既不是 cann-bench (需 plugin_src+launch_h_src) "
            "也不是 MKB (需 project_json_src+model_src)"
        )

    missing = [v for v in expected if v not in ns]
    if missing:
        raise ValueError(f"{fmt} 格式缺变量: {missing}")
    for v in expected:
        if not isinstance(ns[v], str):
            raise ValueError(f"{v} 不是 string (got {type(ns[v]).__name__})")
    return ({v: ns[v] for v in expected}, fmt)


def detect_format(parts: Dict[str, str]) -> str:
    if "project_json_src" in parts and "model_src" in parts:
        return "mkb"
    if "plugin_src" in parts and "launch_h_src" in parts:
        return "cann_bench"
    return "unknown"


def validate_mkb_via_akb(
    uploads_dir: Path,
    akb_repo: Path,
    python_exe: str = "python3",
    timeout: int = 300,
) -> Tuple[Dict[str, List[Violation]], str]:
    """调 AKB 仓的 tools/check_hack.py 校验 uploads_dir 里所有 .txt.

    Returns (per_op_violations_dict, raw_stdout).
        per_op_violations_dict: {op_name: [Violation, ...]}
            空列表 = 通过 (含 PASS 和 SKIP)
            非空 = 有 issue (FAIL 全 error, WARN 全 warn)

    AKB 不可用时 (路径不在 / 进程崩 / json 没生成) 返回空 dict, 报告 stderr.
    Web 端拿到空 dict 时, 默认全部"通过 (AKB 不可用)", 进 build 阶段
    (然后让真编译挂时再失败). 为啥不硬卡: 这是 web-AKB 集成的容错.
    """
    out: Dict[str, List[Violation]] = {}
    if not akb_repo.is_dir() or not (akb_repo / "tools" / "check_hack.py").is_file():
        return out, f"AKB repo 不可用: {akb_repo}"

    json_out = uploads_dir / ".akb_check.json"
    if json_out.exists():
        json_out.unlink()

    # 包 bash + source CANN env (否则容器 import torch 触发 torch_npu 自动加载,
    # 找不到 libhccl.so). 同时 export TORCH_DEVICE_BACKEND_AUTOLOAD=0 双保险.
    cann_set_env = os.environ.get(
        "CANN_SET_ENV", "/usr/local/Ascend/ascend-toolkit/set_env.sh",
    )
    cmd_str = (
        f"source {cann_set_env} 2>/dev/null; "
        f"export TORCH_DEVICE_BACKEND_AUTOLOAD=0; "
        f"cd {akb_repo} && "
        f"{python_exe} {akb_repo}/tools/check_hack.py "
        f"{uploads_dir} --json-output {json_out}"
    )
    try:
        proc = subprocess.run(
            ["bash", "-c", cmd_str],
            capture_output=True, text=True, timeout=timeout,
        )
        raw_stdout = proc.stdout + "\n--- stderr ---\n" + proc.stderr
    except subprocess.TimeoutExpired as e:
        return out, f"AKB check timeout after {timeout}s\nstdout: {e.stdout}\nstderr: {e.stderr}"
    except Exception as e:
        return out, f"AKB check exec failed: {type(e).__name__}: {e}"

    if not json_out.is_file():
        return out, f"AKB check json output not produced\n{raw_stdout}"

    try:
        data = json.loads(json_out.read_text())
    except Exception as e:
        return out, f"AKB check json parse failed: {e}\n{raw_stdout}"

    for op_name, info in (data.get("ops") or {}).items():
        violations: List[Violation] = []
        overall = info.get("overall", "ERROR")
        if overall == "PASS" or overall == "SKIP":
            # 通过的 op (含 SKIP=参考缺失也算通过, 不阻拦), 不报 violation
            # SKIP 的 op 评测器跑不动, 但我们仍让它进 build, 让 build 自己挂
            out[op_name] = []
            continue
        # FAIL / ERROR: 把 issues 都转成 Violation
        # AKB issue 字符串带 [warn] 前缀的是 warn 级 (跟 forward 区分一致)
        for issue in info.get("issues", []):
            sev = "warn" if "[warn]" in issue else "error"
            # 用 'akb.<overall>' 作 rule_id, msg 直接是 AKB 给的 issue 字符串
            violations.append(Violation(
                rule_id=f"akb.{overall}",
                severity=sev,
                msg=issue,
            ))
        if not violations and info.get("note"):
            # ERROR 但没 issues 时, 把 note 当 msg
            violations.append(Violation(
                rule_id=f"akb.{overall}",
                severity="error",
                msg=info["note"],
            ))
        out[op_name] = violations
    return out, raw_stdout


def has_blocking_error(violations: List[Violation]) -> bool:
    """是否存在 error 级别违规 (会阻止进 build)."""
    return any(v.severity == "error" for v in violations)
