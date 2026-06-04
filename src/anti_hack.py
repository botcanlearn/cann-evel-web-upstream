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

def _op_from_src_path(src_path: str) -> str:
    """从 src_path 推算子名: `<sigmoid.txt>` / `/path/sigmoid.txt` → `sigmoid`."""
    base = os.path.basename(src_path.strip("<>").strip())
    if base.endswith(".txt"):
        base = base[:-4]
    return base


# torch schema: `m.def("<func_name>(...args...) -> ...")` —— 库名固定 cann_bench,
# 算子名在 m.def 内。允许 def 后到首个 " 之间有空白/换行。
_MDEF_RE = re.compile(r'm\s*\.\s*def\s*\(\s*"\s*([A-Za-z_]\w*)\s*\(')


def func_name_from_plugin(plugin_src: str) -> str | None:
    """从 plugin 的 torch schema 抽 schema 函数名, 抽不到返回 None。

    这是 proto.yaml schema 被模型逐字抄进 `m.def(...)` 的那条, 也是 cann-bench
    注册 / 匹配算子的权威名字。**它是落盘目录、文件名、自动生成 cmake 的唯一命名
    来源** —— 不要再用 `.txt` 文件名 (slug), 否则 slug (如 `argmax`) 与 schema 名
    (如 `arg_max`) 一旦劈叉, 模型按 schema 名写的 CMakeLists 就找不到按 slug 落盘
    的源文件 (CMake configure fail)。仅适用于 cann_bench 格式 (plugin_src 存在)。
    """
    m = _MDEF_RE.search(plugin_src or "")
    return m.group(1) if m else None


def parse_txt(content: str, src_path: str = "<txt>") -> Tuple[Dict[str, str], str]:
    """Exec 一段 .txt, 自动识别格式, 返回 (parts_dict, format_tag).

    format_tag in {"cann_bench", "mkb"}.

    cann-bench 2-string: 只交 kernel_src + plugin_src (无 launch_h_src) 时, 由
    template_gen 从 kernel 抽取 launch_h_src + 按算子名生成 cmake_src, 补全成 4 段
    返回 (parts 含全 4 段, "cann_bench")。算子名取自 src_path 的文件名。
    """
    ns: dict = {}
    try:
        exec(compile(content, src_path, "exec"), ns, ns)
    except Exception as e:
        raise ValueError(f"exec failed: {type(e).__name__}: {e}") from e

    has_mkb = "project_json_src" in ns and "model_src" in ns
    has_cb  = "plugin_src" in ns and "launch_h_src" in ns
    # 2-string: kernel + plugin, 无 launch_h (cmake 有没有都重新生成), 非 mkb
    has_cb_2s = ("kernel_src" in ns and "plugin_src" in ns
                 and "launch_h_src" not in ns and not has_mkb)
    if has_cb_2s:
        for v in ("kernel_src", "plugin_src"):
            if not isinstance(ns[v], str):
                raise ValueError(f"{v} 不是 string (got {type(ns[v]).__name__})")
        try:
            from . import template_gen
        except ImportError:  # 平铺导入 (测试/脚本) 兜底
            import template_gen
        # 命名唯一来源 = schema func_name (m.def), 而非 .txt slug —— 保证自动生成的
        # cmake 引用的文件名和后续落盘的文件名一致。抽不到才回退 slug。
        op = func_name_from_plugin(ns["plugin_src"]) or _op_from_src_path(src_path)
        try:
            parts = template_gen.complete_4string(op, ns["kernel_src"], ns["plugin_src"])
        except template_gen.TemplateGenError as e:
            raise ValueError(f"2-string 模板补全失败: {e}") from e
        return (parts, "cann_bench")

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
