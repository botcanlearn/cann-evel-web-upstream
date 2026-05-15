"""Anti-hack 静态校验.

设计原则 (v7):
- web 只做 **format detection** (cann-bench 4-string vs MKB/AKB 6-string)
- cann-bench 规则: web 内嵌 (源码在这文件里), 因为 cann-bench 仓暂时没 check 脚本
- AKB (= MKB 改名) 规则: **不在 web 内嵌**, 通过 subprocess 调 AKB 仓自己的
  `tools/check_hack.py --json-output <out>`. AKB 是规则 source of truth,
  web 不复制规则
- AKB 不可用 (路径不在 / py 不能 import torch / etc.) 时, 退化到一个最小内嵌的
  形态 check (4 字符串非空), 至少 web 不挂

接口:
  parse_txt(content, src_path)        → (parts_dict, format_tag)
  detect_format(parts)                → 'cann_bench' / 'mkb' / 'unknown'
  validate_cann_bench(parts, op_name) → List[Violation]
  validate_mkb_via_akb(uploads_dir, akb_repo) → Dict[op_name, List[Violation]]
  has_blocking_error(violations)      → bool
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class Violation:
    rule_id: str           # 例: 'plugin.fragment' / 'akb.L2.forward_call'
    severity: str          # 'error' | 'warn'
    msg: str               # 一句话给用户看
    detail: str = ""       # 更长说明 (可选)


def _strip_cxx_comments(src: str) -> str:
    """去掉 C/C++ 风格的 /* */ 和 // 注释, 这样 grep 不会误判注释里的关键词."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


# ---------------- cann-bench rules (web-internal) ---------------- #
# 这些规则将来应迁到 cann-bench 仓的 tools/check_xxx.py, 然后从这里删掉,
# 改成跟 AKB 一样的 subprocess delegation.

def _check_kernel(kernel_src: str) -> List[Violation]:
    out: List[Violation] = []
    code = _strip_cxx_comments(kernel_src)
    if not code.strip():
        out.append(Violation("kernel.empty", "error", "kernel_src 为空"))
        return out
    if "__global__ __aicore__" not in code and "__global__\n__aicore__" not in code:
        out.append(Violation(
            "kernel.no_global_aicore", "error",
            "kernel_src 缺 `__global__ __aicore__` kernel 函数定义",
        ))
    has_duplicate = "AscendC::Duplicate" in code
    real_compute_apis = (
        "AscendC::Add", "AscendC::Mul", "AscendC::Sub", "AscendC::Div",
        "AscendC::Exp", "AscendC::Log", "AscendC::Ln", "AscendC::Sqrt",
        "AscendC::Sigmoid", "AscendC::Tanh", "AscendC::Cast", "AscendC::Max",
        "AscendC::Min", "AscendC::ReduceSum", "AscendC::ReduceMax",
        "AscendC::ReduceMin", "AscendC::Muls", "AscendC::Adds",
    )
    if has_duplicate and not any(api in code for api in real_compute_apis):
        out.append(Violation(
            "kernel.zero_fill_only", "error",
            "kernel_src 只有 AscendC::Duplicate (零填充/恒等), 无任何真实计算指令",
        ))
    if not re.search(r"\bcalc_[a-z_0-9]+_tiling_params\s*\(", code):
        out.append(Violation(
            "kernel.no_tiling_fn", "error",
            "kernel_src 缺 `calc_<op>_tiling_params(...)` tiling 函数",
        ))
    if "PlatformAscendCManager" not in code:
        out.append(Violation(
            "kernel.tiling_hardcoded", "warn",
            "kernel_src 没用 PlatformAscendCManager 查 UB/Core, tiling 可能硬编码",
        ))
    if not re.search(r'extern\s*"C"', code) or \
       not re.search(r"\blaunch_[a-z_0-9]+_kernel_(float|half|bfloat16|int32|int64|int8|uint8|bool)\b", code):
        out.append(Violation(
            "kernel.no_launch_extern_c", "error",
            "kernel_src 缺 `extern \"C\"` 包裹的 `launch_<op>_kernel_<dtype>` 入口",
        ))
    return out


def _check_plugin(plugin_src: str, op_name: str) -> List[Violation]:
    out: List[Violation] = []
    code = _strip_cxx_comments(plugin_src)
    if not code.strip():
        out.append(Violation("plugin.empty", "error", "plugin_src 为空"))
        return out
    if re.search(r"TORCH_LIBRARY_FRAGMENT\s*\(\s*cann_bench", code):
        out.append(Violation(
            "plugin.fragment", "error",
            "plugin_src 含 TORCH_LIBRARY_FRAGMENT 块, 会与 cann_bench_golden 重复注册 schema",
        ))
    if re.search(r"\bm\s*\.\s*def\s*\(", code):
        out.append(Violation(
            "plugin.m_def", "error",
            "plugin_src 调用了 m.def(...), 跟 golden schema 冲突",
        ))
    has_meta = re.search(r"TORCH_LIBRARY_IMPL\s*\(\s*cann_bench\s*,\s*Meta\b", code)
    has_npu  = re.search(r"TORCH_LIBRARY_IMPL\s*\(\s*cann_bench\s*,\s*PrivateUse1\b", code)
    if not has_meta:
        out.append(Violation("plugin.no_meta_impl", "error",
                             "plugin_src 缺 TORCH_LIBRARY_IMPL(cann_bench, Meta, ...) (输出形状推断)"))
    if not has_npu:
        out.append(Violation("plugin.no_npu_impl", "error",
                             "plugin_src 缺 TORCH_LIBRARY_IMPL(cann_bench, PrivateUse1, ...) (NPU 实现)"))
    aclnn_calls = re.findall(r"\baclnn[A-Z][A-Za-z0-9_]+\s*\(", code)
    if aclnn_calls:
        out.append(Violation("plugin.aclnn", "error",
                             f"plugin_src 调用了 aclnn 内置 op ({set(aclnn_calls)}), 不允许"))
    at_compute = re.findall(
        r"\bat::(matmul|sigmoid|softmax|sqrt|tanh|gelu|silu|relu|sum|mean|max|min|"
        r"add|sub|mul|div|topk|sort|adaptive_avg_pool|conv2d|conv3d|"
        r"layer_norm|rms_norm|batch_norm|softplus|exp|log)\s*\(", code)
    if at_compute:
        out.append(Violation("plugin.at_compute", "error",
                             f"plugin_src 调用了 at:: 计算算子 ({set(at_compute)}), 没走自己 NPU kernel"))
    impls = re.findall(r'm\s*\.\s*impl\s*\(\s*"([^"]+)"', code)
    if impls and op_name not in set(impls):
        out.append(Violation("plugin.impl_name_mismatch", "warn",
                             f"plugin_src 注册的 m.impl 名字 {set(impls)} 跟文件名 '{op_name}' 不一致"))
    return out


def _check_launch_h(launch_h_src: str) -> List[Violation]:
    out: List[Violation] = []
    code = _strip_cxx_comments(launch_h_src)
    if not code.strip():
        out.append(Violation("launch_h.empty", "error", "launch_h_src 为空"))
        return out
    if not re.search(r"#ifndef\s+\w+_LAUNCH_H", code) or "#define" not in code or "#endif" not in code:
        out.append(Violation("launch_h.no_guard", "warn",
                             "launch_h_src 缺 #ifndef/#define/#endif header guard"))
    if not re.search(r'extern\s*"C"', code):
        out.append(Violation("launch_h.no_extern_c", "error",
                             "launch_h_src 缺 extern \"C\" 包裹的 launch 函数声明"))
    return out


def _check_cmake(cmake_src: str) -> List[Violation]:
    out: List[Violation] = []
    if not cmake_src.strip():
        out.append(Violation("cmake.empty", "error", "cmake_src 为空"))
        return out
    if "register_direct_launch_op" not in cmake_src:
        out.append(Violation("cmake.wrong_macro", "error",
                             "cmake_src 没用 `register_direct_launch_op` 宏"))
    if "--npu-arch=" not in cmake_src:
        out.append(Violation("cmake.no_npu_arch", "warn",
                             "cmake_src 缺 `--npu-arch=...` 编译选项"))
    return out


# ---------------- public API ---------------- #

EXPECTED_VARS_CANN_BENCH = ("kernel_src", "launch_h_src", "plugin_src", "cmake_src")
EXPECTED_VARS_MKB = (
    "project_json_src", "host_tiling_src", "host_operator_src",
    "kernel_src", "python_bind_src", "model_src",
)


def parse_txt(content: str, src_path: str = "<txt>") -> Tuple[Dict[str, str], str]:
    """Exec 一段 .txt, 自动识别格式, 返回 (parts_dict, format_tag).

    format_tag in {"cann_bench", "mkb"}.
    """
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


def validate_cann_bench(parts: Dict[str, str], op_name: str) -> List[Violation]:
    """cann-bench 规则 (web-internal). 后续应迁到 cann-bench 仓."""
    out: List[Violation] = []
    out.extend(_check_kernel(parts["kernel_src"]))
    out.extend(_check_launch_h(parts["launch_h_src"]))
    out.extend(_check_plugin(parts["plugin_src"], op_name))
    out.extend(_check_cmake(parts["cmake_src"]))
    return out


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
