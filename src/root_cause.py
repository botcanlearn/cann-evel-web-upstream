"""L1 根因分类 — 规则化, 零成本永远跑.

从编译/运行错误文本里抓"已知错误模式", 返回 (root_cause, first_error).
是 L2 AI 归因 (analyse_op_error.py) 的免费基础: 大部分场景规则化就够,
真复杂的疑难才掏 LLM 钱.

ROOT_CAUSE_PATTERNS 是 (label, [substring_patterns]) 二元组列表, 按
优先级匹配. 命中即返回最具体的一条;都没命中再 fallback 取第一个含
'error:' 的行当 first_error.

接口:
  extract_root_cause(err_text) -> (root_cause, first_error)

集成点: eval_runner._eval_cann_bench / _eval_mkb 的 compile_fail / 顶级
失败分支调一下, 把结果塞进 op record 的 root_cause/first_error 字段.
"""
from __future__ import annotations

from typing import List, Tuple


# 来源: 前任 cann-evel-web-test/worker.py:ROOT_CAUSE_PATTERNS (压缩失败案例统计)
# 顺序敏感 — 越具体的规则放越前面
ROOT_CAUSE_PATTERNS: List[Tuple[str, List[str]]] = [
    ("Python语法错误", [
        "unterminated string literal",
        "invalid decimal literal",
        "invalid syntax",
        "Error in generated code",
    ]),
    ("host shape API误用", [
        "has no member named 'GetDim'",
        "has no member named 'GetShape'",
        "has no member named 'GetOriginShape'",
        "has no member named 'RemoveDim'",
        "no matching function for call to 'gert::Shape::Shape'",
        "does not name a type",
    ]),
    ("kernel AscendC API不存在", [
        "no member named 'Conv2D' in namespace 'AscendC'",
        "no member named 'Conv3d' in namespace 'AscendC'",
        "no member named 'MatMul' in namespace 'AscendC'",
        "no member named 'ConvTranspose3d' in namespace 'AscendC'",
        "no type named 'Conv2DBackpropInputDesc' in namespace 'AscendC'",
        "no matching function for call to 'Conv2D'",
    ]),
    ("host attr/tensor API误用", [
        "no matching function for call to 'gert::Tensor::GetData'",
        "invalid conversion from 'const int64_t*'",
        "has no member named 'GetAttrByName'",
        "has no member named 'GetAttrAsInt'",
        "has no member named 'GetInputOriginShape'",
    ]),
    ("AscendC dtype 不支持", [
        # cann-bench 路径常见: AscendC::Sigmoid/Exp 不支持 bf16 等
        "Failed to check dtype in",
        "current api support dtype combination",
        "static assertion failed due to requirement 'SupportType",
    ]),
    ("kernel C++实现错误", [
        "use of undeclared identifier 'DTYPE_Z'",
        "use of undeclared identifier 'DTYPE",
        "too few template arguments for class template 'TQue'",
        "was not declared in this scope",
        "member reference base type",
    ]),
    ("host注册/命名空间错误", [
        "'InferShape' is not a member of 'ge'",
        "'graphStatus' in namespace 'optiling::ge' does not name a type",
    ]),
    ("tiling数据/头文件错误", [
        "was not declared in this scope; did you mean",
        "'TilingData' has no member named 'set_",
        "redefinition of",
        "fatal error:",
        "No such file or directory",
        "'END_TILING_DATA_FIELD_DEF' does not name a type",
    ]),
    ("op JSON/元数据非法", [
        "FATAL_ERROR,get op name failed",
        "Failed to load json file",
        "Expecting value:",
    ]),
    ("Torch扩展接口不兼容", [
        "'kNPU' is not a member of 'at'",
        "INVALID TYPE: float is not supported",
        "no matching function for call to 'at::Tensor::reshape'",
        "TORCH_LIBRARY_FRAGMENT",
    ]),
    ("环境/依赖缺失", [
        "No module named",
        "ModuleNotFoundError",
        "command not found",
        "ImportError",
    ]),
    ("生成器返回None", [
        "write() argument must be str, not None",
    ]),
    ("连锁错误过多", [
        "fatal error: too many errors emitted",
    ]),
    ("构建Exit无细节", [
        "Exit Code:",
    ]),
]


def extract_root_cause(err_text: str) -> Tuple[str, str]:
    """从错误文本提取 (根因 label, 首错行).

    Args:
        err_text: 任意错误文本 (cann-bench compile_round_*.log 内容、MKB
                  raw.compile_info、subprocess stderr 等都行)

    Returns:
        (root_cause, first_error) — 如:
          ("Python语法错误", "  File '...', line 3: unterminated string literal")
          ("环境/依赖缺失", "ModuleNotFoundError: No module named 'build'")
          ("无细节", "") 当 err_text 空
          ("其他低频错误", "<第一行 error: ...>") 没命中任何已知模式时
    """
    if not err_text:
        return "无细节", ""

    err_lower = err_text.lower()
    for root_cause, patterns in ROOT_CAUSE_PATTERNS:
        for pattern in patterns:
            if pattern.lower() in err_lower:
                # 拿包含 pattern 的具体一行做 first_error
                for line in err_text.splitlines():
                    if pattern.lower() in line.lower():
                        return root_cause, line.strip()[:200]
                return root_cause, pattern

    # 未命中已知模式, 尝试抓第一个含 error 的行
    for line in err_text.splitlines():
        low = line.lower()
        if "error:" in low or "runtimeerror" in low or "fatal" in low:
            return "其他低频错误", line.strip()[:200]

    return "其他低频错误", err_text.strip().splitlines()[0][:200] if err_text.strip() else ""
