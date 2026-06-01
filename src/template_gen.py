"""cann-bench 2-string → 4-string 模板补全.

cann-bench 评测需要 4 段 C++ (kernel_src / launch_h_src / plugin_src / cmake_src),
其中 2 段是冗余/纯样板, 可由另 2 段 + 算子名自动生成, 让模型只写核心 2 段:

  模型写: kernel_src (计算 + extern "C" launch 入口 + tiling 定义)
          plugin_src (torch schema + meta 形状 + npu dispatch)
  自动生成: cmake_src    ← 算子名套样板 (register_direct_launch_op)
            launch_h_src ← 从 kernel_src 抽取 launch/tiling 声明 (本就和 kernel 冗余)

launch_h 之所以能从 kernel 抽: kernel 走 bisheng、plugin 走 g++ 分开编译, launch_h
只是两者间的共享声明头, kernel 里已用 `extern "C"` 定义了全部 launch 函数 +
`calc_<op>_tiling_params`, launch_h 不过是它们的声明 + include guard + 便利宏。

接口:
  gen_cmake(op)                  → cmake_src
  gen_launch_h(op, kernel_src)   → launch_h_src  (抽取失败抛 TemplateGenError)
  complete_4string(op, kernel_src, plugin_src) → 4-string dict (供 assemble_cb 用)
"""
from __future__ import annotations

import re
import subprocess
from typing import Dict, List, Tuple


class TemplateGenError(ValueError):
    """launch_h 抽取失败 (kernel 未按 launch_<op>_kernel_<dtype> / calc_<op>_tiling_params 约定写)."""


# ---------------- cmake (纯算子名样板) ---------------- #

_CMAKE_TMPL = """\
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------------------------------------

# {op} 算子自注册 (cmake_src 由评测模板自动生成)

# Kernel源文件(bisheng编译)
set({OP}_KERNEL_SRCS
    ${{CMAKE_CURRENT_SOURCE_DIR}}/op_kernel/{op}_kernel.cpp
)

# Plugin源文件(g++编译)
set({OP}_PLUGIN_SRCS
    ${{CMAKE_CURRENT_SOURCE_DIR}}/op_plugin/{op}_plugin.cpp
)

# 注册到全局列表
register_direct_launch_op(
    "${{{OP}_KERNEL_SRCS}}"
    op_kernel
    "${{{OP}_PLUGIN_SRCS}}"
    op_kernel
    "--npu-arch=dav-2201"
)
"""


def gen_cmake(op: str) -> str:
    return _CMAKE_TMPL.format(op=op, OP=op.upper())


# ---------------- launch_h (从 kernel 抽取声明) ---------------- #

def _strip_comments(src: str) -> str:
    """剥掉 C/C++ 注释 (// 与 /* */), 保留字符串/字符字面量与行数。

    抽取签名前必须先剥注释: 否则注释里的 `;}{` 会被当成语句边界 (返回类型回退停错),
    注释文本也会泄漏进生成的声明 (如 `// ...910C UB; fp16/bf16...` 里的分号 + 文本)。
    """
    out: List[str] = []
    i, n = 0, len(src)
    state = "code"  # code | line | block | string | char
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"; out.append(" "); i += 2; continue
            if c == "/" and nxt == "*":
                state = "block"; out.append(" "); i += 2; continue
            if c == '"':
                state = "string"; out.append(c); i += 1; continue
            if c == "'":
                state = "char"; out.append(c); i += 1; continue
            out.append(c); i += 1; continue
        if state == "line":
            if c == "\n":
                state = "code"; out.append("\n")
            i += 1; continue
        if state == "block":
            if c == "*" and nxt == "/":
                state = "code"; out.append(" "); i += 2; continue
            out.append("\n" if c == "\n" else " "); i += 1; continue
        # string / char: 原样保留, 处理转义
        out.append(c)
        if c == "\\" and i + 1 < n:
            out.append(src[i + 1]); i += 2; continue
        if (state == "string" and c == '"') or (state == "char" and c == "'"):
            state = "code"
        i += 1
    return "".join(out)


def _preprocess_kernel(kernel_src: str) -> str:
    """过 C 预处理器: 展开宏 (含 X-macro 批量生成的 launch 函数) + 剥注释, 供签名抽取。

    去掉 #include 行 (避免 gcc 拉缺失头报错), 保留 #define/#ifndef 等 (X-macro 靠它们);
    gcc -E -P 只做宏展开/去注释, 不 type-check, 所以缺类型也能成功。
    gcc 不可用 / 非零退出 / 空输出 → 回退 _strip_comments (至少把注释处理掉, 保证不退化)。
    """
    no_inc = "\n".join(
        "" if ln.lstrip().startswith("#include") else ln
        for ln in kernel_src.splitlines()
    )
    try:
        proc = subprocess.run(
            ["gcc", "-x", "c++", "-E", "-P", "-nostdinc", "-"],
            input=no_inc, capture_output=True, text=True, timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return _strip_comments(kernel_src)


def _match_paren(src: str, open_idx: int) -> int:
    """src[open_idx] == '(', 返回匹配 ')' 的下标; 不匹配返 -1."""
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _extract_launch_decls(op: str, kernel_src: str) -> List[Tuple[str, str]]:
    """抽取 kernel 里所有 `void launch_<op>_kernel_<dtype>(...)` 定义的签名。

    返回 [(dtype_suffix, "void launch_..._<dtype>(<params>)"), ...]。
    """
    out: List[Tuple[str, str]] = []
    seen = set()
    pat = re.compile(r"\bvoid\s+(launch_%s_kernel_(\w+))\s*\(" % re.escape(op))
    for m in pat.finditer(kernel_src):
        fname, dtype = m.group(1), m.group(2)
        if fname in seen:
            continue
        open_idx = kernel_src.index("(", m.end() - 1)
        close_idx = _match_paren(kernel_src, open_idx)
        if close_idx < 0:
            continue
        params = kernel_src[open_idx + 1:close_idx].strip()
        # 折叠多余空白成单空格 (声明排版整洁, 不影响语义)
        params = re.sub(r"\s+", " ", params)
        seen.add(fname)
        out.append((dtype, f"void {fname}({params})"))
    return out


def _extract_tiling_decl(op: str, kernel_src: str) -> str:
    """抽取 `<ret> calc_<op>_tiling_params(<params>)` 的签名 (返回带末尾 ; 的声明)。"""
    name = f"calc_{op}_tiling_params"
    m = re.search(r"\b%s\s*\(" % re.escape(name), kernel_src)
    if not m:
        raise TemplateGenError(
            f"kernel_src 里找不到 `{name}(...)` 定义 — "
            f"tiling 函数必须按 `calc_{op}_tiling_params` 命名 (launch_h 靠它生成)")
    open_idx = kernel_src.index("(", m.end() - 1)
    close_idx = _match_paren(kernel_src, open_idx)
    if close_idx < 0:
        raise TemplateGenError(f"`{name}` 参数列表括号不匹配")
    params = re.sub(r"\s+", " ", kernel_src[open_idx + 1:close_idx].strip())
    # 往前找返回类型: 从 name 起点回退到上一个语句边界 (; } { 或开头)
    start = m.start()
    bpos = max(kernel_src.rfind(ch, 0, start) for ch in ";}{")
    ret = kernel_src[bpos + 1:start]
    # 先剥注释再折叠空白: 否则函数前的 `//` 行注释会被折成一行, 把整个声明注释掉
    # (导致 plugin 编译期报 calc_..._tiling_params undeclared)。
    ret = re.sub(r"/\*.*?\*/", " ", ret, flags=re.S)   # 块注释
    ret = re.sub(r"//[^\n]*", " ", ret)                # 行注释
    ret = re.sub(r"\s+", " ", ret).strip()
    if not ret:
        raise TemplateGenError(f"`{name}` 取不到返回类型 (前面紧邻语句边界?)")
    return f"{ret} {name}({params});"


def _param_names(params: str) -> List[str]:
    """从参数列表取每个参数的形参名 (尾部标识符), 用于生成便利宏。"""
    names: list[str] = []
    for p in params.split(","):
        idents = re.findall(r"[A-Za-z_]\w*", p)
        if idents:
            names.append(idents[-1])
    return names


def gen_launch_h(op: str, kernel_src: str) -> str:
    """从 kernel_src 生成 launch_h_src。抽取失败抛 TemplateGenError。

    先过预处理器 (展开 X-macro 生成的 launch + 剥注释) 再抽取; gcc 不可用则回退剥注释。
    """
    clean = _preprocess_kernel(kernel_src)
    launches = _extract_launch_decls(op, clean)
    if not launches:
        raise TemplateGenError(
            f"kernel_src 里找不到任何 `void launch_{op}_kernel_<dtype>(...)` — "
            f"launch 入口必须用 extern \"C\" 按此命名 (launch_h 靠它生成)")
    tiling_decl = _extract_tiling_decl(op, clean)
    guard = f"{op.upper()}_LAUNCH_H"

    lines: List[str] = [
        "/* launch_h_src — 由评测模板从 kernel_src 自动抽取生成 (声明头) */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <cstdint>",
        "#include <tuple>",
        "",
        "#ifndef GM_ADDR",
        "#define GM_ADDR void*",
        "#endif",
        "",
        "// Tiling function declaration",
        tiling_decl,
        "",
        "// Launch function declarations",
        'extern "C" {',
    ]
    for _dtype, sig in launches:
        lines.append(f"{sig};")
    lines.append("}")
    lines.append("")
    lines.append("// Convenience macros for API layer")
    for dtype, sig in launches:
        # sig 形如 'void launch_<op>_kernel_<dtype>(<params>)'
        open_idx = sig.index("(")
        params = sig[open_idx + 1:sig.rindex(")")]
        argnames = _param_names(params)
        macro = f"{op.upper()}_KERNEL_LAUNCH_{dtype.upper()}"
        fname = f"launch_{op}_kernel_{dtype}"
        arglist = ", ".join(argnames)
        lines.append(f"#define {macro}({arglist}) \\")
        lines.append(f"    {fname}({arglist})")
    lines.append("")
    lines.append(f"#endif // {guard}")
    return "\n".join(lines) + "\n"


# ---------------- 总入口 ---------------- #

def check_plugin_covered(op: str, plugin_src: str, launch_h_src: str) -> None:
    """校验 plugin 用到的 launch 宏/函数 + tiling 都被生成的 launch_h 提供。

    防"部分抽取"(如 kernel 用 X-macro 生成部分 launch 函数, 文本抽取漏掉) 留到
    编译期才暴露 — 这里直接抛 TemplateGenError 清晰拒绝。
    """
    used_macros = set(re.findall(r"\b(%s_KERNEL_LAUNCH_\w+)\b" % re.escape(op.upper()), plugin_src))
    used_funcs = set(re.findall(r"\b(launch_%s_kernel_\w+)\b" % re.escape(op), plugin_src))
    gen_macros = set(re.findall(r"#define\s+(%s_KERNEL_LAUNCH_\w+)" % re.escape(op.upper()), launch_h_src))
    gen_funcs = set(re.findall(r"\b(launch_%s_kernel_\w+)\b" % re.escape(op), launch_h_src))
    miss_macros = used_macros - gen_macros
    miss_funcs = used_funcs - gen_funcs
    problems = []
    if miss_macros:
        problems.append(f"plugin 用了宏 {sorted(miss_macros)} 但 launch_h 没生成 "
                        f"(对应 launch 函数没在 kernel 里字面定义? 不要用预处理器宏生成 launch)")
    if miss_funcs:
        problems.append(f"plugin 调了 {sorted(miss_funcs)} 但 launch_h 没声明 "
                        f"(kernel 必须字面 `extern \"C\" void {{name}}(...)` 定义这些函数)")
    if f"calc_{op}_tiling_params" in plugin_src and f"calc_{op}_tiling_params" not in launch_h_src:
        problems.append(f"plugin 调了 calc_{op}_tiling_params 但 kernel 里没找到其定义")
    if problems:
        raise TemplateGenError("; ".join(problems))


def complete_4string(op: str, kernel_src: str, plugin_src: str) -> Dict[str, str]:
    """2-string (kernel + plugin) + 算子名 → 完整 4-string dict。

    抛 TemplateGenError 时上层应作为提交校验失败回给用户 (kernel 没按约定写)。
    """
    launch_h = gen_launch_h(op, kernel_src)
    check_plugin_covered(op, plugin_src, launch_h)
    return {
        "kernel_src": kernel_src,
        "launch_h_src": launch_h,
        "plugin_src": plugin_src,
        "cmake_src": gen_cmake(op),
    }
