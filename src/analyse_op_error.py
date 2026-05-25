#!/usr/bin/env python3
"""Analyse AscendC kernel-generation result.json and emit md + html reports.

用法：
  python analyse_op_error.py <path/to/result.json> [--workers N] [--ai-timeout S]
                              [--no-ai] [--max-ai-ops N] [--out-dir DIR]
                              [--model MODEL]

针对结果 JSON 中每个 op 独立分析其 compile/correctness/performance。
仅 compile 失败时，独立调用 Claude Agent SDK 智能解析编译报错；其它失败模式
（Output mismatch / Timeout fault / Unknown fault / Runtime fault）只做规则化
标注，不调 AI（节省时间，且这些场景仅凭 result.json 信息不足以推断）。

产物（与 result.json 同目录、同 basename）：
  <basename>.report.md    供命令行/PR diff 阅读
  <basename>.report.html  默认折叠各 op 详情，方便多份报告对比

设计要点：
* 按 op name 字典序遍历，保证不同次运行的报告可逐行 diff。
* 每个 op 用独立的 SDK query() 调用，AI 上下文之间不串话。
* 顶部硬编码 IS_SANDBOX=1，使 SDK 跳过权限确认环节，可纯自动跑。
"""

from __future__ import annotations

import os

# 必须早于 claude_agent_sdk 的 import：让 SDK 子进程认为运行在沙箱环境，
# 跳过权限/网络等交互式确认。
os.environ.setdefault("IS_SANDBOX", "1")

import argparse
import asyncio
import html
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    CLIConnectionError,
    CLIJSONDecodeError,
    CLINotFoundError,
    ClaudeAgentOptions,
    ProcessError,
    ResultMessage,
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)


# ============================================================================
# 数据模型
# ============================================================================


@dataclass
class OpAnalysis:
    op: str
    compiled: bool | None
    correctness: bool | None
    performance: dict | None
    hardware: str | None
    bucket: str          # OK / COMPILE_FAIL / CORR_MISMATCH / CORR_TIMEOUT / CORR_UNKNOWN / CORR_RUNTIME / UNKNOWN
    short_note: str      # 一行总结，列在 summary 表格里
    detail_md: str = ""  # 折叠区里的详细分析（compile-fail 来自 AI，其它本地规则生成）
    ai_called: bool = False
    ai_cost_usd: float = 0.0
    ai_duration_s: float = 0.0
    ai_error: str | None = None


# ============================================================================
# Bucketing — 把每个 op 归到一个分类
# ============================================================================


def bucket_op(info: dict) -> tuple[str, str]:
    """根据 result.json 一个 op 的字段，归类并给出一行短描述。

    返回 (bucket, short_note)。
    """
    compiled = info.get("compiled")
    correctness = info.get("correctness")
    perf = info.get("performance")
    ci = (info.get("compile_info") or "").strip()
    corr_info = (info.get("correctness_info") or "").strip()

    if compiled and correctness:
        if perf:
            return (
                "OK",
                f"通过；mean={perf.get('mean')} std={perf.get('std')} "
                f"n={perf.get('num_trials')}",
            )
        return "OK", "通过（无 performance 数据）"

    if compiled is False:
        # 编译失败 → 等待 AI 详细分析；short_note 给一个原始线索
        first_line = ci.splitlines()[0] if ci else "(no compile_info)"
        return "COMPILE_FAIL", f"编译失败；{first_line[:80]}"

    if correctness is False:
        # 进一步按 correctness_info 字符串细分
        ci_l = corr_info.lower()
        if "output mismatch" in ci_l:
            return "CORR_MISMATCH", "精度不一致（Output mismatch）"
        if "timeout fault" in ci_l:
            return "CORR_TIMEOUT", "运行超时（Timeout fault）"
        if "unknown fault" in ci_l:
            return "CORR_UNKNOWN", "未知 fault（Unknown fault）"
        # 兜底：把信息截一段当 note
        return "CORR_RUNTIME", f"运行时报错；{corr_info[:120]}"

    return "UNKNOWN", "状态字段缺失，无法判定"


# ============================================================================
# 非 AI 路径的详情：用一段固定 markdown 解释
# ============================================================================


_FALLBACK_DETAILS = {
    "OK": (
        "算子编译 + 精度均通过，且采集到了 performance 指标。无需进一步分析。"
    ),
    "CORR_MISMATCH": (
        "**Output mismatch** 表示 ModelNew 的输出与 Model 参考结果 `torch.allclose` "
        "对比失败（atol=1e-4, rtol=1e-4）。\n\n"
        "常见根因（仅凭 result.json 无法定位，需要看生成的 6 个源文件）：\n"
        "- 算法实现错误（如 reduce 维度、softmax 数值稳定性、循环边界）\n"
        "- 数据搬运 stride/offset 计算错误，导致写入/读取偏移\n"
        "- Tiling 与 kernel 的循环上界不一致\n"
        "- 类型转换误差累积（fp16 累加未升 fp32 等）\n\n"
        "建议：对照 reference/<category>/<op>.py 检查算法语义；"
        "或开启 `--debug` 在 host 侧对照较小 shape 打印中间张量。"
    ),
    "CORR_TIMEOUT": (
        "**Timeout fault** 表示执行超时被 watchdog 中断。光看 result.json "
        "无法分析出根因（既可能是死循环/同步丢失，也可能是 tiling 切得太碎导致 H2D 反复）。\n\n"
        "通常根因：\n"
        "- kernel 内 while 循环边界条件错误，写出死循环\n"
        "- `SetFlag` / `WaitFlag` / `PipeBarrier` 使用错误造成同步死锁\n"
        "- block_num × per-block 循环次数过大\n\n"
        "建议：先用极小 shape 走通，再放大；或加打印查看每个 block 实际处理范围。"
    ),
    "CORR_UNKNOWN": (
        "**Unknown fault**：运行时报错但未被分类到已知错误码。常见于 NPU 报错信息丢失或 "
        "kernel 内访问越界。该场景无法仅凭 result.json 推断。\n\n"
        "建议：用 `msnpureport` / dmesg 取设备侧日志，或开启 ATRACE/RUNTIME 详细日志重跑。"
    ),
    "CORR_RUNTIME": (
        "运行时报错（非 Output mismatch / Timeout / Unknown 的兜底类）。"
        "上方 short_note 列出了原始信息片段，常见包括：\n"
        "- `npuSynchronizeDevice ... NPU function error` → kernel 内存访问越界或非法指令\n"
        "- `LazySetDevice ... NPU function error` → 设备初始化/资源占用问题\n"
        "- `aclnnXxx or aclnnXxxGetWorkspaceSize ...` → aclnn 接口调用失败，"
        "通常是 host 侧 workspace/tiling 大小计算错误\n\n"
        "建议：拿到完整 NPU error code 后再做定位；此处仅凭 result.json 信息不足。"
    ),
    "UNKNOWN": (
        "result.json 中的字段不完整，可能是上一轮评测脚本中途异常。建议重新运行该 op。"
    ),
}


# ============================================================================
# AI 路径：每个 compile-fail op 独立调一次 SDK
# ============================================================================


_ANALYSIS_TOOL_QUALIFIED = "mcp__analysis__submit_analysis"


_SYSTEM_PREAMBLE = (
    "你是 AscendC 算子开发与 CANN 工具链专家。"
    "面对一份算子编译失败日志，你必须挑出**所有真实根因报错**，"
    "区分出**连锁/衍生错误**，并给出有可操作性的修复建议。"
    "回答必须通过 `submit_analysis` 工具一次性提交。"
)


_USER_PROMPT_TPL = """请独立分析下面这个 AscendC 算子的编译报错日志。算子名：`{op}`

要求：
1. 区分**真实错误**和**连锁/衍生错误**（例如 `ld.lld: cannot open ..._mix_aic_0.o` 通常只是前置编译错误的后果）。
2. 一条报错可能反映多个真实问题，不要漏。
3. 每条真实错误要附上：来源行号或文件:行、错误信息原文一行、相关源码片段（若日志包含）、根因解释（1-2 句）。
4. 修复建议要具体；如可能附上修复后的代码片段。

输出格式：通过 `submit_analysis` 工具提交一份**中文 markdown** 报告，包含以下结构（**严格按此层级**）：

### 真实错误清单
（按编号列出，每条用 4 级标题 `#### 错误 N: 一句话标题`，下面用 bullet 列出位置/原文/出错代码/根因）

### 连锁/衍生错误（可忽略）
（一行一条，注明它是哪个根因的衍生）

### 修复建议
（按编号对应上面的真实错误，给出修复方案；可贴 cpp 代码块）

### 总体定性
（一句话：根因类型 + 改动量级 trivial/local/global）

注意：
- 报告本身是分析，不要复制整段日志，只引用关键行。
- 简洁直接，不写背景介绍。

==================== 编译报错日志 BEGIN ====================
{compile_info}
==================== 编译报错日志 END ======================
"""


def _make_analysis_server(capture: dict[str, Any]):
    """Build a per-call MCP server whose `submit_analysis` writes the report
    markdown into `capture`. Fresh server per op = strict context isolation."""

    @tool(
        "submit_analysis",
        "Submit a final markdown analysis report. Call exactly once.",
        {"markdown": str},
    )
    async def submit_analysis(args: dict[str, Any]) -> dict[str, Any]:
        capture["markdown"] = args["markdown"]
        return {"content": [{"type": "text", "text": "ok"}]}

    return create_sdk_mcp_server(
        name="analysis",
        version="1.0.0",
        tools=[submit_analysis],
    )


async def analyse_compile_fail_with_ai(
    op: str,
    compile_info: str,
    *,
    timeout: float,
    model: str | None = None,
) -> tuple[str, float, float, str | None]:
    """Run one Claude Agent SDK query to analyse a single compile_info blob.

    Returns (markdown, cost_usd, duration_s, error_or_none). markdown is empty
    if the tool was never invoked (timeout / limit hit).
    """
    capture: dict[str, Any] = {}
    server = _make_analysis_server(capture)

    options = ClaudeAgentOptions(
        cwd=str(Path(__file__).parent),
        allowed_tools=[_ANALYSIS_TOOL_QUALIFIED],
        mcp_servers={"analysis": server},
        permission_mode="bypassPermissions",
        # 不依赖任何 .claude/skills；隔离避免无关 wiki/skill 副作用
        setting_sources=[],
        system_prompt=_SYSTEM_PREAMBLE,
        model=model,
    )

    prompt = _USER_PROMPT_TPL.format(op=op, compile_info=compile_info)

    raw_chunks: list[str] = []
    cost_usd = 0.0
    duration_s = 0.0
    error: str | None = None
    start = time.time()

    async def _drive() -> None:
        nonlocal cost_usd, duration_s, error
        async for msg in query(prompt=prompt, options=options):
            if isinstance(msg, AssistantMessage):
                for blk in msg.content:
                    if isinstance(blk, TextBlock):
                        raw_chunks.append(blk.text)
            elif isinstance(msg, ResultMessage):
                cost_usd = msg.total_cost_usd or 0.0
                duration_s = msg.duration_ms / 1000.0
                if msg.is_error and msg.errors:
                    error = "; ".join(msg.errors)

    try:
        await asyncio.wait_for(_drive(), timeout=timeout)
    except asyncio.TimeoutError:
        error = f"timeout after {timeout}s"
    except CLINotFoundError as e:
        error = f"CLINotFoundError: {e}"
    except (CLIConnectionError, CLIJSONDecodeError, ProcessError) as e:
        error = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"

    if duration_s == 0.0:
        duration_s = time.time() - start

    markdown = capture.get("markdown") or ""
    if not markdown and not error:
        # 模型没走 tool 调用，拿 stdout 做 fallback
        fallback = "".join(raw_chunks).strip()
        if fallback:
            markdown = (
                "_AI 未通过 `submit_analysis` 工具提交，以下为模型自由文本输出：_\n\n"
                + fallback
            )
        else:
            error = "no markdown produced and no stdout"

    return markdown, cost_usd, duration_s, error


# ============================================================================
# 主流程
# ============================================================================


async def _process_one(
    sem: asyncio.Semaphore,
    op: str,
    info: dict,
    *,
    use_ai: bool,
    ai_timeout: float,
    ai_budget: dict,  # {"left": int}（用于 --max-ai-ops 节流）
    model: str | None,
) -> OpAnalysis:
    bucket, note = bucket_op(info)
    res = OpAnalysis(
        op=op,
        compiled=info.get("compiled"),
        correctness=info.get("correctness"),
        performance=info.get("performance"),
        hardware=info.get("hardware"),
        bucket=bucket,
        short_note=note,
    )

    if bucket != "COMPILE_FAIL":
        res.detail_md = _FALLBACK_DETAILS.get(bucket, "")
        print(f"[{bucket}] {op} — {note}")
        return res

    compile_info = info.get("compile_info") or ""

    if not use_ai or ai_budget["left"] <= 0:
        res.detail_md = (
            "_（按命令行参数跳过 AI 分析；下面是原始 compile_info 节选）_\n\n"
            "```\n" + compile_info[:4000] + ("\n...[truncated]\n" if len(compile_info) > 4000 else "") + "```\n"
        )
        print(f"[COMPILE_FAIL/SKIP-AI] {op}")
        return res

    ai_budget["left"] -= 1
    async with sem:
        print(f"[AI START] {op} (compile_info_len={len(compile_info)})")
        markdown, cost, dur, err = await analyse_compile_fail_with_ai(
            op, compile_info, timeout=ai_timeout, model=model,
        )
    res.ai_called = True
    res.ai_cost_usd = cost
    res.ai_duration_s = dur
    res.ai_error = err
    if markdown:
        res.detail_md = markdown
    else:
        res.detail_md = (
            f"_AI 分析失败：{err or 'unknown'}_\n\n"
            "原始 compile_info（截断）：\n\n```\n"
            + compile_info[:4000]
            + ("\n...[truncated]\n" if len(compile_info) > 4000 else "")
            + "```\n"
        )
    print(
        f"[AI DONE ] {op} dur={dur:.1f}s cost=${cost:.4f} "
        f"err={err or '-'} md_len={len(markdown)}"
    )
    return res


async def _drive_all(
    items: list[tuple[str, dict]],
    *,
    use_ai: bool,
    ai_timeout: float,
    workers: int,
    max_ai_ops: int,
    model: str | None,
) -> list[OpAnalysis]:
    sem = asyncio.Semaphore(max(1, workers))
    budget = {"left": max_ai_ops if max_ai_ops > 0 else 10**9}
    tasks = [
        asyncio.create_task(_process_one(
            sem, op, info,
            use_ai=use_ai, ai_timeout=ai_timeout,
            ai_budget=budget, model=model,
        ))
        for op, info in items
    ]
    return await asyncio.gather(*tasks)


# ============================================================================
# 渲染：Markdown
# ============================================================================


_BUCKET_LABEL = {
    "OK":             "✅ OK",
    "COMPILE_FAIL":   "🛠 COMPILE_FAIL",
    "CORR_MISMATCH":  "🎯 CORR_MISMATCH",
    "CORR_TIMEOUT":   "⏱ CORR_TIMEOUT",
    "CORR_UNKNOWN":   "❓ CORR_UNKNOWN",
    "CORR_RUNTIME":   "💥 CORR_RUNTIME",
    "UNKNOWN":        "❔ UNKNOWN",
}


def _fmt_perf(perf: dict | None) -> str:
    if not perf:
        return "—"
    return (
        f"mean={perf.get('mean')} std={perf.get('std')} "
        f"min={perf.get('min')} max={perf.get('max')} "
        f"n={perf.get('num_trials')}"
    )


def render_markdown(
    src_path: Path,
    results: list[OpAnalysis],
    *,
    total_ai_cost: float,
    total_ai_dur: float,
    started_at: str,
) -> str:
    n_total = len(results)
    by_bucket: dict[str, int] = {}
    for r in results:
        by_bucket[r.bucket] = by_bucket.get(r.bucket, 0) + 1

    lines: list[str] = []
    lines.append(f"# AscendC 算子生成结果分析报告")
    lines.append("")
    lines.append(f"- 源文件：`{src_path}`")
    lines.append(f"- 生成时间：{started_at}")
    lines.append(f"- 算子总数：**{n_total}**")
    lines.append(
        "- 分桶："
        + "，".join(f"{_BUCKET_LABEL.get(k, k)} {v}" for k, v in sorted(by_bucket.items()))
    )
    lines.append(
        f"- AI 分析总耗时：{total_ai_dur:.1f}s；总成本：${total_ai_cost:.4f}"
    )
    lines.append("")
    lines.append("## 总览")
    lines.append("")
    lines.append("| Op | Bucket | Compiled | Correctness | Performance | 短描述 |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| `{r.op}` | {_BUCKET_LABEL.get(r.bucket, r.bucket)} "
            f"| {r.compiled} | {r.correctness} | {_fmt_perf(r.performance)} "
            f"| {r.short_note} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 逐 Op 详情（按字典序）")
    for r in results:
        lines.append("")
        lines.append(f"### `{r.op}` — {_BUCKET_LABEL.get(r.bucket, r.bucket)}")
        lines.append("")
        lines.append(f"- compiled: `{r.compiled}`")
        lines.append(f"- correctness: `{r.correctness}`")
        lines.append(f"- performance: {_fmt_perf(r.performance)}")
        lines.append(f"- hardware: `{r.hardware}`")
        if r.ai_called:
            lines.append(
                f"- AI: dur={r.ai_duration_s:.1f}s, cost=${r.ai_cost_usd:.4f}"
                + (f", error={r.ai_error}" if r.ai_error else "")
            )
        lines.append("")
        lines.append(r.detail_md or "_(无详细分析)_")
    return "\n".join(lines) + "\n"


# ============================================================================
# 渲染：HTML（每个 op 折叠；默认只显示三项关键指标）
# ============================================================================


_HTML_TPL = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>AscendC 算子分析报告 — {basename}</title>
<style>
body {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
        max-width: 1100px; margin: 24px auto; padding: 0 16px; color: #222;
        line-height: 1.55; }}
h1 {{ border-bottom: 2px solid #444; padding-bottom: 6px; }}
h2 {{ border-bottom: 1px solid #ccc; padding-bottom: 4px; margin-top: 32px; }}
.meta {{ background: #f7f7f7; padding: 10px 14px; border-radius: 6px; font-size: 14px; }}
.meta li {{ margin: 2px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left;
          vertical-align: top; }}
th {{ background: #fafafa; }}
tr.OK td             {{ background: #e9f7ef; }}
tr.COMPILE_FAIL td   {{ background: #fff1e6; }}
tr.CORR_MISMATCH td  {{ background: #fef9e7; }}
tr.CORR_TIMEOUT td   {{ background: #f4ecf7; }}
tr.CORR_UNKNOWN td   {{ background: #f0f0f0; }}
tr.CORR_RUNTIME td   {{ background: #fdedec; }}
tr.UNKNOWN td        {{ background: #f0f0f0; }}
details {{ border: 1px solid #e0e0e0; border-radius: 6px; padding: 8px 12px;
           margin: 8px 0; background: #fff; }}
details > summary {{ cursor: pointer; font-weight: 600; list-style: none;
                     padding: 4px 0; }}
details > summary::-webkit-details-marker {{ display: none; }}
details > summary::before {{ content: "▶ "; color: #888; }}
details[open] > summary::before {{ content: "▼ "; color: #444; }}
.k {{ font-family: "JetBrains Mono", Menlo, Consolas, monospace; font-size: 12.5px; }}
.badge {{ display: inline-block; padding: 1px 7px; border-radius: 3px; font-size: 12px;
          font-weight: 600; color: #fff; margin-right: 6px; vertical-align: middle; }}
.b-OK            {{ background: #2e7d32; }}
.b-COMPILE_FAIL  {{ background: #e65100; }}
.b-CORR_MISMATCH {{ background: #c5a300; }}
.b-CORR_TIMEOUT  {{ background: #6a1b9a; }}
.b-CORR_UNKNOWN  {{ background: #555; }}
.b-CORR_RUNTIME  {{ background: #c62828; }}
.b-UNKNOWN       {{ background: #777; }}
.metrics {{ font-family: "JetBrains Mono", Menlo, Consolas, monospace; font-size: 12.5px;
            color: #444; }}
.metrics b {{ color: #000; }}
.detail-body {{ margin-top: 10px; padding-top: 8px; border-top: 1px dashed #ddd; }}
pre {{ background: #2b2b2b; color: #eee; padding: 10px 12px; border-radius: 6px;
       overflow-x: auto; font-size: 12.5px; line-height: 1.45; }}
code {{ background: #f3f3f3; padding: 1px 4px; border-radius: 3px; font-size: 92%; }}
pre code {{ background: transparent; padding: 0; }}
hr {{ border: 0; border-top: 1px solid #ddd; margin: 28px 0; }}
.ai-meta {{ color: #777; font-size: 12px; margin-left: 8px; }}
</style>
</head>
<body>
<h1>AscendC 算子分析报告</h1>
<div class="meta"><ul>
<li>源文件：<span class="k">{src_path_esc}</span></li>
<li>生成时间：{started_at_esc}</li>
<li>算子总数：<b>{n_total}</b></li>
<li>分桶分布：{bucket_summary}</li>
<li>AI 分析总耗时：<b>{ai_dur:.1f}s</b>，总成本：<b>${ai_cost:.4f}</b></li>
</ul></div>

<h2>总览（点击算子名跳转）</h2>
<table>
<thead><tr>
<th>Op</th><th>Bucket</th><th>Compiled</th><th>Correctness</th>
<th>Performance</th><th>短描述</th>
</tr></thead>
<tbody>
{rows}
</tbody>
</table>

<h2>逐 Op 详情（按字典序，点击展开）</h2>
{details_html}

</body>
</html>
"""


import re as _re


def _md_inline(s: str) -> str:
    """渲染 markdown 行内元素：先 escape，再开放 `code`/`**bold**`/链接占位。"""
    s = html.escape(s)
    # `code` → <code>code</code>
    s = _re.sub(r"`([^`]+?)`", r"<code>\1</code>", s)
    # **bold** → <strong>
    s = _re.sub(r"\*\*([^*]+?)\*\*", r"<strong>\1</strong>", s)
    return s


def _md_to_html(md: str) -> str:
    """A minimal, dependency-free markdown → HTML renderer.

    Covers exactly the structure the AI prompt asks for:
      - ### / #### headers
      - bullet lists (single level: lines starting with '- ')
      - fenced code blocks ```lang ... ```
      - inline `code`, **bold**
      - paragraphs

    Not a full CommonMark implementation — that would be overkill for this
    script. Anything not listed above renders as a paragraph with inline
    formatting applied. Good enough for human-readable reports.
    """
    if not md:
        return ""

    lines = md.splitlines()
    out: list[str] = []
    i = 0
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    while i < len(lines):
        line = lines[i]

        # Fenced code block — allow leading whitespace (AI often nests fences
        # inside bullet items with 2-space indent).
        m = _re.match(r"^(\s*)```(\w*)\s*$", line)
        if m:
            close_list()
            indent_len = len(m.group(1))
            lang = m.group(2)
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not _re.match(r"^\s*```\s*$", lines[i]):
                # Strip the same indent the fence had, so the code body lines
                # up against the left margin.
                raw = lines[i]
                if indent_len and raw[:indent_len].isspace():
                    raw = raw[indent_len:]
                code_lines.append(raw)
                i += 1
            i += 1  # skip closing fence
            esc = html.escape("\n".join(code_lines))
            cls = f' class="lang-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>{esc}</code></pre>")
            continue

        # Headers
        m = _re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            close_list()
            level = len(m.group(1))
            # 限制在 h3-h6，避免和外层 h1/h2 冲突
            level = max(3, min(6, level))
            out.append(f"<h{level}>{_md_inline(m.group(2).strip())}</h{level}>")
            i += 1
            continue

        # Bullet list (handles "  - " for nesting → flattened to one level)
        m = _re.match(r"^\s*-\s+(.*)$", line)
        if m:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_md_inline(m.group(1))}</li>")
            i += 1
            continue

        # Blank line ends a paragraph / list
        if not line.strip():
            close_list()
            i += 1
            continue

        # Default: paragraph (collect consecutive non-blank, non-special lines)
        close_list()
        para: list[str] = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if (not nxt.strip()
                or _re.match(r"^(#{1,6})\s+", nxt)
                or _re.match(r"^```", nxt)
                or _re.match(r"^\s*-\s+", nxt)):
                break
            para.append(nxt)
            i += 1
        text = " ".join(p.strip() for p in para)
        out.append(f"<p>{_md_inline(text)}</p>")

    close_list()
    return "\n".join(out)


def render_html(
    src_path: Path,
    results: list[OpAnalysis],
    *,
    total_ai_cost: float,
    total_ai_dur: float,
    started_at: str,
) -> str:
    by_bucket: dict[str, int] = {}
    for r in results:
        by_bucket[r.bucket] = by_bucket.get(r.bucket, 0) + 1

    bucket_summary = " ".join(
        f"<span class='badge b-{k}'>{_BUCKET_LABEL.get(k, k)}</span>{v}"
        for k, v in sorted(by_bucket.items())
    )

    # 总览表
    rows = []
    for r in results:
        rows.append(
            f"<tr class='{r.bucket}'>"
            f"<td class='k'><a href='#op-{html.escape(r.op)}'>{html.escape(r.op)}</a></td>"
            f"<td><span class='badge b-{r.bucket}'>{_BUCKET_LABEL.get(r.bucket, r.bucket)}</span></td>"
            f"<td>{r.compiled}</td>"
            f"<td>{r.correctness}</td>"
            f"<td class='k'>{html.escape(_fmt_perf(r.performance))}</td>"
            f"<td>{html.escape(r.short_note)}</td>"
            f"</tr>"
        )

    # 详情块（默认折叠）
    detail_blocks = []
    for r in results:
        ai_meta = ""
        if r.ai_called:
            ai_meta = (
                f"<span class='ai-meta'>· AI dur={r.ai_duration_s:.1f}s "
                f"cost=${r.ai_cost_usd:.4f}"
                + (f" err={html.escape(r.ai_error)}" if r.ai_error else "")
                + "</span>"
            )
        summary_inner = (
            f"<span class='badge b-{r.bucket}'>{_BUCKET_LABEL.get(r.bucket, r.bucket)}</span>"
            f"<span class='k'>{html.escape(r.op)}</span>"
            f" &nbsp; <span class='metrics'>"
            f"compiled=<b>{r.compiled}</b> "
            f"correctness=<b>{r.correctness}</b> "
            f"performance=<b>{html.escape(_fmt_perf(r.performance))}</b>"
            f"</span>{ai_meta}"
        )
        body_html = _md_to_html(r.detail_md or "_(无详细分析)_")
        detail_blocks.append(
            f"<details id='op-{html.escape(r.op)}'>"
            f"<summary>{summary_inner}</summary>"
            f"<div class='detail-body'>{body_html}</div>"
            f"</details>"
        )

    return _HTML_TPL.format(
        basename=html.escape(src_path.name),
        src_path_esc=html.escape(str(src_path)),
        started_at_esc=html.escape(started_at),
        n_total=len(results),
        bucket_summary=bucket_summary,
        ai_dur=total_ai_dur,
        ai_cost=total_ai_cost,
        rows="\n".join(rows),
        details_html="\n".join(detail_blocks),
    )


# ============================================================================
# CLI
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("result_json", type=Path, help="目标 result.json 路径")
    parser.add_argument(
        "--workers", type=int, default=4,
        help="并发 AI 调用数（每个 op 各起一个 SDK query），默认 4",
    )
    parser.add_argument(
        "--ai-timeout", type=float, default=240.0,
        help="单 op AI 调用超时（秒），默认 240",
    )
    parser.add_argument(
        "--no-ai", action="store_true",
        help="完全跳过 AI 调用，仅做规则化分桶 + 原始日志截取",
    )
    parser.add_argument(
        "--max-ai-ops", type=int, default=0,
        help="限制最多分析多少个 compile-fail op（0=不限制）。"
             "调试或预算控制时常用",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="可选：覆盖 SDK 默认 model（如 claude-opus-4-7、claude-sonnet-4-6 等）",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="输出目录；默认与 result.json 同目录",
    )
    args = parser.parse_args()

    src: Path = args.result_json.resolve()
    if not src.exists():
        raise SystemExit(f"result.json not found: {src}")
    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"unexpected JSON structure (top-level not object): {src}")

    items = sorted(data.items(), key=lambda kv: kv[0])
    print(f"Loaded {len(items)} ops from {src}")
    print(f"IS_SANDBOX={os.environ.get('IS_SANDBOX')}")
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")

    t0 = time.time()
    results = asyncio.run(_drive_all(
        items,
        use_ai=not args.no_ai,
        ai_timeout=args.ai_timeout,
        workers=args.workers,
        max_ai_ops=args.max_ai_ops,
        model=args.model,
    ))
    wall = time.time() - t0

    total_ai_cost = sum(r.ai_cost_usd for r in results)
    total_ai_dur  = sum(r.ai_duration_s for r in results)
    print(
        f"All done in {wall:.1f}s wall. "
        f"AI calls cost=${total_ai_cost:.4f}, sum_dur={total_ai_dur:.1f}s"
    )

    out_dir = (args.out_dir or src.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem  # e.g. "result"
    md_path   = out_dir / f"{stem}.report.md"
    html_path = out_dir / f"{stem}.report.html"

    md_text = render_markdown(
        src, results,
        total_ai_cost=total_ai_cost,
        total_ai_dur=total_ai_dur,
        started_at=started_at,
    )
    md_path.write_text(md_text, encoding="utf-8")

    html_text = render_html(
        src, results,
        total_ai_cost=total_ai_cost,
        total_ai_dur=total_ai_dur,
        started_at=started_at,
    )
    html_path.write_text(html_text, encoding="utf-8")

    print(f"Wrote {md_path}")
    print(f"Wrote {html_path}")


if __name__ == "__main__":
    main()
