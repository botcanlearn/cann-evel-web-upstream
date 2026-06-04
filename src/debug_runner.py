"""Debug runner — 上板诊断 (旁路评分).

给 cc 多轮 agent 在拿到 fail verdict 后调用, 对它**自己提交的 kernel** 做真实上板
诊断, 返回结构化"病因"。和 eval 共用 worker 池 + 卡池 + per-job 工作区隔离, 但走
这条独立链路, 不计分、不进 experiment 聚合 (见 db.new_debug_job)。

所有上板模式都直调 kernel_eval.cli eval 并带 --no-subprocess-isolation (算子在主进程
内联跑), 崩溃才会原样冒泡; 默认的 subprocess-per-op 会把 SIGSEGV 吞成"用例全 fail",
debug 抓瞎 (见 _cli_eval_cmd)。

mode (对应 cannbot-skills ascendc-crash-debug 的 crash_workflow.md):
  - plog     : 卡死/挂起 — SLOG 打屏跑 + 硬 timeout, 解析超时/死锁标志
  - coredump : 崩溃 — gdb -batch 在线接 SIGSEGV 当场打 backtrace (绕开 systemd-coredump,
               本机 core_pattern 管道给它且容器内不落 core 文件, ulimit 无用)
  - run      : 原样跑抓全 stdout (给模型自己插 PRINTF/DumpTensor 看数值); rc<0 判崩溃
  - memcheck : 内存错误 — 往 per-job CMakeLists 注入 -sanitizer -g 重编 +
               mssanitizer --tool=memcheck 包住 eval 跑, 抓 kernel file:line 级非法读写/
               非对齐/多核踩踏 (torch 内存池下 GM 越界可能漏检, 见 _debug_memcheck)

复用资料 parse_plog.py: 若 env CANN_DEBUG_PARSE_PLOG 指向 cannbot 的脚本则调它拿原始
报告 (只读借鉴, 不改原仓); 同时本模块自带轻量分类兜底。

Phase 1 仅支持 cann_bench 格式 (MKB 返 inconclusive note)。
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import anti_hack, db
from .eval_runner import (
    CANN_BENCH_REPO,
    CANN_SET_ENV,
    DATA_ROOT,
    assemble_cb,
    prepare_job_workspace_cb,
)

log = logging.getLogger("cann_eval_web.debug_runner")

VALID_MODES = ("plog", "coredump", "memcheck", "run")

# cannbot ascendc-crash-debug 的 parse_plog.py 路径 (部署时挂进来, 只读)。空则用内置分类。
PARSE_PLOG = os.environ.get("CANN_DEBUG_PARSE_PLOG", "")

# coredump 模式靠 gdb 在线接 SIGSEGV (本机 core_pattern=|systemd-coredump 不落 core 文件)。
_HAS_GDB = shutil.which("gdb") is not None

# ---------------- 输出分类 (与 parse_plog.py 的事件分类对齐) ---------------- #

# 只匹配"真·失败事件"信号, 不匹配配置行 (如 "(timeout 240s)") 或正常 API 名
# (如 EnQue/DeQue/AllocTensor —— 它们在正常 kernel 日志里到处都是, 不能当死锁证据)。
_EVENT_PATTERNS = [
    ("信号崩溃", "crash", "error",
     re.compile(r"SIGSEGV|SIGABRT|segmentation fault|segment fault|core dumped|"
                r"\bAborted\b|killed by signal|\bFatal error\b", re.I)),
    ("硬件异常(aic error)", "aic_error", "error",
     re.compile(r"\b507035\b|aic\s*error|vector core exception|aicore.*exception", re.I)),
    ("内存/死锁", "deadlock", "error",
     re.compile(r"dead\s?lock|illegal (read|write)|out of bound|buffer overflow|use after free", re.I)),
    ("超时挂起", "hang", "error",
     re.compile(r"timed out|TIMEOUT after|no response|\bhang(s|ing|ung)?\b|(wait|execute)\s+timeout", re.I)),
]

# 针对挂起/精度的具体 hint (按 crash_workflow.md 的症状-原因表)
_HINTS = [
    (re.compile(r"alloctensor|freetensor", re.I), "Buffer 未释放? 检查循环内 AllocTensor/FreeTensor 配对"),
    (re.compile(r"enque|deque", re.I), "队列死锁? 检查 EnQue/DeQue 配对"),
    (re.compile(r"datacopy|data copy", re.I), "DataCopy 长度/对齐? 检查 size 与 32B 对齐"),
    (re.compile(r"507035|aic\s*error|aicore", re.I),
     "aicore exception (507035) 常由 kernel GM/UB 越界、非对齐访问或 tiling 越界触发; "
     "用 run 模式插 PRINTF/DumpTensor 看是哪个 case 的哪步崩"),
]


_ERR_CTX_RADIUS = 10      # 每个 "error" 命中行上下各取多少行
_ERR_CTX_MAX = 8000       # 拼接后字符上限 (防极端情况撑爆)

# 抹掉行内易变前缀 (时间戳/日期/PID/LWP/内存地址), 算去重签名; 保留 error code 等数字
_SIG_SUBS = [
    (re.compile(r"0x[0-9a-fA-F]+"), "0x?"),
    (re.compile(r"\d{4}-\d{2}-\d{2}[-T ]?\d{2}:\d{2}:\d{2}(?:\.\d+)*"), "<t>"),
    (re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)*"), "<t>"),
    (re.compile(r"\b(PID|LWP|pid|tid|TID)\s*:?\s*\d+"), r"\1:?"),
    (re.compile(r"\s+"), " "),
]


def _norm_sig(line: str) -> str:
    """归一化签名: 同一类错误的多次出现 (时间戳/PID 不同) 归到同一签名以便去重。"""
    s = line
    for pat, rep in _SIG_SUBS:
        s = pat.sub(rep, s)
    return s.strip()


def _dedup_lines(lines: List[str]) -> List[str]:
    """按归一化签名全局去重: 同签名只留首次出现, 末尾标 (相同 × N)。

    结构性标记 (以 …… 开头的 '略 N 行') 原样透传, 不参与去重。
    """
    counts: Dict[str, int] = {}
    order: List = []  # (sig|None, line)
    for ln in lines:
        if ln.lstrip().startswith("……"):
            order.append((None, ln))
            continue
        sig = _norm_sig(ln)
        if sig in counts:
            counts[sig] += 1
        else:
            counts[sig] = 1
            order.append((sig, ln))
    out: List[str] = []
    for sig, ln in order:
        if sig is None:
            out.append(ln)
        else:
            n = counts[sig]
            out.append(ln + (f"    …… (相同 × {n})" if n > 1 else ""))
    return out


def _error_context(text: str, radius: int = _ERR_CTX_RADIUS,
                   max_chars: int = _ERR_CTX_MAX) -> str:
    """以 "error" (不分大小写) 为锚, 每个命中行取上下各 radius 行, 合并重叠窗口,
    再做归一化去重, 拼接返回。

    给模型看的主体诊断信息。相比"抓全 72KB 日志": 含 error 的行才是信号 (EE9999
    的 FuncErrorReason / Inner Error、ACL stream ... error code、[ERROR] 等),
    而 gdb 的 sharedlibrary / 寄存器 dump 那些行不含 error, 自然被排除; 再把 20 个
    case 同一句 EE9999 (时间戳不同) 折叠成一条 × N, 避免重复刷屏占满预算。
    """
    if not text:
        return ""
    lines = text.splitlines()
    hits = [i for i, ln in enumerate(lines) if "error" in ln.lower()]
    if not hits:
        return ""
    # 合并重叠/相邻窗口 → [lo, hi) 区间列表
    wins: List[List[int]] = []
    for i in hits:
        lo, hi = max(0, i - radius), min(len(lines), i + radius + 1)
        if wins and lo <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], hi)
        else:
            wins.append([lo, hi])
    collected: List[str] = []
    for k, (lo, hi) in enumerate(wins):
        if k > 0:
            collected.append(f"  ……(略 {lo - wins[k - 1][1]} 行)……")
        collected.extend(lines[lo:hi])
    s = "\n".join(_dedup_lines(collected))
    if len(s) > max_chars:
        s = s[:max_chars] + "\n……(已截断, 完整见 raw_log)……"
    return s


def _classify_output(text: str, max_evidence: int = 3) -> List[dict]:
    """对捕获到的运行输出做事件分类, 返回 findings 列表。"""
    if not text:
        return []
    findings: Dict[str, dict] = {}
    for line in text.splitlines():
        for label, ftype, sev, pat in _EVENT_PATTERNS:
            if pat.search(line):
                f = findings.setdefault(ftype, {
                    "type": label, "kind": ftype, "severity": sev,
                    "hint": "", "evidence": [],
                })
                if len(f["evidence"]) < max_evidence:
                    f["evidence"].append(line.strip()[:200])
    # 补 hint
    for f in findings.values():
        joined = " ".join(f["evidence"])
        for pat, hint in _HINTS:
            if pat.search(joined) and not f["hint"]:
                f["hint"] = hint
    return list(findings.values())


def _call_parse_plog(plog_file: Path) -> str:
    """若配了 cannbot parse_plog.py 就调它拿原始报告, 否则返空串。"""
    if not PARSE_PLOG or not Path(PARSE_PLOG).is_file() or not plog_file.is_file():
        return ""
    try:
        proc = subprocess.run(
            ["python3", PARSE_PLOG, str(plog_file)],
            capture_output=True, text=True, timeout=60,
        )
        return proc.stdout
    except Exception as e:  # noqa: BLE001 — 解析脚本异常不该 break 调试
        return f"(parse_plog.py 调用失败: {type(e).__name__}: {e})"


# ---------------- 上板执行 (进程组强杀, 防挂死占卡) ---------------- #

def _run_cmd(cmd_str: str, timeout: int, extra_env: Optional[dict] = None) -> Dict:
    """bash -c 跑一条命令, 用新会话 (setsid) 起, 超时整组 SIGKILL。

    debug 跑的就是会挂的代码, 必须保证超时后被测进程链被整组杀掉, 否则泄漏进程占着卡。
    返回 {exit_code, output, timed_out}。output = stdout+stderr 合并。
    """
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        ["bash", "-c", cmd_str],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return {"exit_code": proc.returncode, "output": out or "", "timed_out": False}
    except subprocess.TimeoutExpired:
        # 整组杀: 先 TERM 给清理机会, 再 KILL
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            time.sleep(2)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out = ""
        return {"exit_code": -1, "output": (out or "") + f"\n[TIMEOUT after {timeout}s — 进程组已强杀]",
                "timed_out": True}


def _cli_eval_cmd(workspace: Path, reports_dir: Path, install_prefix: Path,
                  device_id: int, *, gdb: bool = False) -> str:
    """直接调 kernel_eval.cli eval (绕过 run_evaluation.sh) 跑 debug 上板。

    关键: 带 ``--no-subprocess-isolation``, 让算子在 harness **主进程内内联**运行。
    默认 (subprocess-per-op) 下算子崩溃 (SIGSEGV) 会被子进程 wrapper 接住、记成
    "用例全 fail" 后父进程干净退出 —— 崩溃信号既不进 stdout 也无 core 文件, debug
    全程抓瞎 (实测 mla_prolog: coredump 报"未崩溃", run 报"0%通过")。内联跑时
    SIGSEGV 直接打死被捕获的 python (rc=-11), gdb 也能在线接住打 backtrace。

    run_evaluation.sh 对未知参数会 ``exit 1``, 无法透传 ``--no-subprocess-isolation``,
    故此处复刻它的环境 (PYTHONPATH=src:install_prefix, cd repo, source set_env) 直调
    cli。cli eval 自身做编译+装 wheel+评测, 无需先跑脚本。debug 一律 --no-perf。
    """
    src_dir = CANN_BENCH_REPO / "src"
    cli = (
        "python -m kernel_eval.cli eval "
        f"--bench-name cann --source-dir {workspace} --task-dir tasks "
        f"--device npu --device-id {device_id} --reports-dir {reports_dir} "
        "--no-perf --no-subprocess-isolation"
    )
    if gdb:
        # gdb -batch 在线接 SIGSEGV: 崩溃当场打 backtrace, 完全绕开 core_pattern
        # (本机 core_pattern=|systemd-coredump 且容器内不落 core 文件, ulimit 无用)。
        cli = ("gdb -batch -nx -ex 'set pagination off' "
               "-ex run -ex bt -ex 'bt full' --args " + cli)
    return (
        f"source {CANN_SET_ENV} && "
        f"export CANN_BENCH_INSTALL_PREFIX={install_prefix} && "
        f"export PYTHONPATH={src_dir}:{install_prefix} && "
        # 崩溃时 faulthandler 打 Python 层调用栈 (哪个算子/用例/launch 触发),
        # 无 gdb 时这是唯一的定位线索; 有 gdb 时与 native backtrace 互补。
        f"export PYTHONFAULTHANDLER=1 && "
        f"cd {CANN_BENCH_REPO} && {cli}"
    )


def _extract_gdb_bt(gdb_out: str) -> str:
    """从 gdb -batch 输出里抽崩溃信号行 + backtrace 帧 (#0.. ), 给模型看精简栈。"""
    keep: List[str] = []
    for ln in gdb_out.splitlines():
        s = ln.strip()
        if (s.startswith("Program received signal")
                or s.startswith("Program terminated")
                or re.match(r"#\d+\s", s)):
            keep.append(s)
    return "\n".join(keep)


# ---------------- mode handlers ---------------- #

def _debug_plog(base_cmd: str, dbg_dir: Path, timeout: int) -> Dict:
    """卡死/挂起: SLOG 打屏 + 硬 timeout, 解析超时/死锁标志。"""
    res = _run_cmd(base_cmd, timeout, extra_env={
        "ASCEND_SLOG_PRINT_TO_STDOUT": "1",
        "ASCEND_GLOBAL_LOG_LEVEL": "3",
    })
    cap = dbg_dir / "plog_capture.log"
    cap.write_text(res["output"], errors="replace")
    findings = _classify_output(res["output"])
    parsed = _call_parse_plog(cap)
    if parsed:
        (dbg_dir / "plog_parsed.txt").write_text(parsed, errors="replace")
    verdict = "hang" if (res["timed_out"] or any(f["kind"] == "hang" for f in findings)) else \
              ("inconclusive" if not findings else "memory_error")
    summary = ("超时挂起 — 进程在 %ds 内未跑完" % timeout) if res["timed_out"] else \
              (f"{len(findings)} 类异常信号" if findings else "未捕获到明显挂起/异常信号")
    return {"verdict": verdict, "summary": summary, "findings": findings,
            "error_context": _error_context(res["output"]), "timed_out": res["timed_out"]}


def _debug_coredump(base_cmd: str, dbg_dir: Path, workspace: Path, timeout: int) -> Dict:
    """崩溃: 算子内联运行 (--no-subprocess-isolation) + gdb -batch 在线接 SIGSEGV。

    base_cmd 由 _cli_eval_cmd(gdb=True) 构造, 已把 cli 包进 gdb。崩溃时 gdb 当场打
    backtrace / bt full / registers, 不依赖 core 文件 (本机 core_pattern 把 core 管道
    给 systemd-coredump, 容器内不落盘, 老逻辑 glob core* 永远空 → 误报"未崩溃")。
    """
    res = _run_cmd(base_cmd, timeout)
    out = res["output"]
    (dbg_dir / "gdb_run.log").write_text(out, errors="replace")
    findings = _classify_output(out)
    bt = _extract_gdb_bt(out)
    crashed = ("Program received signal" in out) or ("Program terminated" in out) or bool(bt)
    if bt:
        (dbg_dir / "gdb_bt.txt").write_text(bt, errors="replace")
        findings.insert(0, {"type": "崩溃调用栈", "kind": "crash", "severity": "error",
                            "hint": "backtrace 顶帧即崩溃点, 多为 GM/UB 越界或非对齐访问",
                            "evidence": bt.splitlines()[:25]})
    if res["timed_out"]:
        verdict = "hang"
        summary = f"gdb 下运行超时 ({timeout}s 内未崩也未跑完), 疑似卡死 — 试 plog 模式"
    elif crashed:
        verdict = "crash"
        summary = ("gdb 在线捕获崩溃, 已抓 backtrace:\n"
                   + ("\n".join(bt.splitlines()[:25]) if bt else "(详见 gdb_run.log)"))
    elif findings:
        # 无 host 信号但抓到运行异常 (最常见: device 端 aicore exception, host 不 segfault)
        verdict = "memory_error"
        kinds = "; ".join(f["type"] for f in findings)
        ev0 = findings[0]["evidence"][0] if findings[0].get("evidence") else ""
        summary = (f"未触发 host 信号 (device 端异常 host 不 segfault), 但捕获到 "
                   f"{len(findings)} 类运行异常 ({kinds}): {ev0[:180]}")
    else:
        verdict = "inconclusive"
        summary = "gdb 跑完未触发 signal 也无异常信号 (非确定性崩溃?) — 试 run 模式看 stdout 数值"
    # error 上下文: 纯 host SIGSEGV 的 bt 帧不含 "error", 故 bt 单独前置, 再接 error±10 窗口
    ec = _error_context(out)
    error_context = (bt + ("\n\n" + ec if ec else "")) if bt else ec
    return {"verdict": verdict, "summary": summary, "findings": findings,
            "error_context": error_context, "crashed": crashed, "timed_out": res["timed_out"]}


def _debug_run(base_cmd: str, dbg_dir: Path, timeout: int) -> Dict:
    """原样跑, 抓全 stdout (PRINTF / DumpTensor 输出在里面)。

    run 模式的全部意义是把 stdout 给模型看, 所以把末尾 tail 直接放进 summary
    (经 cpk 的 _summarize_debug_result 透传给模型), 而不是只丢一句"见 raw_log"
    —— 模型 fetch 不了 raw_log URL。
    """
    res = _run_cmd(base_cmd, timeout)
    (dbg_dir / "run_capture.log").write_text(res["output"], errors="replace")
    findings = _classify_output(res["output"])
    rc = res["exit_code"]
    # 内联运行 (--no-subprocess-isolation) 下崩溃会原样打死 python: rc<0 即被信号杀。
    crashed = (not res["timed_out"]) and isinstance(rc, int) and rc < 0
    if res["timed_out"]:
        verdict, head = "hang", f"上板运行超时 ({timeout}s 内未跑完)"
    elif crashed:
        verdict = "crash"
        head = (f"上板运行进程被信号 {(-rc)} 杀死 (rc={rc}, SIGSEGV=11/SIGABRT=6) "
                f"— 确认是运行时崩溃而非精度错; 用 coredump 模式抓调用栈定位崩溃帧")
        if not any(f["kind"] == "crash" for f in findings):
            findings.insert(0, {"type": "信号崩溃", "kind": "crash", "severity": "error",
                                "hint": "算子内联运行时崩溃, coredump 模式可抓 backtrace",
                                "evidence": [head]})
    elif any(f.get("severity") == "error" for f in findings):
        # host 没崩, 但 stdout 里有 error 级异常 (如 device 端 aicore exception)
        verdict = "memory_error"
        kinds = "; ".join(f["type"] for f in findings)
        head = (f"运行完成但捕获到 {len(findings)} 类运行异常 ({kinds}) — "
                f"多为 kernel GM/UB 越界或非对齐访问, 见 findings")
    else:
        verdict, head = "inconclusive", "已原样上板运行完成 (run 模式不判根因, 看下面 error 上下文)"
    # error±10 窗口作主体; 若整段无 "error" (干净跑完) 则退回末尾 40 行兜底
    ec = _error_context(res["output"])
    if not ec:
        ec = "\n".join(res["output"].splitlines()[-40:])
    return {"verdict": verdict, "summary": head,
            "findings": findings, "error_context": ec, "timed_out": res["timed_out"]}


def _inject_sanitizer_flag(workspace: Path) -> bool:
    """往 workspace 根 CMakeLists 的 KERNEL_COMPILE_FLAGS 注入 -sanitizer -g。

    cann-bench kernel 由 bisheng 编, flag 唯一来源是根 CMakeLists 的
    `set(KERNEL_COMPILE_FLAGS "--npu-arch=dav-2201 -xasc")` (per-op CMakeLists 只
    register 源码)。workspace 是 example 的 per-job 副本, 改它不碰原仓。返回是否注入成功。
    """
    cml = workspace / "CMakeLists.txt"
    if not cml.is_file():
        return False
    txt = cml.read_text(errors="replace")
    m = re.search(r'set\(KERNEL_COMPILE_FLAGS\s+"([^"]*)"\)', txt)
    if not m:
        return False
    if "-sanitizer" in m.group(1):
        return True
    new = txt[:m.start(1)] + m.group(1) + " -sanitizer -g" + txt[m.end(1):]
    cml.write_text(new)
    return True


# mssanitizer 报告行 → 6 类异常 (对齐 mssanitizer_guide.md)
_MEMCHECK_CLASSES = [
    (re.compile(r"illegal (read|write)", re.I), "非法读写 (Illegal Read/Write)", "error",
     "访问未分配内存: kernel GM/UB 越界, 检查 offset 与 size"),
    (re.compile(r"misaligned", re.I), "非对齐访问 (Misaligned Access)", "error",
     "DMA 地址未 32B 对齐, 检查 DataCopy 的地址/长度对齐"),
    (re.compile(r"multi.?core overwrite|overwrite", re.I), "多核踩踏 (Multi-core Overwrite)", "warning",
     "多核写重叠 GM 区, 检查各核 GM offset 划分"),
    (re.compile(r"illegal free", re.I), "非法释放 (Illegal Free)", "error",
     "释放未分配/已释放地址, 检查 Free 配对"),
    (re.compile(r"memory leak|leak", re.I), "内存泄漏 (Memory Leak)", "error",
     "GM 申请未释放, 检查 AscendCL 内存释放"),
    (re.compile(r"unused memory", re.I), "分配未使用 (Unused Memory)", "warning",
     "分配的内存从未访问"),
]


def _parse_memcheck(output: str) -> List[dict]:
    """从 mssanitizer 输出抽 `====== ERROR/WARNING :` 块 → findings (含后续栈帧)。

    按 (类型, 崩溃栈帧位置) 去重: 同一处 kernel 行的几十条同类报错折叠成一条 ×N,
    避免 38 条 line:106 illegal read 刷屏 (cpk 端只取前 5 条会全是重复)。
    """
    lines = output.splitlines()
    groups: Dict[tuple, dict] = {}
    order: List[tuple] = []
    for i, ln in enumerate(lines):
        if "======" not in ln or not re.search(r"\b(ERROR|WARNING)\b", ln):
            continue
        head = ln.strip()
        ev = [head]
        for nxt in lines[i + 1:i + 8]:
            s = nxt.strip()
            if re.search(r"======\s*#\d+", s):
                ev.append(s)
            elif s.startswith("======") and re.search(r"\b(ERROR|WARNING)\b", s):
                break
        cls = next((c for c in _MEMCHECK_CLASSES if c[0].search(head)), None)
        typ, sev, hint = (cls[1], cls[2], cls[3]) if cls else ("内存异常", "error", "")
        loc = next((e for e in ev if "#0" in e), "")
        # 位置签名: 取 csrc/ops/.../xxx.cpp:line (去掉 job 路径前缀, 跨运行也稳)
        mloc = re.search(r"(csrc/ops/\S+?:\d+(?::\d+)?)", loc)
        key = (typ, mloc.group(1) if mloc else _norm_sig(loc))
        if key in groups:
            groups[key]["n"] += 1
        else:
            groups[key] = {"n": 1, "type": typ, "kind": "memory_error",
                           "severity": sev, "hint": hint, "evidence": ev[:6]}
            order.append(key)
    findings: List[dict] = []
    for key in order:
        g = groups[key]
        f = {"type": g["type"] + (f" (×{g['n']})" if g["n"] > 1 else ""),
             "kind": "memory_error", "severity": g["severity"],
             "hint": g["hint"], "evidence": g["evidence"]}
        findings.append(f)
    return findings


def _debug_memcheck(workspace: Path, reports_dir: Path, install_prefix: Path,
                    dbg_dir: Path, device_id: int, timeout: int) -> Dict:
    """内存错误: 注入 -sanitizer 重编 + mssanitizer --tool=memcheck 包住 eval 跑。

    给模型精确到 kernel file:line 的非法读写/非对齐/多核踩踏等。注意 (mssanitizer_guide
    §1): torch 用内存池管 GM, 无 SanitizerReportMalloc/Free 时 GM 越界可能测不准, 但
    kernel 内非对齐/UB/L0 越界不依赖 malloc 跟踪, 仍可检出。
    """
    if not _inject_sanitizer_flag(workspace):
        return {"verdict": "inconclusive",
                "summary": "未能在 CMakeLists 注入 sanitizer flag (KERNEL_COMPILE_FLAGS 没找到)",
                "findings": []}
    src_dir = CANN_BENCH_REPO / "src"
    cli = (
        "python -m kernel_eval.cli eval "
        f"--bench-name cann --source-dir {workspace} --task-dir tasks "
        f"--device npu --device-id {device_id} --reports-dir {reports_dir} "
        "--no-perf --no-subprocess-isolation"
    )
    cmd = (
        f"source {CANN_SET_ENV} && "
        f"export CANN_BENCH_INSTALL_PREFIX={install_prefix} && "
        f"export PYTHONPATH={src_dir}:{install_prefix} && "
        f"command -v mssanitizer >/dev/null 2>&1 || {{ echo '__NO_MSSANITIZER__'; exit 97; }} && "
        # `--` 隔断: mssanitizer 用 GNU getopt 会扫全行, 不加 -- 会把 `python -m` 的
        # -m 当成自己的选项报错 (invalid option -- 'm')。
        f"cd {CANN_BENCH_REPO} && mssanitizer --tool=memcheck -- {cli}"
    )
    res = _run_cmd(cmd, timeout)
    out = res["output"]
    (dbg_dir / "memcheck_capture.log").write_text(out, errors="replace")

    if "__NO_MSSANITIZER__" in out:
        return {"verdict": "inconclusive", "findings": [],
                "summary": "mssanitizer 不在 PATH (需装 MindStudio / 确认 CANN 自带), memcheck 不可用"}
    # mssanitizer 自身参数/调用错误 (kernel 没跑) → 别误判 clean
    if (("unrecognized command" in out or "invalid option" in out
         or "Usage: mssanitizer" in out) and "评测完成" not in out):
        tail = "\n".join(out.splitlines()[:15])
        return {"verdict": "inconclusive", "findings": [],
                "summary": "mssanitizer 调用失败 (参数/环境问题), kernel 未运行",
                "error_context": tail}
    # 注入 sanitizer 后编译失败 = 设计文档 §7.1 的未知数 1
    if re.search(r"编译失败|compile_fail|build\.sh.*(失败|error)", out) and "评测完成" not in out:
        tail = _error_context(out) or "\n".join(out.splitlines()[-40:])
        return {"verdict": "inconclusive", "findings": [],
                "summary": "注入 -sanitizer 后编译失败 (bisheng 可能不认该 flag, 见 error_context)",
                "error_context": tail}

    findings = _parse_memcheck(out)
    n_err = sum(1 for f in findings if f["severity"] == "error")
    if findings:
        verdict = "memory_error"
        kinds = "; ".join(dict.fromkeys(f["type"] for f in findings))
        summary = f"mssanitizer 检出 {len(findings)} 处内存异常 ({n_err} ERROR): {kinds}"
    else:
        # mssanitizer 没报内存块, 但 kernel 可能在跑的过程中触发了 device 端 aic /
        # vector core exception (507035 等): EE9999 在日志里, 而 mssanitizer 的 memcheck
        # 不 track 向量核硬件异常 → _parse_memcheck 抓不到。此时绝不能判 clean (会误导模型
        # "内存干净, 去别处找")。与 _debug_coredump / _debug_run 一致: device 端异常归
        # memory_error, 把异常行 surface 出来 (但 mssanitizer 给不出 kernel:行, 故提示转向)。
        run_findings = _classify_output(out)
        if run_findings:
            findings = run_findings
            verdict = "memory_error"
            kinds = "; ".join(dict.fromkeys(f["type"] for f in findings))
            summary = ("mssanitizer 未报内存块, 但运行中触发 device 端异常 "
                       f"({kinds}) — 多为 kernel 非对齐/越界访问 (vector core / aicore "
                       "exception 不在 sanitizer 内存插桩覆盖内, 故无 kernel:行); "
                       "查 DataCopy/向量 op 的 32B 对齐与 GM offset, 或用 run 模式插 DumpTensor")
        else:
            verdict = "clean"
            summary = ("mssanitizer 跑完未报内存异常 (注意: torch 内存池管 GM, 无手动上报时 "
                       "GM 越界可能漏检; 试 coredump/run 或在 kernel 内插 DumpTensor)")
    ec = _error_context(out)
    return {"verdict": verdict, "summary": summary, "findings": findings,
            "error_context": ec, "timed_out": res["timed_out"]}


# ---------------- 总入口 ---------------- #

def run_debug(job_id: str, device_id: int, mode: str, timeout: int = 1800) -> Dict:
    """对 job_id 的源码做 mode 调试, 返回结构化结果并落 debug_result.json。"""
    job_dir = DATA_ROOT / "jobs" / job_id
    dbg_dir = job_dir / "debug"
    dbg_dir.mkdir(parents=True, exist_ok=True)

    def _finish(result: Dict) -> Dict:
        result.setdefault("mode", mode)
        result.setdefault("findings", [])
        result["device_id"] = device_id
        (job_dir / "debug_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return result

    if mode not in VALID_MODES:
        return _finish({"verdict": "inconclusive", "summary": f"未知 mode: {mode}"})

    uploads = job_dir / "uploads"
    txts = sorted(uploads.glob("*.txt")) if uploads.is_dir() else []
    if not txts:
        return _finish({"verdict": "inconclusive", "summary": "uploads/ 下没有 .txt 源码"})
    txt = txts[0]
    op_name = txt.stem
    try:
        parts, fmt = anti_hack.parse_txt(txt.read_text(encoding="utf-8", errors="replace"),
                                         f"<{op_name}.txt>")
    except ValueError as e:
        return _finish({"verdict": "inconclusive", "summary": f"源码解析失败: {e}"})

    if fmt != "cann_bench":
        return _finish({"verdict": "inconclusive",
                        "summary": f"{fmt} 格式的 debug 暂未支持 (Phase 1 仅 cann_bench)"})

    # 命名唯一来源 = schema func_name (m.def), 与 eval 路径一致, 避免 .txt slug 与
    # schema 名劈叉导致 CMake 找不到源。详见 anti_hack.func_name_from_plugin。
    op_name = anti_hack.func_name_from_plugin(parts.get("plugin_src", "")) or op_name

    t0 = time.time()
    workspace = prepare_job_workspace_cb(job_dir)
    assemble_cb(workspace, op_name, parts)
    reports_dir = job_dir / "cann_reports"
    install_prefix = job_dir / "pyenv"

    log.info(f"[{job_id}] debug mode={mode} op={op_name} on NPU {device_id}")
    if mode == "plog":
        base_cmd = _cli_eval_cmd(workspace, reports_dir, install_prefix, device_id)
        result = _debug_plog(base_cmd, dbg_dir, timeout)
    elif mode == "coredump":
        if not _HAS_GDB:
            return _finish({"verdict": "inconclusive", "op": op_name,
                            "summary": "本机无 gdb, coredump 模式不可用 — 改用 run 模式"})
        base_cmd = _cli_eval_cmd(workspace, reports_dir, install_prefix, device_id, gdb=True)
        result = _debug_coredump(base_cmd, dbg_dir, workspace, timeout)
    elif mode == "memcheck":
        result = _debug_memcheck(workspace, reports_dir, install_prefix, dbg_dir, device_id, timeout)
    else:  # run
        base_cmd = _cli_eval_cmd(workspace, reports_dir, install_prefix, device_id)
        result = _debug_run(base_cmd, dbg_dir, timeout)

    result["op"] = op_name
    result["duration_s"] = round(time.time() - t0, 1)
    result["raw_log_url"] = f"/download/{job_id}/debug/{_RAW_LOG.get(mode, 'run_capture.log')}"
    return _finish(result)


_RAW_LOG = {"plog": "plog_capture.log", "coredump": "gdb_run.log", "run": "run_capture.log",
            "memcheck": "memcheck_capture.log"}


def process_debug_job(job: dict, device_id: int) -> None:
    """worker 入口 (对标 worker._process_job 的 eval 分支)。"""
    job_id = job["id"]
    mode = job.get("debug_mode") or "run"
    try:
        result = run_debug(job_id, device_id=device_id, mode=mode,
                           timeout=int(os.environ.get("CANN_DEBUG_TIMEOUT", "1800")))
        db.update_progress(job_id, phase="done")
        db.update_status(job_id, "done", result.get("summary", ""))
        log.info(f"[{job_id}] debug done — {result.get('verdict')}: {result.get('summary')}")
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        log.error(f"[{job_id}] debug worker exception: {e}\n{tb}")
        (DATA_ROOT / "jobs" / job_id / "debug_result.json").write_text(
            json.dumps({"verdict": "inconclusive", "mode": mode,
                        "summary": f"debug worker error: {type(e).__name__}",
                        "findings": []}, indent=2, ensure_ascii=False))
        db.update_progress(job_id, phase="failed")
        db.update_status(job_id, "failed", f"debug worker exception: {type(e).__name__}")
