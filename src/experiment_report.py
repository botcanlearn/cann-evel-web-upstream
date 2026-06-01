"""实验报告聚合: 给定一个或多个实验名 (alias), 跨 job 汇总统计。

口径 (mode):
  - "best": 同一实验内每个算子只保留最优版本 (score 最高, 并列取最新 created_at),
            总任务数 = 去重算子数, 反映该实验最终达到的水平。
  - "all":  每次提交都算一条 (含所有 v0/v1/v2 重试), 总任务数 = 提交总数。

每个口径都给: 总任务数 / 编译成功数 / 精度完全正确数 / 精度通过 case 百分比 /
平均得分 (+ 通过数), 并可按 level1~4 分级。数据真相源是各 job 的 result.json
(经 report_render.extract_all_op_verdicts 解析), 不是 db。
"""
from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import db, report_render

# 没有 level (非 cann_bench, 或 rel_path 缺失) 的算子归到这一档
_NO_LEVEL = "其他"
_LEVEL_ORDER = ["level1", "level2", "level3", "level4", _NO_LEVEL]

_CANN_BENCH_REPO = Path(os.environ.get("CANN_BENCH_REPO", "/cann-bench"))


@lru_cache(maxsize=1)
def _op_level_map() -> Dict[str, str]:
    """扫 cann-bench tasks/levelN/<op> 建「算子名 → level」映射。

    rel_path 来自 cann-bench 跑出的 per-op 报告; 当评测中断 (eval_aborted) 或编译
    失败时没有报告 → rel_path 为空 → 拿不到 level。但算子归属哪个 level 跟它跑没跑成
    无关, 用算子名即可查到。tasks 目录不可达时返空 dict, 自然退回「其他」。
    """
    m: Dict[str, str] = {}
    tasks = _CANN_BENCH_REPO / "tasks"
    for lvl in ("level1", "level2", "level3", "level4"):
        d = tasks / lvl
        if not d.is_dir():
            continue
        for sub in d.iterdir():
            if sub.is_dir():
                m.setdefault(sub.name, lvl)
    return m


def _blank_stats() -> dict:
    return {
        "total": 0,            # 总任务数 (op 记录条数)
        "compiled": 0,         # 编译成功数
        "fully_correct": 0,    # 精度完全正确数 (passed_cases == total_cases)
        "passed": 0,           # verdict == 'passed' 的数
        "case_pass": 0,        # 通过 case 累计
        "case_total": 0,       # 总 case 累计
        "score_sum": 0.0,      # 有分的 score 累加
        "score_n": 0,          # 有分的算子数 (算平均用)
    }


def _accumulate(stats: dict, rec: dict) -> None:
    stats["total"] += 1
    if rec.get("compiled") is True:
        stats["compiled"] += 1
    if rec.get("correctness") is True:
        stats["fully_correct"] += 1
    if rec.get("verdict") == "passed":
        stats["passed"] += 1
    cp, ct = rec.get("case_pass"), rec.get("case_total")
    if isinstance(cp, int) and isinstance(ct, int) and ct > 0:
        stats["case_pass"] += cp
        stats["case_total"] += ct
    score = rec.get("score")
    if isinstance(score, (int, float)):
        stats["score_sum"] += float(score)
        stats["score_n"] += 1


def _finalize(stats: dict) -> dict:
    """补上百分比 / 平均分等派生字段, 返回模板直接用的 dict。"""
    out = dict(stats)
    total = stats["total"]
    out["compiled_pct"] = (stats["compiled"] / total * 100) if total else 0.0
    out["fully_correct_pct"] = (stats["fully_correct"] / total * 100) if total else 0.0
    out["passed_pct"] = (stats["passed"] / total * 100) if total else 0.0
    out["case_pass_pct"] = (stats["case_pass"] / stats["case_total"] * 100) if stats["case_total"] else 0.0
    out["avg_score"] = (stats["score_sum"] / stats["score_n"]) if stats["score_n"] else None
    return out


def _collect_records(job_dirs_with_meta: List[tuple], data_root: Path) -> List[dict]:
    """把每个 job 的 result.json 炸成 per-op 记录, 附上 job 元信息 (alias/version/时间)。"""
    records: List[dict] = []
    for job in job_dirs_with_meta:
        job_dir = data_root / "jobs" / job["id"]
        verdicts = report_render.extract_all_op_verdicts(job_dir)
        for v in verdicts:
            op = v.get("op_name") or job.get("op_name") or ""
            # rel_path 解析出的 level 优先; 缺失 (评测中断/编译失败) 时用算子名查表兜底
            level = v.get("level") or _op_level_map().get(op, "") or _NO_LEVEL
            records.append({
                "op_name": op,
                "level": level,
                "verdict": v.get("verdict"),
                "compiled": v.get("compiled"),
                "correctness": v.get("correctness"),
                "case_pass": v.get("case_pass"),
                "case_total": v.get("case_total"),
                "score": v.get("score"),
                "alias": job.get("alias") or "",
                "version": job.get("version"),
                "created_at": job.get("created_at") or "",
                "job_id": job.get("id"),
            })
    return records


def _dedup_best(records: List[dict]) -> List[dict]:
    """每个算子只留最优: score 最高 (None 视作 -1), 并列取 created_at 最新。"""
    best: Dict[str, dict] = {}
    for r in records:
        key = r["op_name"]
        cur = best.get(key)
        if cur is None:
            best[key] = r
            continue
        rs = r["score"] if isinstance(r["score"], (int, float)) else -1.0
        cs = cur["score"] if isinstance(cur["score"], (int, float)) else -1.0
        if (rs, r["created_at"]) > (cs, cur["created_at"]):
            best[key] = r
    return list(best.values())


def _dedup_latest(records: List[dict]) -> List[dict]:
    """每个算子只留最新: created_at 最新, 并列取 version 最大 (version 缺失视作 -1)。"""
    latest: Dict[str, dict] = {}
    for r in records:
        key = r["op_name"]
        cur = latest.get(key)
        rv = r["version"] if isinstance(r["version"], int) else -1
        if cur is None:
            latest[key] = r
            continue
        cv = cur["version"] if isinstance(cur["version"], int) else -1
        if (r["created_at"], rv) > (cur["created_at"], cv):
            latest[key] = r
    return list(latest.values())


# 口径 → 去重函数 (all 不去重)
_DEDUP = {"best": _dedup_best, "latest": _dedup_latest}
_MODES = ("best", "latest", "all")


def _stats_with_levels(records: List[dict]) -> dict:
    """对一组记录算总体 + 分级统计。"""
    overall = _blank_stats()
    by_level: Dict[str, dict] = {}
    for r in records:
        _accumulate(overall, r)
        lvl = r.get("level") or _NO_LEVEL
        by_level.setdefault(lvl, _blank_stats())
        _accumulate(by_level[lvl], r)
    levels = [
        {"level": lvl, **_finalize(by_level[lvl])}
        for lvl in _LEVEL_ORDER if lvl in by_level
    ]
    return {"overall": _finalize(overall), "levels": levels}


def build_report(aliases: List[str], mode: str, data_root: Path) -> dict:
    """主入口: 返回模板渲染用的报告结构。

    Returns:
        {
          "mode": "best"|"latest"|"all",
          "aliases": [...],                  # 选中的实验名
          "experiments": [                   # 每个实验一项
              {"alias": str, "overall": {...}, "levels": [{...}]}
          ],
          "combined": {"overall": {...}, "levels": [{...}]},  # 选中实验合并总览
        }
    """
    mode = mode if mode in _MODES else "best"
    dedup = _DEDUP.get(mode)   # all → None (不去重)
    jobs = db.jobs_by_aliases(aliases)

    # 按 alias 分组
    by_alias: Dict[str, List[dict]] = {a: [] for a in aliases}
    for j in jobs:
        by_alias.setdefault(j.get("alias") or "", []).append(j)

    experiments = []
    all_records: List[dict] = []
    for alias in aliases:
        recs = _collect_records(by_alias.get(alias, []), data_root)
        if dedup:
            recs = dedup(recs)
        all_records.extend(recs)
        # 逐任务明细 (按 level 档 → 算子名 排序), 供前端 <details> 钻取每个统计涉及的任务
        recs_sorted = sorted(
            recs,
            key=lambda r: (_LEVEL_ORDER.index(r.get("level") or _NO_LEVEL)
                           if (r.get("level") or _NO_LEVEL) in _LEVEL_ORDER else 99,
                           r.get("op_name") or ""),
        )
        experiments.append({"alias": alias, "records": recs_sorted,
                            **_stats_with_levels(recs)})

    # combined: best/latest 跨实验同名算子再去重一次 (全局最优/最新), all 直接合并
    combined_records = dedup(all_records) if dedup else all_records

    return {
        "mode": mode,
        "aliases": aliases,
        "experiments": experiments,
        "combined": _stats_with_levels(combined_records),
    }


def _safe_name(s: str) -> str:
    """把 alias / op 名里不适合做文件名的字符替换掉。"""
    out = "".join(c if (c.isalnum() or c in "._-") else "_" for c in (s or ""))
    return out or "unnamed"


def build_experiment_zip(
    aliases: List[str], mode: str, data_root: Path,
) -> Optional[Tuple[bytes, str]]:
    """把一个/多个实验 (alias) 下、按 mode 去重后的每个算子, 打成一个 zip。

    口径与 build_report 完全一致 (同样 best/latest/all 去重), 所见即所得。
    每个算子一个目录 (all 口径同名多版本时目录名追加 __v<ver>_<job8> 区分):
        <op>/<op>.txt        用户上传的 kernel 源码
        <op>/<op>.log        per-op 日志 (MKB 的 op_logs/<op>.log, 或 raw.log_path)
        <op>/report.json     该算子完整评测结果 (含 verdict/score + 原始 raw,
                             cann_bench 的 compilation_error 等都在 raw 里)
    根目录另附:
        _summary.csv         一行一个算子的速查表
        _summary.json        build_report 的完整聚合统计

    Returns (zip_bytes, filename), 没有任何算子记录时返 None (上层报 404)。
    """
    report = build_report(aliases, mode, data_root)
    records: List[dict] = []
    for e in report.get("experiments", []):
        records.extend(e.get("records", []))
    if not records:
        return None

    # 缓存每个 job 的 result.json ops (按算子名索引), 拿 raw + log_path
    raw_cache: Dict[str, Dict[str, dict]] = {}

    def _job_ops(job_id: str) -> Dict[str, dict]:
        if job_id not in raw_cache:
            ops_by_name: Dict[str, dict] = {}
            try:
                d = json.loads((data_root / "jobs" / job_id / "result.json").read_text())
                for o in (d.get("ops") or []):
                    ops_by_name[o.get("op") or ""] = o
            except (OSError, json.JSONDecodeError):
                pass
            raw_cache[job_id] = ops_by_name
        return raw_cache[job_id]

    # all 口径同名算子可能多条 → 目录名要区分
    name_counts = Counter(r.get("op_name") or "" for r in records)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for r in records:
            op = r.get("op_name") or "unknown"
            job_id = r.get("job_id") or ""
            job_dir = data_root / "jobs" / job_id
            folder = _safe_name(op)
            if name_counts[op] > 1:
                folder = f"{folder}__v{r.get('version')}_{job_id[:8]}"

            # 1. 源码
            src = job_dir / "uploads" / f"{op}.txt"
            if src.is_file():
                zf.write(src, arcname=f"{folder}/{op}.txt")

            # 2. per-op 日志 (MKB raw.log_path 优先, 退到 op_logs/<op>.log)
            op_dict = _job_ops(job_id).get(op, {})
            raw = op_dict.get("raw") if isinstance(op_dict.get("raw"), dict) else {}
            log_rel = (raw or {}).get("log_path")
            log_src = None
            if log_rel and (job_dir / log_rel).is_file():
                log_src = job_dir / log_rel
            elif (job_dir / "op_logs" / f"{op}.log").is_file():
                log_src = job_dir / "op_logs" / f"{op}.log"
            if log_src is not None:
                zf.write(log_src, arcname=f"{folder}/{op}.log")

            # 3. per-op 报告 (聚合记录 + 原始 op 字典)
            report_obj = {**r, "raw_op": op_dict}
            zf.writestr(
                f"{folder}/report.json",
                json.dumps(report_obj, indent=2, ensure_ascii=False, default=str),
            )

        # 速查表 + 完整聚合统计
        sio = io.StringIO()
        w = csv.writer(sio)
        w.writerow(["op_name", "level", "verdict", "score", "case_pass",
                    "case_total", "version", "alias", "job_id", "created_at"])
        for r in records:
            w.writerow([r.get("op_name"), r.get("level"), r.get("verdict"),
                        r.get("score"), r.get("case_pass"), r.get("case_total"),
                        r.get("version"), r.get("alias"), r.get("job_id"),
                        r.get("created_at")])
        zf.writestr("_summary.csv", sio.getvalue())
        zf.writestr("_summary.json",
                    json.dumps(report, indent=2, ensure_ascii=False, default=str))

    alias_tag = _safe_name("_".join(aliases))[:60] or "experiment"
    return buf.getvalue(), f"experiment_{alias_tag}_{mode}.zip"
