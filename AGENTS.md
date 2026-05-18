# AGENTS.md

> 📝 **本文档中所有 `<host>` `<DATA_ROOT>` 是占位符**, 表示部署后的实际地址 / 数据目录. 真实值按部署环境填.

给来这个仓做增量开发的 AI 编程 agent (或新开发者) 的快速 onboarding 文档.
配 `README.md` 一起看 — README 偏部署 / 用法, AGENTS.md 偏 **代码本身的形状**.

---

## 这是什么

一个 **薄 web 调度层**, 把 LLM/agent 生成的 AscendC 算子 .txt 接收, delegation 给:
- **AKB** (`AscendCKernelBench` 仓): anti-hack 规则 (subprocess 调) + 编译评测 (6-string 格式)
- **cann-bench** 仓: 编译评测 (4-string 格式). 不做 web-side anti-hack, 由 cann-bench 自己的
  build + APIGuard + accuracy_eval 兜底.

我们**不重写规则**, **不写编译器**, **不维护算子 reference**, 只做:
1. HTTP 接收 / 落盘 / 持久化
2. 队列 + 调度 + 进度跟踪
3. Subprocess 调 AKB / cann-bench
4. 解析它们的输出 → 渲染 HTML 报告 / 返 JSON API

---

## 文件清单

```
cann-eval-web/
├── Dockerfile                       # 占位 BASE_IMAGE, 部署时 --build-arg 换
├── requirements.txt                 # fastapi/uvicorn/jinja2/python-multipart/pyyaml
├── README.md                        # 部署 + 用法
├── AGENTS.md                        # 本文件
├── src/
│   ├── __init__.py
│   ├── app.py                       # FastAPI 路由 (HTML + JSON API). 入口
│   ├── db.py                        # SQLite jobs 表 + 进度 + group/version
│   ├── eval_runner.py               # build/eval/collect 全流程, _eval_cann_bench / _eval_mkb 双后端
│   ├── anti_hack.py                 # parse_txt + format detect; AKB subprocess 包装 (cann-bench 不在 web 校验)
│   ├── worker.py                    # 后台 daemon thread, 从 db 队列 pop job
│   ├── report_render.py             # result.json → 模板 context (verdict 徽章 / 下载链接)
│   ├── static/style.css             # 蓝/紫双主题, 进度条, 徽章
│   └── templates/
│       ├── base.html                # 公共布局, 顶栏角色徽章
│       ├── upload.html              # 人服务首页 (上传表单)
│       ├── upload_agent.html        # agent 服务首页 (API 文档)
│       ├── jobs.html                # 人服务历史 (批量摘要)
│       ├── jobs_agent.html          # agent 服务历史 (单 op 细化)
│       ├── job_status.html          # 状态页 (进度条 + 轮询)
│       └── report.html              # 报告页 (失败拆 3 类)
└── data/                            # 运行时落盘 (sqlite + jobs/<id>/), .gitignore 排除
```

7 个 python 文件 + 7 个模板.

---

## 核心数据流

```
POST /upload (人) 或 /api/v1/submit (agent)
   ↓ (app.py 校验文件 + alias + device_id)
db.new_job_with_group(...)  → job_id
落盘 <DATA_ROOT>/jobs/<id>/uploads/<op>.txt
   │
   ↓ (worker.py daemon 线程从 db.pop_queued() 拿到 job)
eval_runner.evaluate_submission(job_id, device_id, ...)
   │
   ├─ Phase 1: 解析 .txt + 检测 format (4 vs 6 strings)
   │     db.update_progress(phase="anti_hack")
   │
   ├─ Phase 2: 按 format 分发
   │     ┌─ cann-bench: _eval_cann_bench
   │     │     (无 web-side anti_hack; parse 失败直接走 anti_hack_fail verdict)
   │     │     assemble_cb → cann-bench/.../csrc/ops/<op>/
   │     │     run_eval_cb → bash scripts/run_evaluation.sh
   │     │     verdict 用 cann-bench 报告的 compilation_error / subprocess_failure_reason
   │     │     / cases[].status / cases[].error_msg 派生
   │     └─ mkb (AKB): _eval_mkb
   │           anti_hack.validate_mkb_via_akb (subprocess 调 AKB tools/check_hack.py --json-output)
   │           assemble_mkb → AKB/output/.../<op>.txt
   │           起 watcher daemon 数 result_*.json 推 db.compile_done
   │           run_eval_mkb → bash run_cc_static.sh
   │     db.update_progress(phase="compiling", compile_total=N, compile_done=...)
   │
   ├─ Phase 3: collect_artifacts_*
   │     reports / _compile_logs / _quarantine / mkb_run / csrc_ops 拷到 <DATA_ROOT>/jobs/<id>/artifacts/
   │     db.update_progress(phase="collecting")
   │
   └─ 返聚合 result dict (含 per-op verdict + violations + raw)
          ↓
worker.py: report_render.save_result_json(job_dir, result)
worker.py: eval_runner.pack_artifacts(job_dir)  → artifacts.tar.gz
db.update_status(status="done", phase="done")
```

---

## 关键设计决策 (改前看, 不要推翻)

### 1. AKB anti-hack 不在 web 内嵌, 走 subprocess
- **为什么**: AKB 是规则 source of truth, 我们抄一遍会同步漂移
- **代码**: `anti_hack.validate_mkb_via_akb()` shell out 到 `python tools/check_hack.py --json-output <out>`
- **AKB 改规则**: web 不动 (subprocess 自动拿新), 但要确认 AKB `tools/check_hack.py` 还接受 `--json-output`

### 2. cann-bench 不做 web-side anti-hack
- **为什么**: cann-bench 仓的 anti-hack 规则源是 `agent_gen/prompt_generators/prompt_utils.py`
  里的 `ANTI_HACK_RULES` 文字(给 prompt 用), 没有可执行 verifier。web 不复刻 regex。
- **实际兜底**: 由 cann-bench 自己的 (a) bisheng/g++ build (违反 anti-hack 的写法基本会编译挂)
  + (b) `kernel_eval/security/api_guard.py` 运行时 timing API 防篡改 + (c)
  `accuracy_eval` 的 output type/shape/dtype 检查 来抓 hack
- parse 失败 (.txt exec 错/缺变量/类型错) 仍走 `anti_hack_fail` verdict, 保持对外 API
  跟 MKB 对齐
- 想加 web-side 校验需要先在 cann-bench 仓加 `tools/check_hack.py --json-output`,
  再仿 AKB subprocess delegation 接进来

### 3. 单 worker daemon thread + FIFO 队列
- **为什么**: NPU + cann-bench/AKB 工作区共享, 不可重入. 多 worker 会写文件 race
- **代码**: `worker.py:run_forever()` 单进程单线程
- **要并发**: 通过**多容器 + per-容器独立工作区 + 独立 NPU 卡** 实现, 不在单容器内启多 worker thread

### 4. 服务角色 (`SERVICE_ROLE=human|agent`) 决定 UI 而不是逻辑
- 同一份代码, env 一改就变 UI 风格
- 模板 `base.html` `body.role-{human,agent}` class + style.css 主题色
- `/upload` POST 在 agent role 返 403, 强制 agent 走 `/api/v1/submit`

### 5. group_id + version 只在 agent role 启用
- 公式: `group_id = "{alias}::{op_name}"`, version 是同 group 第几次 (从 0 起, BEGIN IMMEDIATE 防 race)
- 老 db 自动 ALTER 加列, 历史 job group_id='', version=0
- human service 的 jobs.html 不显示这俩

### 6. SQLite ALTER TABLE 渐进升级 (不写 migrations 框架)
- 启动时 `PRAGMA table_info` 扫现有列, 缺啥加啥
- db.py: `if "newcol" not in cols: ALTER TABLE jobs ADD COLUMN newcol ...`
- 该模式适合小工具, 不要替换为 ORM / Alembic

### 7. 公网 URL 参数化 (PUBLIC_BASE_URL / PEER_BASE_URL)
- 模板和 /api/v1/help 不写死 host:port, 用 `{{ self_url }}` / `{{ peer_url }}`
- 部署时 docker run -e 设公网 URL
- 不设则 fallback `http://localhost:<port>`

### 8. /api/v1/help 是 agent 自助接入入口
- agent skill 里只有一句"先 GET /api/v1/help"
- 该 endpoint 返 markdown, 含 3 步法 + curl 示例 + 字段说明 + 错误码
- 加新 API endpoint / 字段时, 同步更新 /api/v1/help 内容

---

## 调试: 重要文件位置

每个 job 落盘在 `<DATA_ROOT>/jobs/<job_id>/`:

| 路径 | 内容 |
|---|---|
| `result.json` | web 聚合 verdict (含 ops + violations + raw) |
| `eval_stdout.log` | 评测脚本完整 stdout/stderr |
| `akb_check_stdout.log` | (agent 路径) AKB check_hack subprocess 输出 |
| `artifacts/_compile_logs/compile_round_*.log` | bisheng + g++ 完整日志 |
| `artifacts/_quarantine/<op>/` | 编译失败 op 的隔离源码 |
| `artifacts/csrc_ops/<op>/` | (cann-bench) 编译过的 op 工程 |
| `artifacts/reports/eval_*.json` | (cann-bench) 评测器原始报告 |
| `artifacts/mkb_run/result_*.json` | (AKB) 评测器原始结果 |
| `artifacts.tar.gz` | 上面所有 artifacts/ 的一键打包 |

`<DATA_ROOT>` = 部署时 `CANN_EVAL_DATA` env 指向的目录.

SQLite 的 `jobs` 表在 `<DATA_ROOT>/jobs.db`, 列含义见 `src/db.py` 顶部 docstring.

---

## 跟外部仓的耦合 (contract)

| 外部依赖 | 用途 | 我们假设的 contract |
|---|---|---|
| `AscendCKernelBench/tools/check_hack.py` | anti-hack 校验 | 接受 `<submissions_dir> --json-output <path>`, 退出码 0/1, json 含 `summary` + `ops[op]={passed, overall, issues, ...}` |
| `AscendCKernelBench/run_cc_static.sh` | 评测 pipeline | 接受 `ASCEND_RT_VISIBLE_DEVICES + STRATEGY + CATEGORIES + RUNS` env, 写 `output/.../result_<cat>.json` |
| `AscendCKernelBench/dataset.py` | op→category 映射 | python 模块, 可 `from dataset import dataset` |
| `cann-bench/scripts/run_evaluation.sh` | cann-bench 评测器 | 接受 `--source-dir --no-perf --device-id --case-id`, 写 `reports/eval_*.json` |

外部仓改了 contract, web 这边要适配 (例如 AKB 改 check_hack 字段, web 解析处要跟改).

---

## 本地开发 (无 NPU 也能起)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 起服务 — 路径全占位 dummy, eval 真跑会失败但 UI / 路由 / anti_hack / sqlite 都能验
mkdir -p ./data /tmp/dummy_cb /tmp/dummy_akb
SERVICE_ROLE=human \
CANN_EVAL_DATA=./data \
CANN_BENCH_REPO=/tmp/dummy_cb \
AKB_REPO=/tmp/dummy_akb \
EVAL_NPU_DEVICE_ID=0 \
PUBLIC_BASE_URL=http://localhost:8765 \
PEER_BASE_URL=http://localhost:8766 \
uvicorn src.app:app --reload --port 8765
```

- `--reload` 改代码自动热更
- 改 `SERVICE_ROLE=agent` + `--port 8766` 起 agent role 验另一套 UI
- 起两个 server (不同端口 + 不同 CANN_EVAL_DATA + 不同 SERVICE_ROLE) 可以本地模拟双服务部署

测 anti_hack / parse_txt 这种纯逻辑直接 unit:

```bash
python3 -c "
import sys; sys.path.insert(0, '.')
from src import anti_hack
parts, fmt = anti_hack.parse_txt(open('your.txt').read())
print(fmt, anti_hack.validate_cann_bench(parts, 'op_name'))
"
```

模板渲染验证 (不用起 server):

```bash
python3 -c "
from jinja2 import Environment, FileSystemLoader
env = Environment(loader=FileSystemLoader('src/templates'))
for t in ['base.html', 'upload.html', 'upload_agent.html', 'jobs.html', 'jobs_agent.html', 'job_status.html', 'report.html']:
    env.get_template(t)
    print(f'  ✓ {t}')
"
```

---

## 路线图候选 (TODO, 仅作参考)

- (可选) cann-bench 仓加 `tools/check_hack.py` 把 `ANTI_HACK_RULES` 文字做成可执行
  verifier, web 再走 subprocess delegation (跟 AKB 对称). 当前选择不做, 让 cann-bench
  build/runtime guard 兜底.
- 数据自动清理 (N 天前的 jobs 转归档, 释放磁盘)
- `/api/v1/groups/<group_id>` 列出 agent 同 group 的所有 version
- 性能指标 (perf) 加可视化趋势 (agent 多版本 vs baseline)
- (可选) auth: API token 限制 agent 调用
- (可选) `/api/v1/spec` endpoint 暴露算子 reference + few-shot, 让 agent 完全自助
