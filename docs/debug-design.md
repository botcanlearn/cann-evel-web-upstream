# 远端 Debug 接口设计方案

> 状态:Phase 1 + Phase 2 已实现并上板验证(2026-06-02)。本文档是 cann-evel-web debug 能力的权威设计,
> 含架构、跨仓分工、数据契约、已敲定的运营约定、对现有评测的影响、风险与分阶段交付。

## 1. 目标与闭环

最终目标:**让 cc 多轮(`cpk-gen-claude`)agent 在上板迭代中,通过 debug 拿到"可执行的病因",
据此修 kernel、提高评测分数。**

```
agent 生成 kernel ──try_kernel──▶ 评测 ──▶ verdict + score
                                          │
            ┌─────────────────────────────┘ (没过 / 分低)
            ▼
   按 verdict 选 debug mode ──debug_kernel──▶ 上板诊断 ──▶ 结构化病因
            │                                               │
            └────────── 据病因改 kernel ◀───────────────────┘
                              │
                              └──try_kernel(下一版)──▶ 分数↑
```

核心:debug 产出必须和 agent 刚拿到的 verdict 对得上。verdict → mode 映射:

| eval verdict | 推荐 debug mode | agent 能学到 | 典型修法 |
|---|---|---|---|
| `timeout_fail`(卡死) | **plog** | 卡在哪 / Alloc-Free 不配对 / EnQue-DeQue 死锁 | 补 Free、配对队列 |
| `runtime_fail` / 崩溃 | **coredump** →(不清晰)**memcheck** | 调用栈 / 空指针 / 越界 | 修指针、改 offset |
| `accuracy_fail`(结果错) | **memcheck** + **run(DumpTensor)** | 多核踩踏 / 越界写脏数据;中间 tensor 数值 | 修 DataCopy 长度、对齐 |
| `compile_fail` | (现有编译日志已够,debug 不介入) | — | — |
| `passed` 但 perf 分低 | ⚠️ 不在范围 | crash-debug 治不了性能 | — |

> **诚实边界**:本方案基于 cannbot-skills `ascendc-crash-debug` 的 `crash_workflow.md`,
> 覆盖卡死/崩溃/内存错误,帮 agent 跨 **fail→pass**(涨幅最大)。**perf 那 50 分的调优不在范围**
> (需另做 msprof profiling mode,未来再议)。

## 2. 架构与跨仓分工(已定稿)

cc 多轮 = `cpk-gen-claude`(`gen_claude.py`),一个带自定义工具的 Claude SDK agent,
本机**无 NPU 板子**,只通过 HTTP 调远端评测服务。它已有 `--with-device` 上板反馈循环
(`try_kernel` 工具 → `eval_client.submit_and_wait` → eval-web `/api/v1/submit`)。
**debug 完全照抄 `try_kernel` 的形态,做成它的兄弟。**

| 仓库 | 做什么 | 改动 | 推送 |
|---|---|---|---|
| **cann-evel-web** | debug API(`/api/v1/debug`)+ `debug_runner.py` + worker 按 kind 分发 + db 加列 | 新增1 + 改3 文件 | 现分支 |
| **cann-prompt-kit (cpk)** | `--with-debug` 开关 + `--debug-iters` + `debug_kernel` 工具 + `debug_and_wait` + prompt 注入 | 改 4 文件 | **推 main 要授权** |
| 评测服务器(部署) | 装 cannbot-skills(只读),`debug_runner` 直接调其 `parse_plog.py` | 部署步骤 | — |
| **cann-bench** | **零改动**(memcheck 注入 per-job CMakeLists 副本,不碰原仓) | — | — |
| **cann-wiki-skills** | **不参与**(debug 不是 skill,是 cpk 里的 agent 工具) | — | — |

消费方唯一:**cc 多轮**。cpk 的 OpenAI 路径(`gen_openai`)不接 debug。
**cpk 里 `scripts/run_eval.sh` / `scripts/run_cannbench_20.sh` / `skills-lock.json` 不碰。**

## 3. debug 模式

| mode | 对应流程 | 服务端真实动作 | 复用 |
|---|---|---|---|
| `plog` | 卡死/挂起 | 套 `ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3` 跑现有 run + 硬 timeout → 收 plog → 调 `parse_plog.py` | 现有 run 外套环境变量,build 不改 |
| `coredump` | 崩溃 | `ulimit -c unlimited` 跑 → `gdb -batch -ex bt -ex "bt full"` 抓栈 | 现有 run + 一条 gdb |
| `memcheck` | 内存错误 | sed 注入 sanitizer flag 进 **job 的 CMakeLists 副本** → build → eval 入口包进 `mssanitizer --tool=memcheck` → grep ERROR/WARNING | per-job 工作区隔离,不碰 cann-bench |
| `run` | printf/DumpTensor | 原样跑,抓全 stdout(模型自己插桩后看数值) | 现有 run |

> **memcheck 可行性已探明**:cann-bench kernel 由 bisheng 编,`KERNEL_COMPILE_FLAGS =
> "--npu-arch=dav-2201 -xasc"` 硬编码在 `examples/direct_launch_example/CMakeLists.txt`。
> 因评测服务本就把 example 整目录复制成 per-job 工作区(`prepare_job_workspace_cb`),
> memcheck 在**该 job 自己的 CMakeLists 副本**里注入 sanitizer flag 即可,**原仓和评分零影响**。

## 4. 数据契约

### 服务端 API(与 eval 一套异步契约)
```
POST /api/v1/debug
   入参: mode = plog|coredump|memcheck|run
         device_id
         + (job_id=<复用已评测源码>  或  files=<独立上传 .txt>)
   出参: 202 {debug_id, status_url, result_url, mode, debug_of}
GET  /api/v1/debug/{debug_id}          → 轮询 status/phase
GET  /api/v1/debug/{debug_id}/result   → 结构化 findings + 原始日志下载链接
```
`/api/v1/help` 补 debug 用法 + verdict→mode 映射表。

### debug_result.json
```json
{
  "mode": "memcheck",
  "verdict": "memory_error",          // hang|crash|memory_error|clean|inconclusive
  "summary": "1 ERROR (多核踩踏), 结果被写脏",
  "findings": [
    {"type": "Multi-core Overwrite", "severity": "warning",
     "hint": "多核写重叠 GM 区, 至少一个核写入", "evidence": "..."}
  ],
  "raw_log_url": "/download/{debug_id}/memcheck_report_raw.txt",
  "device_id": 8, "duration_s": 92
}
```
- plog: `{verdict:"hang", suspected:["Alloc/Free 不配对"], last_op, excerpt}`
- coredump: `{verdict:"crash", frames:[...], cause:"空指针解引用"}`
- memcheck: findings 用 6 类(Illegal Read/Write、多核踩踏、非对齐、非法释放、泄漏、未用内存)

### cpk 侧消费(debug_kernel 工具)
```
agent ──debug_kernel(job_id, mode)──▶ eval_client.debug_and_wait ──▶ /api/v1/debug
      ◀── _summarize_debug_result(findings) ── 给 agent 的自然语言病因摘要
```

## 5. 已敲定的运营约定

| 项 | 决定 | 落点 |
|---|---|---|
| **开关** | `--with-debug` **默认关**,必须显式指定 agent 才有 `debug_kernel` 工具 | cpk `gen_claude` |
| **限次** | `--debug-iters` 默认 **3**(per-op,counted like `try_count`,到顶拒绝再调);无服务端并发阀 | cpk `claude_sdk.py` 计数 |
| **产物保留** | **第一版全部保留**(core 文件、plog、memcheck 日志都留,不即删、不 TTL);测试后再调 | eval-web debug job 目录 |
| **鉴权** | **只靠 `--with-debug`**;不加服务端 env 总闸、不加 token;debug API 与 submit 同姿势开放 | — |

> 唯一闸门就是 agent 启动时带没带 `--with-debug`:没带 → agent 根本没有 debug_kernel 工具,
> 自然不会调。这是最省的设计,符合"只靠 --with-debug"。

## 6. 对现有评测的影响

| 方面 | 影响 |
|---|---|
| **评分 / 排行** | **零影响** —— debug 旁路:db `kind='debug'`,不计 version、不进 `/experiments` 聚合、不调 cann-bench 评分逻辑 |
| **卡池争用** | **无冲突** —— cc 多轮每个算子独占一张卡(`card_worker`),agent 串行 `await`:eval(try_kernel)和 debug(debug_kernel)在同一张卡上先后跑,永不并发 |
| **db schema** | 加列 `kind DEFAULT 'eval'` / `debug_mode` / `debug_of`,向后兼容,老 job 不受影响 |
| **inotify EMFILE** | debug 起 mssanitizer/gdb 等额外进程;因复用 worker 池、并发被夹死,总量可控;memcheck 较重,上线盯 inotify |
| **磁盘** | 第一版全保留(含可能 GB 的 core)→ 需人工盯磁盘,测试后再上 core 即删/TTL |
| **安全** | debug 只诊断调用方自己提交的 kernel(或自己的 job_id),只读、同 eval 沙箱,沿用 `parse_txt`/op-name 校验 |

## 7. 风险

1. **memcheck 是唯一"真活"**:bisheng 注入 sanitizer flag 能否编过、mssanitizer 能否 wrap 住
   torch 动态加载的 `_C.so` —— 需上板 PoC 验证(Phase 2 第一步)。plog/coredump/run 风险低。
2. **debug 自身挂死**:debug 跑的就是会挂的代码,timeout 到了必须**进程组强杀**释放卡。
3. **产物全留的磁盘风险**:core 文件可能 GB 级,第一版全留,需人工盯,测后即调。

## 8. 分阶段交付

- **Phase 1(低风险闭环)**:`plog` + `coredump` + `run` + `/api/v1/debug` 三接口 + worker 按 kind 分发 +
  db 列;cpk 侧 `--with-debug` + `--debug-iters` + `debug_kernel` 工具 + prompt 注入。复用现有 run,不碰 build。
- **Phase 2(memcheck)✅ 已完成(2026-06-02 上板验证)**:`_debug_memcheck` 往 per-job
  根 CMakeLists 的 `KERNEL_COMPILE_FLAGS` 注入 `-sanitizer -g` 重编 +
  `mssanitizer --tool=memcheck -- python -m kernel_eval.cli eval --no-subprocess-isolation`,
  grep `====== ERROR/WARNING:` + `#0` 帧 → 6 类 findings(按"类型+kernel 位置"去重)。
  PoC 用 `92dd44f153f1`(mla_prolog aicore exception)验证:精确定位到
  `mla_prolog_kernel.cpp:106:5` 的 illegal read。
  - 关键点:① mssanitizer 用 GNU getopt,必须 `--` 隔断否则吞 `python -m` 的 `-m`;
    ② bisheng 接受 `-sanitizer`,带 `-g` 才有 file:line;③ torch 内存池下 GM 越界理论上
    可能漏检(无 SanitizerReportMalloc/Free),但 kernel 内非法读/非对齐仍可检出。
- **Phase 3(打磨)**:产物 core 即删 / TTL;按测试反馈调 `--debug-iters`、mode 优先级。
- **(未来)`profile` mode**:碰 perf 那 50 分,基于 msprof,不在本方案范围。

## 9. 实现清单(文件级)

### cann-evel-web
- 新增 `src/debug_runner.py` — `prepare`(复用 `eval_runner.prepare_job_workspace_cb`/`assemble_cb`)+
  `run_plog`/`run_coredump`/`run_memcheck`/`run_capture` + `run_debug` 总入口 → 落 `debug_result.json`
- 改 `src/worker.py` — `_worker_loop` 按 `job["kind"]` 分发 eval / debug
- 改 `src/db.py` — 加 `kind`/`debug_mode`/`debug_of` 列;experiment 聚合与 jobs 列表 `WHERE kind='eval'`
- 改 `src/app.py` — `POST /api/v1/debug` + `GET /api/v1/debug/{id}` + `/result`;`/api/v1/help` 补 debug

### cpk(推 main 要授权;不碰 run_eval.sh / run_cannbench_20.sh / skills-lock.json)
- 改 `src/cann_prompt_kit/cli/gen_claude.py` — `--with-debug`/`--debug-iters` + `make_debug_callback`
- 改 `src/cann_prompt_kit/adapters/claude_sdk.py` — `debug_kernel` 工具(`mcp__kernel__debug_kernel`)+ 计数
- 改 `src/cann_prompt_kit/eval_client.py` — `debug_and_wait` + `_summarize_debug_result`
- 改 `src/cann_prompt_kit/prompt/assembler.py` — `--with-debug` 时注入调试引导(借鉴 crash_workflow.md 决策树)

### 部署
- 评测服务器装 cannbot-skills(只读),`debug_runner` 引用其 `parse_plog.py`;确保容器有 `mssanitizer` / `gdb`
