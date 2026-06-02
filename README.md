# cann-eval-web

> 📝 **本文档中所有 `<host>` `<DATA_ROOT>` 是占位符**, 表示部署后的实际服务器地址 / 数据目录. 真实值按部署环境填.

Kernel evaluation web service. 让算子作者 (人 or LLM agent) 上传一个 `.txt`,
后台跑 anti-hack 校验 + 编译 + 上 NPU 评测 + 出报告, 不用懂 cann-bench /
AscendCKernelBench (AKB) 的 build/install/golden/schema 同步等基础设施。

---

## 访问方式

镜像同一份, **角色由 `SERVICE_ROLE` env 决定**, 部署时按需起 1 个或 2 个容器:

| 角色 | 默认端口 | 谁用 | 怎么用 |
|---|---|---|---|
| **human** | 8765 | 团队成员 (浏览器) | 打开 `http://<host>:8765/`, 上传 `.txt`, 等几分钟看报告页 |
| **agent** | 8766 | 程序 (curl / requests / agent loop) | `curl http://<host>:8766/api/v1/help` 拿到完整 markdown 用法说明, 按文档自助接入 |

**两个角色互相独立** — 各自的容器 + 数据目录 + AKB 工作区 + NPU 卡完全隔离, 一个崩了另一个照跑.

按你的场景挑要起哪些:

| 场景 | 起哪些 |
|---|---|
| 只有团队成员手动提交 | 只起 **human** (8765) |
| 只有 agent 程序在跑, 没人手动用 | 只起 **agent** (8766) |
| 团队 + agent 都用, 互不抢资源 | 都起 (8765 + 8766) |
| 想多人/多 agent 高并发 | 起 N 个, 各自不同 NPU + 不同工作区 + 不同端口 (例: human 一份 + agent 三份) |

每多一份就 `docker run` 一次, env 改: `CANN_EVAL_PORT` / `SERVICE_ROLE` / `EVAL_NPU_DEVICE_ID` / `AKB_REPO` / `CANN_EVAL_DATA` / `PUBLIC_BASE_URL` / 容器名.

**注意**: agent 角色的 UI 也能浏览器开 (调试看历史用), 但 HTML 上传表单被禁 (返 403), 强制 agent 走 API. 想走 API agent 可以查 `/api/v1/help` (markdown 文档), `/openapi.json` 或 `/docs` (Swagger).

### Agent skill 模板 (对接进 agent 框架时直接粘)

> 算子评测服务在 `http://<host>:8766`. 启动时先 GET `http://<host>:8766/api/v1/help` 学会用法, 可以按照用法**提交算子 .txt**、**查询状态**、**取结果**.

实际接入时把 `<host>` 换成真实部署地址 (放在 agent 的本地配置 / env, 不要硬编码进 prompt 仓).

---

## 部署到新服务器

### 1. 前置依赖

| 依赖 | 用途 | 怎么准备 |
|---|---|---|
| Linux + Docker (≥ 20.x) | 容器运行时 | 一般机器自带, 没装 `apt install docker.io` 或类似 |
| 一台带 Ascend NPU + CANN 8.5+ + bisheng 的 host | 编译 + 评测 | 通常厂方/集群已配好; 需要 `npu-smi` `set_env.sh` `libhccl.so` 都 OK |
| 含 CANN + torch_npu 的 base docker image | 我们的 image FROM 它 | 例 `cann8.5_pt2.8.0_glm_aarch_image:v0.1`(华为内部) 或同类 |
| 网络: 入站 8765 + 8766 开放 (源 IP 视环境) | 给浏览器 + agent 访问 | 找运维 / 安全组配置 |

### 2. 拉本仓代码 + 准备工作区

```bash
# 在 host 上选一个根目录, 后续叫 <DATA_ROOT> (例 /opt/cann-eval, /srv/cann-eval, 任意)
mkdir -p <DATA_ROOT>
cd <DATA_ROOT>

# 拉 web 仓 (必装)
git clone https://gitcode.com/zhangky_gitcode/cann-evel-web cann-eval-web

# 拉 AKB 仓 — 每个要起的服务实例需要一份独立工作区, 防互相 build 覆盖.
# 例: 只起 human → 1 份; 只起 agent → 1 份; 都起 → 2 份.
git clone https://gitcode.com/qq_41667743/AscendCKernelBench AscendCKernelBench           # 给 human 服务用
git clone https://gitcode.com/qq_41667743/AscendCKernelBench workspaces_agent/AscendCKernelBench  # 给 agent 服务用 (不起 agent 可省)

# (可选, 用 4-string cann-bench 后端再拉) — 不用 4-string 可不拉
git clone <cann-bench 仓 URL> cann-bench
```

### 3. Build docker image

```bash
cd <DATA_ROOT>/cann-eval-web
docker build \
    --build-arg BASE_IMAGE=<你们的含 CANN base image, 例 cann8.5_pt2.8.0_glm_aarch_image:v0.1> \
    -t cann-eval-web:latest .
```

### 4. 启动容器 (按需起 1 个或多个)

下面给 human + agent 两个示例命令, **按需选起**(只起 human 就跳过 agent 那段, 反之亦然; 想起更多实例就再复制一份, 改 env 里端口/角色/NPU/工作区/数据目录/容器名).

> **并发开关 = `CANN_EVAL_DEVICE_POOL`**. 下面示例给 human 分了卡 `0–7`、agent 分了卡 `8–15`, 各起 8 路 worker → 多文件提交自动铺到各卡并行. 想单卡串行就删掉 `CANN_EVAL_DEVICE_POOL` / `CANN_EVAL_WORKERS` 两行, 回落到 `EVAL_NPU_DEVICE_ID` 指定的单卡. **两个容器卡池不要重叠**, 否则会抢同一张卡.

#### Human 服务 (8765, 给团队浏览器用)

```bash
docker run -d --name cann-eval-web --privileged --net=host --shm-size=100g \
    --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
    --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
    --device=/dev/davinci8 --device=/dev/davinci9 --device=/dev/davinci10 --device=/dev/davinci11 \
    --device=/dev/davinci12 --device=/dev/davinci13 --device=/dev/davinci14 --device=/dev/davinci15 \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/sbin/:/usr/local/sbin/ \
    -v <DATA_ROOT>:<DATA_ROOT> \
    -v /tmp/:/tmp/ -v /etc/localtime:/etc/localtime \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /dev/shm:/dev/shm \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /root/.cache:/root/.cache \
    -v <DATA_ROOT>/cann-eval-web/src:/app/src \
    -e CANN_EVAL_PORT=8765 -e SERVICE_ROLE=human \
    -e PUBLIC_BASE_URL=http://<host>:8765 \
    -e PEER_BASE_URL=http://<host>:8766 \
    -e CANN_BENCH_REPO=<DATA_ROOT>/cann-bench \
    -e AKB_REPO=<DATA_ROOT>/AscendCKernelBench \
    -e EVAL_NPU_DEVICE_ID=2 \
    -e CANN_EVAL_DEVICE_POOL=0,1,2,3,4,5,6,7 \
    -e CANN_EVAL_WORKERS=8 \
    -e CANN_EVAL_DATA=<DATA_ROOT>/data \
    -e CANN_SET_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh \
    -e CANN_EVAL_TIMEOUT_SEC=2400 \
    cann-eval-web:latest
```

#### Agent 服务 (8766, 给程序 API 用) — 同上, 改 6 个 env (端口 / 角色 / NPU / AKB workspace / data 目录 / URL 互换):

```bash
docker run -d --name cann-eval-web-agent --privileged --net=host --shm-size=100g \
    ... (设备 + 卷同上, 包含 -v <DATA_ROOT>/cann-eval-web/src:/app/src) ...
    -e CANN_EVAL_PORT=8766 -e SERVICE_ROLE=agent \
    -e PUBLIC_BASE_URL=http://<host>:8766 \
    -e PEER_BASE_URL=http://<host>:8765 \
    -e CANN_BENCH_REPO=<DATA_ROOT>/cann-bench \
    -e AKB_REPO=<DATA_ROOT>/workspaces_agent/AscendCKernelBench \
    -e EVAL_NPU_DEVICE_ID=11 \
    -e CANN_EVAL_DEVICE_POOL=8,9,10,11,12,13,14,15 \
    -e CANN_EVAL_WORKERS=8 \
    -e CANN_EVAL_DATA=<DATA_ROOT>/data_agent \
    -e CANN_SET_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh \
    -e CANN_EVAL_TIMEOUT_SEC=2400 \
    cann-eval-web:latest
```

#### 首次启动: 装 web 依赖 (若 base image 缺包)

如果用的 base image **不是** 通过 §3 `docker build` 出来的 `cann-eval-web:latest` (例如直接复用 `agent-bench` / 含 CANN 但不带 fastapi 的 base), 起容器后先进去装一次:

```bash
docker exec -it <container_name> bash

# 国内/华为云 pip mirror (海外环境跳过这三行)
pip3 config --user set global.index https://repo.huaweicloud.com/repository/pypi
pip3 config --user set global.index-url https://repo.huaweicloud.com/repository/pypi/simple
pip3 config --user set global.trusted-host repo.huaweicloud.com

pip3 install -r /data/z00949579/eval/cann-evel-web/requirements.txt   # 路径换成你 bind-mount 的实际位置
exit

docker restart <container_name>
```

只需做一次. 装好的包写在容器的 fs layer 里, `docker restart` 不会丢. **但 `docker rm` 后重新 `docker run` 需要再装一遍** (或先 `docker commit <container> <new-image-tag>` 把装好包的容器存成新 image, 之后 `docker run` 用这个新 tag).

#### 首次启动: 装 gdb (debug coredump 模式需要)

`/api/v1/debug` 的 **coredump 模式靠 gdb 在线接 SIGSEGV 打 backtrace** (本机
`core_pattern=|systemd-coredump` 不落 core 文件, 必须用 live gdb)。base image 通常
不带 gdb, 起容器后装一次 (没 gdb 时 coredump 会优雅退回 faulthandler, 但拿不到
native 调用栈):

```bash
docker exec -it <container_name> sh -lc 'command -v gdb || yum install -y gdb; gdb --version | head -1'
```

同 web 依赖一样, `docker restart` 不丢, `docker rm` 重建要重装 (或 `docker commit`
存进 image)。彻底持久化可在 Dockerfile 的 yum 段加 `gdb` (留作后续)。
> 可选: mssanitizer (CANN 自带) 用于 Phase 2 memcheck; `CANN_DEBUG_PARSE_PLOG`
> 指向 cannbot parse_plog.py 可增强 plog 解析 (只读借鉴)。

#### 环境变量参考

| 变量 | 默认 | 用途 |
|---|---|---|
| `CANN_EVAL_PORT` | 8765 | uvicorn 监听端口 |
| `SERVICE_ROLE` | `human` | `human` 或 `agent`. 决定 UI 模板、是否禁 /upload、是否启用 group/version |
| `PUBLIC_BASE_URL` | `http://localhost:<port>` | 团队 / agent 实际访问的 URL. 用在 `/api/v1/help` 和模板的 curl 示例 / 跨链 |
| `PEER_BASE_URL` | (空) | 另一服务的 URL. 模板的 "跳到另一服务" 入口 |
| `CANN_BENCH_REPO` | `/cann-bench` | cann-bench 仓挂载点 |
| `AKB_REPO` | `/AscendCKernelBench` | AKB 仓挂载点 (老 env `MKB_REPO` 仍兼容) |
| `AKB_PYTHON` | `python3` | 跑 AKB tools/check_hack.py 用的 python (要含 torch) |
| `CANN_EVAL_DATA` | `/app/data` | 持久化 (jobs.db + jobs/) 落盘根 |
| `CANN_SET_ENV` | `/usr/local/Ascend/ascend-toolkit/set_env.sh` | CANN env 脚本路径 |
| `CANN_EVAL_DEVICE_POOL` | (空) | 逗号分隔卡号 (例 `0,1,2,3,4,5,6,7`). 设了就开多 worker 并发, 多文件提交自动轮询铺到池内各卡并行; 留空=单卡串行 |
| `CANN_EVAL_WORKERS` | (卡池大小) | worker 线程数, 0/未设=卡池大小, 硬上限 16. 仅设了卡池时生效 |
| `EVAL_NPU_DEVICE_ID` | 0 | 单文件提交的默认/兜底板号 (用户每次可改); 开了卡池且多文件提交时此项被忽略, 由后端铺池 |
| `CANN_EVAL_TIMEOUT_SEC` | 1800 | 单 job worker 超时秒, MKB 大批可调到 2400+ |

⚠️ **不要把真实 IP / 域名写进 git**. `PUBLIC_BASE_URL` / `PEER_BASE_URL` 在部署时通过 `docker run -e` 传入, 维护命令行 / systemd unit 在私有运维仓或本机 .env 里, 不进代码仓.

### 5. 验证

```bash
# 容器都 Up
docker ps | grep cann-eval-web

# 人服务首页
curl -s -o /dev/null -w "%{http_code}\n" http://<host>:8765/

# Agent 自助文档
curl -s http://<host>:8766/api/v1/help | head -20
```

浏览器访问 `http://<host>:8765/`(人) 和 `http://<host>:8766/`(agent), 两边 UI 颜色不同 (蓝/紫), 顶部有角色徽章。

### 6. 后续运维

- **看日志**: `docker logs cann-eval-web` / `docker logs cann-eval-web-agent`
- **改 env**: `docker stop && docker rm` 然后重跑 `docker run` 命令 (改 env). env 是 `docker run` 时定的, restart 改不了
- **升级 web 代码 (Python only)**: `cd <DATA_ROOT>/cann-eval-web && git pull && docker restart <container>` — 容器里 `/app/src` 是 host 的 bind mount, restart 重新 exec uvicorn 就拿到新代码. **不需要重 build image, 不需要 stop+rm**
- **升级 web 依赖 (requirements.txt 变了)**: 需要重 build image → stop+rm → 重 run (因为依赖装在 image layer 里)
- **升级 AKB 规则**: `cd <DATA_ROOT>/AscendCKernelBench && git pull` (人服务用) + agent 那份同操作. 不需要重启容器, web 通过 subprocess 调即时拿新规则
- **历史数据**: 落在 `<DATA_ROOT>/data/jobs/` 和 `<DATA_ROOT>/data_agent/jobs/`, 清掉/归档前先停容器

---

## 数据持久化

`CANN_EVAL_DATA` 指向的目录布局:

```
<DATA_ROOT>/data/        ← 人服务的 (示例)
├── jobs.db                                       ← SQLite 全量历史
└── jobs/
    └── <job_id>/
        ├── uploads/<op>.txt                       ← 用户原始 .txt
        ├── eval_stdout.log                        ← 评测脚本完整 stdout/stderr
        ├── result.json                            ← 我们 web 内部的聚合 verdict
        ├── akb_check_stdout.log                   ← (agent 路径) AKB check_hack 子进程输出
        ├── artifacts/                             ← 收集回的产物
        │   ├── _compile_logs/                     ← bisheng + g++ 日志
        │   ├── _quarantine/                       ← 编译失败 op 的源码隔离
        │   ├── csrc_ops/                          ← (cann-bench) 编译过的 op 工程
        │   ├── reports/                           ← cann-bench 评测器 .md/.json
        │   └── mkb_run/                           ← AKB output/.../run0 副本
        └── artifacts.tar.gz                       ← 一键完整诊断包
```

Agent 服务的数据在 `<DATA_ROOT>/data_agent/`(同样布局).

---

## 架构 (一图)

```
[浏览器 / agent 程序]
       ↓
[FastAPI app]                ← 单进程, 角色 (human/agent) 由 SERVICE_ROLE env 决定
       ↓ 入队
[SQLite jobs 表]              ← 队列 + 历史 + 进度跟踪 (BEGIN IMMEDIATE 原子抢 job)
       ↓ N 路 worker 线程并发 pop (未设卡池则退化为单 worker 串行)
[Worker ×N]                   ← N=CANN_EVAL_WORKERS 或卡池大小(上限16); 同一物理卡一把锁串行, 跨卡并行
   ├─ parse + format detect (4-string=cann-bench / 6-string=AKB)
   ├─ anti-hack:
   │     cann-bench 格式: web 内嵌 regex 规则
   │     AKB 格式: subprocess 调 AKB tools/check_hack.py --json-output (规则 source of truth 在 AKB)
   ├─ assemble: 通过的 op 摆到对应仓的 build 工作区
   ├─ build + eval (subprocess 调 AKB run_cc_static.sh / cann-bench run_evaluation.sh)
   ├─ collect artifacts (日志 / 隔离源码 / 报告)
   └─ 渲染 result.json + 打 artifacts.tar.gz
       ↓
[报告页 (HTML) / API (JSON)]
```

**核心原则**: web 只做调度 + UI; 规则 / reference / 评测能力归各仓维护. AKB 改规则 → web 不动.

---

## 跟其他仓的关系

```
cann-eval-web (本仓, web 调度层)
   │
   ├── (subprocess) AscendCKernelBench (AKB 仓)
   │     ├── tools/check_hack.py --json-output    ← anti-hack 规则 source of truth
   │     ├── run_cc_static.sh                     ← 评测 pipeline (探 SOC + sed + evaluation.py)
   │     ├── reference/<category>/<op>.py         ← 算子 ground truth
   │     └── dataset.py                           ← op → category 映射
   │
   └── (subprocess) cann-bench (cann-bench 仓)
         ├── examples/direct_launch_example/      ← 工作区
         └── scripts/run_evaluation.sh            ← 评测器 (4-string 路径用)
```

---

## 已知限制 (MVP)

- **并发受卡池限制**: 设 `CANN_EVAL_DEVICE_POOL` 后起 N 路 worker 线程 (N=`CANN_EVAL_WORKERS` 或卡池大小, 上限 16), 同一物理卡一把锁串行、跨卡并行 → 并发上限=卡数; 不设卡池则退化为单 worker 串行 FIFO. 人/agent 再分两个容器各用独立卡池, 互不干扰
- **无 auth**: 任意能连上 8765/8766 的来源都能 GET /jobs 和 POST /api/v1/submit. 真要严格做云安全组 IP 白名单或服务层加 token
- **数据无清理**: jobs/ 永久保留, 长期会涨. 按需加定期清理 (例如保留最近 N 天 / 最近 200 个 job)
- **AKB 编译器单 worker bug**: 多 worker 同时跑 AKB 会撞 ascend_op_projects/ 工作区 (我们用 per-container 独立 workspace 绕开了)

---

## 文件结构 + 增量开发

见 `AGENTS.md`(给 AI 编程 agent / 新开发者快速理解代码 + 本地起服务 调试用).
