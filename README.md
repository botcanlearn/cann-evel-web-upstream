# cann-eval-web

cann-bench 评测的 web 服务。使用者只需上传一个 .tar.gz/.zip 含 `csrc/ops/<op>/`,
后台自动 build wheel + 装 cann_bench_golden + 跑评测 + 抓日志, 报告通过页面返回。

**适用场景**: 同内网小团队. 不带 auth, 假定网络隔离做权限。

## 架构

```
[浏览器] → [FastAPI] → [SQLite jobs 队列] → [后台 worker 线程]
                                              │
                                              ├── extract upload
                                              ├── lay down csrc/ops/<op>/ 到 cann-bench example
                                              ├── bash scripts/run_evaluation.sh
                                              ├── 抓 reports/ + _compile_logs/ + _quarantine/
                                              ├── 解析 → result.json
                                              └── 更新 sqlite status='done'
```

- 单 worker, 串行 (NPU + cann-bench workspace 共享, 不可重入)
- SQLite 一个文件, 重启不丢历史
- 闲态 ~80 MB RAM, 跑评测时跟你直接命令行跑 cann-bench 一样的内存

## 部署 (容器化, 推荐特权 + host network)

### 1. 准备基础 image

`Dockerfile` 顶部 `ARG BASE_IMAGE=ubuntu:22.04` 是占位符。**必须**换成含
CANN + torch_npu + bisheng 的 image 才能跑评测:

```bash
# 用你内部含 CANN 9.0.0 的镜像
docker build --build-arg BASE_IMAGE=registry.your-company/cann:9.0.0 \
    -t cann-eval-web:latest .

# 或者 ascendai/cann:9.0.0 (dockerhub, 假设能拉到)
docker build --build-arg BASE_IMAGE=ascendai/cann:9.0.0 \
    -t cann-eval-web:latest .
```

### 2. 准备 cann-bench 仓库副本

服务需要一个 cann-bench 的 git checkout 作为评测工作区:

```bash
git clone https://gitcode.com/cann/cann-bench.git /opt/cann-bench
# 推荐顺手 cherry-pick fix/eval-auto-install-golden 分支
# (没合并进上游前, evaluator 不会自动装 golden)
```

### 3. 跑

```bash
docker run -d --name cann-eval-web \
    --privileged --network host \
    -v /opt/cann-bench:/cann-bench \
    -v /var/lib/cann-eval/data:/app/data \
    -e CANN_EVAL_PORT=8765 \
    cann-eval-web:latest
```

浏览器访问 `http://<host>:8765`。

### 端口冲突

默认 8765 (避开常见的 3000/5000/8000/8080/8888/9000)。被占就改 env:

```bash
ss -tln | grep -E ':(8765|18765|9999)'   # 看占用
docker run ... -e CANN_EVAL_PORT=18765 ...
```

### 数据持久化

`/app/data` 必须挂 host volume, 内含:
- `jobs.db` — sqlite 历史
- `jobs/<id>/upload.tar.gz` — 用户原始上传
- `jobs/<id>/extracted/` — 解包后源码 (用于 worker 拷贝)
- `jobs/<id>/artifacts/` — 评测后回收的日志和报告
- `jobs/<id>/result.json` — 渲染报告用的中间 json

## 环境变量

| 变量 | 默认 | 用途 |
|---|---|---|
| `CANN_EVAL_PORT` | 8765 | web 监听端口 |
| `CANN_BENCH_REPO` | /cann-bench | cann-bench 仓库挂载点 |
| `CANN_EVAL_DATA` | /app/data | 数据卷路径 |
| `CANN_SET_ENV` | /home/developer/Ascend/cann/set_env.sh | CANN 环境 source 脚本 |
| `CANN_EVAL_TIMEOUT_SEC` | 1800 | 单 job 超时秒 |
| `CANN_EVAL_POLL_SEC` | 2 | worker 轮询间隔秒 |
| `CANN_EVAL_LOG_LEVEL` | INFO | python logging 级别 |

## 上传格式

一个 `.tar.gz` / `.tgz` / `.zip`, 解开后里面有一个或多个 `csrc/ops/<op>/`:

```
my_submission.tar.gz
└── csrc/ops/
    ├── sigmoid/
    │   ├── op_kernel/sigmoid_kernel.cpp
    │   ├── op_kernel/sigmoid_launch.h
    │   ├── op_plugin/sigmoid_plugin.cpp
    │   └── CMakeLists.txt
    └── rms_norm/
        └── ... (同上)
```

结构不对会在上传阶段就拒, 不会污染 worker。`add` / `sqrt` 这两个名字会被忽略
(它们是 example 自带, 你自己写的不要叫这俩名)。

## 报告内容

- 顶部: pass/fail/aborted 三色徽章 + 总数
- 算子明细: 每个 op 一个 collapsable 块, 失败默认展开
  - 一句话错位摘要 (例: "use of undeclared identifier 'sqrtf'")
  - `_quarantine/<op>/op_kernel/<op>_kernel.cpp` 的错位 ±5 行 (`>>` 标行)
  - 完整 eval json (展开按需)
- 下载: 原始上传 / 完整 build log / eval json

## 已知限制 (MVP)

- 单 worker 串行, 没有调度
- 无 auth, 假定网络隔离
- 评测器自身的「单 op 注册失败崩整轮」bug 没在 web 层兜底, 一旦发生整批 fail (报告里能看出 crash 原因)
- 没有「自动 retry without offending op」回路
- 历史无清理, 数据卷会持续增长 (大头是 _compile_logs, 每次几十 KB)

## 本地开发

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
CANN_EVAL_DATA=./data \
CANN_BENCH_REPO=/path/to/your/cann-bench \
CANN_SET_ENV=/path/to/cann/set_env.sh \
uvicorn src.app:app --reload --port 8765
```

无 NPU 环境也能起服务 + 看 UI, 但提交的 job worker 会跑 build 失败 (这是预期)。
