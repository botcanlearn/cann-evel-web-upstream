## 占位基础 image — 部署时用 `--build-arg BASE_IMAGE=<你们内部含 CANN+torch_npu 的 image>`
## 推荐选项 (按优先):
##   1. 公司内部含 CANN 9.0.0 + torch_npu 的镜像
##   2. ascendai/cann:9.0.0 (dockerhub, 不一定内网能拉)
##   3. ubuntu:22.04 + 在 image 里手动装 CANN + torch_npu (Dockerfile 要扩很多)
ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}

## 不要在 base image 里假定有 python; 显式装一份 (若 base 已有, apt 会跳过)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY src/ ./src/

## 数据卷: SQLite + 上传 + 报告. 生产部署务必挂出来 (-v <host>:/app/data)
RUN mkdir -p /app/data
VOLUME /app/data

## cann-bench 仓挂载点. 生产部署务必挂出来 (-v <host>/cann-bench:/cann-bench)
ENV CANN_BENCH_REPO=/cann-bench

## 端口可改, 默认 8765 (避开常见 dev 服务端口)
ENV CANN_EVAL_PORT=8765

## 如果你内部 base image 已含 CANN, 把 set_env.sh 路径写进来; 否则在容器内手动 source
ENV CANN_SET_ENV=/home/developer/Ascend/cann/set_env.sh

## host network 模式下不需要 EXPOSE, 但留着方便手动 -p 模式时不用改 Dockerfile
EXPOSE 8765

CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${CANN_EVAL_PORT}"]
