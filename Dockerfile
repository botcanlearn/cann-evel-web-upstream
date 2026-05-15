## 默认 base 是含 CANN 8.5 + torch 2.8 + torch_npu + Python 3.11 的 openEuler image.
## 切换其它 base 用 `--build-arg BASE_IMAGE=...`. 注意非 openEuler/RHEL 系 base
## (如 Ubuntu) 可能需要把下面的 yum 段换成 apt-get, 且自行确保有 python3 + pip3.
ARG BASE_IMAGE=cann8.5_pt2.8.0_glm_aarch_image:v0.1
FROM ${BASE_IMAGE}

WORKDIR /app

## base image 已含 python3 (3.11.12 @ /usr/local/bin/python3) + pip3, 不需要装系统 python.
## 仅安装 web 框架缺的 3 个包 (Jinja2 / PyYAML 在 base 已有, requirements 里重复声明会被 pip 跳过).
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt && \
    pip3 list | grep -iE "fastapi|uvicorn|jinja|yaml|multipart"

COPY src/ ./src/

## 数据卷: SQLite + 上传 + 报告. 生产部署务必挂出来 (-v <host>:/app/data)
RUN mkdir -p /app/data
VOLUME /app/data

## cann-bench 仓挂载点. 生产部署务必挂出来 (-v <host>/cann-bench:/cann-bench)
ENV CANN_BENCH_REPO=/cann-bench

## AKB 仓挂载点 (AscendCKernelBench, = 老 MKB 改名). 生产部署务必挂出来.
ENV AKB_REPO=/AscendCKernelBench

## NPU device id (cann-bench --device-id 和 MKB ASCEND_RT_VISIBLE_DEVICES 都用它)
ENV EVAL_NPU_DEVICE_ID=0

## 端口可改, 默认 8765 (避开常见 dev 服务端口)
ENV CANN_EVAL_PORT=8765

## CANN 环境脚本路径. base = cann8.5_pt2.8.0_glm_aarch_image 内置在
## /usr/local/Ascend/ascend-toolkit/set_env.sh. 切其它 base 时按需改.
ENV CANN_SET_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh

## host network 模式下不需要 EXPOSE, 但留着方便手动 -p 模式时不用改 Dockerfile
EXPOSE 8765

CMD ["sh", "-c", "uvicorn src.app:app --host 0.0.0.0 --port ${CANN_EVAL_PORT}"]
