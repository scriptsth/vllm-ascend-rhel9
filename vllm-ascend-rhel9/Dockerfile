#FROM quay.io/ascend/cann:8.5.1-910b-openeuler24.03-py3.11
FROM localhost/cann-rh:latest

ARG PIP_INDEX_URL="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
ARG MOONCAKE_TAG="v0.3.8.post1"

WORKDIR /workspace

#COPY ./tools/mooncake_installer.sh /vllm-workspace/
RUN wget -P /vllm-workspace/ https://raw.githubusercontent.com/vllm-project/vllm-ascend/main/tools/mooncake_installer.sh && \
    chmod +x /vllm-workspace/mooncake_installer.sh

SHELL ["/bin/bash", "-c"]

# Install clang (for triton-ascend) and Mooncake
RUN dnf update -y && \
    dnf install -y https://dl.fedoraproject.org/pub/epel/epel-release-latest-9.noarch.rpm && \
    dnf install -y git vim wget net-tools gcc gcc-c++ make cmake numactl numactl-devel jemalloc clang && \
    git clone --depth 1 --branch ${MOONCAKE_TAG} https://github.com/kvcache-ai/Mooncake /vllm-workspace/Mooncake && \
    mv /vllm-workspace/mooncake_installer.sh /vllm-workspace/Mooncake/ && \
    ARCH=$(uname -m) && \
    source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/${ARCH}-linux/devlib:/usr/local/Ascend/ascend-toolkit/latest/${ARCH}-linux/lib64:$LD_LIBRARY_PATH && \
    export CPLUS_INCLUDE_PATH=$CPLUS_INCLUDE_PATH:/usr/include/c++/11:/usr/include/c++/11/${ARCH}-redhat-linux && \
    cd /vllm-workspace/Mooncake && \
    bash mooncake_installer.sh -y && \
    mkdir -p build && cd build && cmake .. -DUSE_ASCEND_DIRECT=ON && \
    make -j$(nproc) && make install && \
    rm -fr /vllm-workspace/Mooncake/build && \
    rm -rf /var/cache/dnf/*

# Install modelscope (for fast download) and ray (for multinode)
RUN pip config set global.index-url ${PIP_INDEX_URL} && \
    python3 -m pip install modelscope 'ray>=2.47.1,<=2.48.0' 'protobuf>3.20.0' && \
    python3 -m pip cache purge

# Install vLLM
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_TAG=v0.19.1
RUN git clone --depth 1 -b $VLLM_TAG $VLLM_REPO /vllm-workspace/vllm
# In x86, triton will be installed by vllm. But in Ascend, triton doesn't work correctly. we need to uninstall it.
RUN VLLM_TARGET_DEVICE="empty" python3 -m pip install -e /vllm-workspace/vllm/[audio] --extra-index https://download.pytorch.org/whl/cpu/ && \
    python3 -m pip uninstall -y triton && \
    python3 -m pip cache purge

# Install vllm-ascend
ARG SOC_VERSION="ascend910b1"
ENV SOC_VERSION=$SOC_VERSION \
    TASK_QUEUE_ENABLE=1 \
    OMP_NUM_THREADS=1
#COPY . /vllm-workspace/vllm-ascend/
#COPY . /vllm-workspace/vllm-ascend/
ARG VLLM_ASCEND_REPO=https://github.com/vllm-project/vllm-ascend.git
ARG VLLM_ASCEND_TAG=main

RUN git clone --depth 1 -b $VLLM_ASCEND_TAG $VLLM_ASCEND_REPO /vllm-workspace/vllm-ascend/

RUN export PIP_EXTRA_INDEX_URL=https://mirrors.huaweicloud.com/ascend/repos/pypi && \
    source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh && \
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/`uname -i`-linux/devlib && \
    export CPLUS_INCLUDE_PATH=$CPLUS_INCLUDE_PATH:/usr/include/c++/11:/usr/include/c++/11/`uname -i`-redhat-linux && \
    python3 -m pip install -v -e /vllm-workspace/vllm-ascend/ --extra-index https://download.pytorch.org/whl/cpu/ && \
    python3 -m pip uninstall -y triton triton-ascend && \
    python3 -m pip install -v triton-ascend==3.2.0 && \
    python3 -m pip cache purge

# ── RHAIIS-compatible environment ──
ENV HOME=/opt/app-root/src \
    LD_PRELOAD=/usr/lib64/libjemalloc.so.2 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HUB_OFFLINE=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    TOKENIZERS_PARALLELISM=false \
    OUTLINES_CACHE_DIR=/tmp/outlines \
    NUMBA_CACHE_DIR=/tmp/numba \
    TRITON_CACHE_DIR=/tmp/triton \
    VLLM_CACHE_ROOT=/tmp/vllm

# ── RHAIIS app layout ──
RUN mkdir -p /opt/app-root/src /opt/app-root/bin && \
    chown -R 1001:0 /opt/app-root /vllm-workspace && \
    chmod -R g=u /opt/app-root /vllm-workspace

# ── Entrypoint script ──
RUN printf '#!/bin/bash\nsource /usr/local/Ascend/ascend-toolkit/set_env.sh\nsource /usr/local/Ascend/cann-8.5.1/share/info/ascendnpu-ir/bin/set_env.sh\nsource /usr/local/Ascend/nnal/atb/set_env.sh\nexport LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib\nif [ -z "$1" ] || [ "${1:0:1}" = "-" ]; then\n  exec python3 -m vllm.entrypoints.openai.api_server "$@"\nelse\n  exec "$@"\nfi\n' \
    > /opt/app-root/bin/entrypoint.sh && \
    chmod +x /opt/app-root/bin/entrypoint.sh

# ── Labels (modeled after rhaii-early-access/vllm-cuda-rhel9) ──
LABEL summary="AI Inference Server for Ascend NPU" \
      description="AI Inference Server for Ascend CANN 8.5.1 on RHEL 9" \
      io.k8s.description="AI Inference Server for Ascend CANN 8.5.1 on RHEL 9" \
      io.k8s.display-name="AI Inference Server for Ascend NPU" \
      io.openshift.expose-services="" \
      io.openshift.tags="rhel9 rhaiis vllm ascend cann" \
      com.aiplatform.accelerator="ascend" \
      com.aiplatform.cann_version="8.5.1" \
      com.aiplatform.python="3.11" \
      name="vllm-ascend-rhel9"

WORKDIR /opt/app-root
USER 1001:0
EXPOSE 8000

ENTRYPOINT ["/opt/app-root/bin/entrypoint.sh"]
CMD []
