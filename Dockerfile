# syntax=docker/dockerfile:1
ARG BASE_IMAGE=nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04
ARG IMMICH_VERSION=v4.0.0
ARG IMMICH_SOURCE_COMMIT=5442733f593aea9b5e826e476fc23ec2e21408da

FROM --platform=linux/arm64 ${BASE_IMAGE} AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/machine-learning
COPY src/machine-learning/pyproject.toml src/machine-learning/uv.lock ./
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ENV VIRTUAL_ENV=/opt/venv \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_NO_DEV=1 \
    UV_NO_EDITABLE=1 \
    UV_NO_INSTALL_PROJECT=1 \
    UV_LINK_MODE=copy

# The upstream lock targets ORT 1.27/CUDA 12 on x86_64. Replace only that
# package with the CUDA 13 ARM64 wheel; keep every other locked dependency.
RUN uv sync --frozen --no-dev --no-editable --no-install-project --no-progress \
        --no-default-groups --no-extra cuda \
    && uv pip install --python /opt/venv/bin/python \
        "onnxruntime-gpu[cuda,cudnn]==1.32.0" \
        "nvidia-cublas==13.0.2.14" \
        "nvidia-cusparse==12.6.3.3" \
    && uv pip uninstall --python /opt/venv/bin/python onnxruntime \
    && /opt/venv/bin/python -c 'import onnxruntime; assert "CUDAExecutionProvider" in onnxruntime.get_all_providers()'

FROM --platform=linux/arm64 ${BASE_IMAGE}

ARG IMMICH_VERSION
ARG IMMICH_SOURCE_COMMIT
ENV IMMICH_SOURCE_REF=${IMMICH_VERSION} \
    IMMICH_SOURCE_COMMIT=${IMMICH_SOURCE_COMMIT} \
    IMMICH_REPOSITORY=immich-app/immich

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0t64 libgl1 libgomp1 python3 python3-venv python3-requests tini \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/usr/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    DEVICE=cuda \
    TRANSFORMERS_CACHE=/cache \
    HF_HOME=/cache/hf-cache \
    MACHINE_LEARNING_CACHE_FOLDER=/cache \
    MACHINE_LEARNING_MODEL_ARENA=false \
    CUDA_CACHE_PATH=/cache/jit/cuda \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /usr/src
COPY --from=builder /opt/venv /opt/venv
COPY src/machine-learning/immich_ml /usr/src/immich_ml
COPY src/machine-learning/scripts/healthcheck.py /usr/src/healthcheck.py
COPY verify-cuda.py /usr/src/verify-cuda.py

# Fail startup instead of silently running every model on the CPU.
RUN /opt/venv/bin/python -c 'import onnxruntime as ort; assert ort.__version__ == "1.32.0"; assert "CUDAExecutionProvider" in ort.get_all_providers()' \
    && /opt/venv/bin/python -c 'import immich_ml.main'

EXPOSE 3003
ENTRYPOINT ["tini", "--", "python", "/usr/src/verify-cuda.py"]
CMD ["python", "-m", "immich_ml"]
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=60s \
    CMD python /usr/src/healthcheck.py
