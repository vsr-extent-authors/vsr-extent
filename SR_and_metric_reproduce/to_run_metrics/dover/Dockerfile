# syntax=docker/dockerfile:1.6

# DOVER metric image for SR orchestrator.
#
# Weights:
#   - DOVER.pth: authors' GitHub release
#       https://github.com/QualityAssessment/DOVER/releases/download/v0.1.0/DOVER.pth
#     (alternative authors' mirror: huggingface.co/teowu/DOVER)
#   - convnext_tiny_1k_224_ema.pth: Facebook Research / ConvNeXt authors
#       https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth

FROM pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONNOUSERSITE=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TORCH_HOME=/opt/weights/torch

WORKDIR /workspace

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      wget \
      ca-certificates \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
      libsm6 \
      libxext6 \
      git \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p \
      /tmp/.cache \
      /opt/weights/torch \
      /opt/weights/dover

COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

COPY DOVER /workspace/DOVER
WORKDIR /workspace/DOVER
RUN pip install -e /workspace/DOVER --no-deps

# -----------------------------------------------------------------------------
# Download DOVER.pth from authors' GitHub releases
# -----------------------------------------------------------------------------
# Source: https://github.com/QualityAssessment/DOVER/releases/download/v0.1.0/DOVER.pth
ARG DOVER_WEIGHTS_URL="https://github.com/QualityAssessment/DOVER/releases/download/v0.1.0/DOVER.pth"

RUN mkdir -p /opt/weights/dover /workspace/DOVER/pretrained_weights && \
    cd /tmp && \
    wget -nv --tries=3 --timeout=60 \
      "${DOVER_WEIGHTS_URL}" \
      -O DOVER.pth && \
    test -f DOVER.pth && \
    test "$(stat -c %s DOVER.pth)" -gt 10000000 && \
    mv -f DOVER.pth /opt/weights/dover/DOVER.pth && \
    ln -sf /opt/weights/dover/DOVER.pth /workspace/DOVER/pretrained_weights/DOVER.pth

# -----------------------------------------------------------------------------
# Download ConvNeXt-Tiny ImageNet-1K pretrain (used by DOVER/timm at runtime).
#
# Authors: Facebook Research / ConvNeXt.
# Source: https://github.com/facebookresearch/ConvNeXt
# Direct URL: https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth
#
# DOVER/timm expects this under ${TORCH_HOME}/hub/checkpoints/.
# -----------------------------------------------------------------------------
ARG CONVNEXT_TINY_1K_URL="https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth"

RUN mkdir -p /opt/weights/torch/hub/checkpoints && \
    cd /tmp && \
    wget -nv --tries=3 --timeout=60 \
      "${CONVNEXT_TINY_1K_URL}" \
      -O convnext_tiny_1k_224_ema.pth && \
    test -f convnext_tiny_1k_224_ema.pth && \
    test "$(stat -c %s convnext_tiny_1k_224_ema.pth)" -gt 10000000 && \
    mv -f convnext_tiny_1k_224_ema.pth \
      /opt/weights/torch/hub/checkpoints/convnext_tiny_1k_224_ema.pth

RUN chmod -R a+rX /opt/weights /workspace/DOVER && \
    chmod 0777 /tmp/.cache

ENV METRIC_NAME=dover \
    DOVER_OPT_PATH=/workspace/DOVER/dover.yml \
    DOVER_CKPT_PATH=/opt/weights/dover/DOVER.pth \
    DOVER_FRAME_SIZE=224 \
    DOVER_CLIP_LEN=32 \
    DOVER_WINDOW_STRIDE=1 \
    DOVER_BATCH_SIZE=2 \
    DOVER_FRAME_STRIDE=1 \
    DOVER_MAX_FRAMES=0 \
    DOVER_MAX_WINDOWS=0 \
    DOVER_OUTPUT_ORDER=aesthetic_technical \
    DOVER_USE_AMP=1 \
    DOVER_CONSTANT_CROP_MAP=1

WORKDIR /workspace
COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]