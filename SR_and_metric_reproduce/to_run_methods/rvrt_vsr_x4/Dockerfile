# syntax=docker/dockerfile:1.6

# RVRT method image for SR orchestrator (Slurm/enroot).
# Contract:
#   - provides "batch" executable in PATH
#   - batch reads orchestrator manifest JSONL and writes status JSONL
#   - expects inputs mounted at /mnt/in_root, outputs at /mnt/out_root
#
# IMPORTANT:
#   - No runtime downloads of weights/datasets on the cluster.
#     Weights are baked into the image at BUILD TIME (downloaded by curl).
#   - WORKDIR is set to /workspace/rvrt so builder can extract workdir automatically,
#     and orchestrator emitter will pass --container-workdir accordingly.

FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# System deps:
#   - ffmpeg: decode/encode video
#   - libglib2.0-0/libgl1: commonly required by OpenCV wheels (even headless in some cases)
#   - curl: download pretrained weights at build time
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libglib2.0-0 \
      libgl1 \
      ca-certificates \
      build-essential \
      ninja-build \
      curl \
    && rm -rf /var/lib/apt/lists/*

# Force using system ffmpeg (apt) instead of conda ffmpeg (often missing libx264)
ENV FFMPEG_BIN=/usr/bin/ffmpeg

# Build-time sanity check: ensure libx264 encoder реально доступен и работает
RUN test -x "${FFMPEG_BIN}" && \
    "${FFMPEG_BIN}" -hide_banner -encoders | grep -q "libx264" && \
    "${FFMPEG_BIN}" -hide_banner -loglevel error \
      -f lavfi -i color=c=black:s=128x128:r=24 -frames:v 1 \
      -c:v libx264 -pix_fmt yuv420p /tmp/__x264_test.mp4 && \
    rm -f /tmp/__x264_test.mp4

WORKDIR /workspace/rvrt

# Python deps (avoid reinstalling torch/torchvision from pip; base image already has them)
COPY requirements.txt /workspace/rvrt/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip && \
    python -m pip install -r /workspace/rvrt/requirements.txt

# Copy upstream RVRT code into /workspace/rvrt
# Expected layout in build context:
#   to_run_methods/rvrt_vsr_x4/rvrt/
#     models/, utils/, data/, model_zoo/, ...
COPY rvrt/ /workspace/rvrt/

# Copy orchestrator wrapper (we will provide it in the next prompt)
COPY batch_rvrt.py /workspace/rvrt/batch_rvrt.py

# Provide "batch" executable in PATH (preferred by orchestrator emitter)
# We copy the same wrapper script as /usr/local/bin/batch (must have shebang + be executable).
COPY batch_rvrt.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

# ---------------------------------------------------------------------------
# Download pretrained RVRT weights at BUILD TIME (no runtime downloads on cluster).
# Source (official release):
#   https://github.com/JingyunLiang/RVRT/releases/tag/v0.0
# If the .pth is already provided via build context (COPY rvrt/), we skip the download.
# You can override the URL/path via --build-arg if needed.
# ---------------------------------------------------------------------------
ARG RVRT_WEIGHTS_URL=https://github.com/JingyunLiang/RVRT/releases/download/v0.0/001_RVRT_videosr_bi_REDS_30frames.pth
ARG RVRT_WEIGHTS_PATH=/workspace/rvrt/model_zoo/rvrt/001_RVRT_videosr_bi_REDS_30frames.pth
RUN set -eu; \
    mkdir -p "$(dirname "${RVRT_WEIGHTS_PATH}")"; \
    if [ ! -s "${RVRT_WEIGHTS_PATH}" ]; then \
      echo "[info] downloading RVRT weights from ${RVRT_WEIGHTS_URL}"; \
      curl -fL \
           --retry 5 --retry-delay 5 --retry-connrefused \
           --connect-timeout 30 \
           -o "${RVRT_WEIGHTS_PATH}" \
           "${RVRT_WEIGHTS_URL}"; \
    else \
      echo "[info] RVRT weights already present (from build context), skipping download"; \
    fi; \
    test -s "${RVRT_WEIGHTS_PATH}"; \
    ls -lh "${RVRT_WEIGHTS_PATH}"

# Fail fast sanity guard (should always pass after the step above).
RUN test -f "/workspace/rvrt/model_zoo/rvrt/001_RVRT_videosr_bi_REDS_30frames.pth" || \
    (echo "[error] RVRT weights missing after build-time download: /workspace/rvrt/model_zoo/rvrt/001_RVRT_videosr_bi_REDS_30frames.pth" >&2; \
     echo "[error] Check network access during build or override with --build-arg RVRT_WEIGHTS_URL=..." >&2; \
     exit 10)

# Optional: default command for manual runs (not used by orchestrator; it runs "batch" explicitly)
ENTRYPOINT ["batch"]
CMD ["--help"]