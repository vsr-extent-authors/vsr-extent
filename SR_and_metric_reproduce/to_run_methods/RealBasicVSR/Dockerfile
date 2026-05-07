# syntax=docker/dockerfile:1.6

# RealBasicVSR method image for SR orchestrator.
#
# Weights: downloaded from authors' Google Drive via gdown.
#   https://drive.google.com/file/d/1OYR1J2GXE90Zu2gVU5xc0t0P_UmKH7ID/view

FROM pytorch/pytorch:1.10.0-cuda11.3-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONNOUSERSITE=1

# -----------------------------------------------------------------------------
# 0) System deps
# -----------------------------------------------------------------------------
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        wget \
        curl \
        ffmpeg \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        build-essential \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/RealBasicVSR

ENV IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    FFMPEG_BIN=/usr/bin/ffmpeg

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

ENV RBVSR_CONFIG_PATH=/workspace/RealBasicVSR/configs/realbasicvsr_x4.py \
    RBVSR_CHECKPOINT_PATH=/workspace/RealBasicVSR/checkpoints/RealBasicVSR_x4.pth \
    RBVSR_SCALE=4 \
    RBVSR_MAX_SEQ_LEN=30 \
    RBVSR_TEMPORAL_OVERLAP=2

RUN test -x /usr/bin/ffmpeg && \
    /usr/bin/ffmpeg -hide_banner -encoders | grep -q "libx264" && \
    /usr/bin/ffmpeg -hide_banner -loglevel error \
      -f lavfi -i color=c=black:s=128x128:r=24 -frames:v 1 \
      -c:v libx264 -pix_fmt yuv420p /tmp/__x264_test.mp4 && \
    rm -f /tmp/__x264_test.mp4

# -----------------------------------------------------------------------------
# 1) Download weights at build time from authors' Google Drive
# -----------------------------------------------------------------------------
# Authors' GDrive file ID: 1OYR1J2GXE90Zu2gVU5xc0t0P_UmKH7ID
# Source: https://github.com/ckkelvinchan/RealBasicVSR#inference
RUN pip install --no-cache-dir "gdown==5.2.0" && \
    mkdir -p checkpoints && \
    gdown --no-cookies --id "1OYR1J2GXE90Zu2gVU5xc0t0P_UmKH7ID" \
      -O checkpoints/RealBasicVSR_x4.pth && \
    test -f checkpoints/RealBasicVSR_x4.pth && \
    test "$(stat -c %s checkpoints/RealBasicVSR_x4.pth)" -gt 10000000

# -----------------------------------------------------------------------------
# 2) Python deps
# -----------------------------------------------------------------------------
COPY requirements.txt /workspace/RealBasicVSR/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade "pip==24.0" "setuptools==68.0.0" "wheel==0.42.0" && \
    python -m pip install --prefer-binary -r /workspace/RealBasicVSR/requirements.txt && \
    python -m pip install --no-deps "mmcv-full==1.4.8" \
      -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html && \
    python -m pip install --no-deps "mmedit==0.16.0"

# -----------------------------------------------------------------------------
# 3) Runtime code
# -----------------------------------------------------------------------------
COPY . /workspace/RealBasicVSR/

# -----------------------------------------------------------------------------
# 4) Provide "batch" in PATH
# -----------------------------------------------------------------------------
COPY realbasicvsr_batch_entrypoint.sh /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch && \
    chmod +x /workspace/RealBasicVSR/batch_realbasicvsr.py || true

# -----------------------------------------------------------------------------
# 5) Sanity checks
# -----------------------------------------------------------------------------
RUN test -x "/usr/local/bin/batch" && \
    test -f "/workspace/RealBasicVSR/batch_realbasicvsr.py" && \
    test -d "/workspace/RealBasicVSR/realbasicvsr" && \
    test -f "/workspace/RealBasicVSR/configs/realbasicvsr_x4.py" && \
    test -f "/workspace/RealBasicVSR/checkpoints/RealBasicVSR_x4.pth"

RUN python - <<'PY'
import torch
import torchvision
import cv2
import mmcv
import mmedit
from realbasicvsr.models.builder import build_model

print("[sanity] torch:", torch.__version__)
print("[sanity] torchvision:", torchvision.__version__)
print("[sanity] cv2:", cv2.__version__)
print("[sanity] mmcv:", mmcv.__version__)
print("[sanity] mmedit:", mmedit.__version__)
print("[sanity] local realbasicvsr builder import: ok")
PY

RUN /usr/local/bin/batch --help >/tmp/__rbvsr_help.txt && \
    test -s /tmp/__rbvsr_help.txt && \
    rm -f /tmp/__rbvsr_help.txt

ENTRYPOINT ["batch"]
CMD ["--help"]