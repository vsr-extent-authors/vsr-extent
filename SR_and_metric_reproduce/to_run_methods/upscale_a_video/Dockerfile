# syntax=docker/dockerfile:1.6

# Upscale-A-Video method image for SR orchestrator.
#
# Weights: downloaded from authors' Google Drive folder via gdown.
#   https://drive.google.com/drive/folders/1O8pbeR1hsRlFUU8O4EULe-lOKNGEWZl1

FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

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
        curl \
        wget \
        ffmpeg \
        libglib2.0-0 \
        libgl1-mesa-glx \
        libsm6 \
        libxext6 \
        unzip \
        pkg-config \
        libavformat-dev \
        libavcodec-dev \
        libavdevice-dev \
        libavfilter-dev \
        libavutil-dev \
        libswscale-dev \
        libswresample-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENV IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    FFMPEG_BIN=/usr/bin/ffmpeg

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

# -----------------------------------------------------------------------------
# 1) Download weights at build time from authors' Google Drive folder
# -----------------------------------------------------------------------------
# Authors' GDrive folder: 1O8pbeR1hsRlFUU8O4EULe-lOKNGEWZl1
# Contains the full upscale_a_video/{unet,vae,text_encoder,tokenizer,scheduler,
# low_res_scheduler,propagator} tree.
# Source: https://github.com/sczhou/Upscale-A-Video#-dependencies-and-installation
RUN pip install --no-cache-dir "gdown==5.2.0" && \
    mkdir -p pretrained_models && \
    cd /tmp && \
    gdown --no-cookies --folder \
      "https://drive.google.com/drive/folders/1O8pbeR1hsRlFUU8O4EULe-lOKNGEWZl1" \
      -O uav_gdrive && \
    # Locate the downloaded tree and normalize layout to
    # /workspace/pretrained_models/upscale_a_video/...
    SRC_DIR=$(find /tmp/uav_gdrive -type d -name "unet" -exec dirname {} \; | head -n1) && \
    echo "[info] detected upscale_a_video payload root: ${SRC_DIR}" && \
    test -n "${SRC_DIR}" && \
    mkdir -p /workspace/pretrained_models/upscale_a_video && \
    cp -rT "${SRC_DIR}" /workspace/pretrained_models/upscale_a_video && \
    rm -rf /tmp/uav_gdrive && \
    test -f /workspace/pretrained_models/upscale_a_video/unet/unet_video.bin && \
    test -f /workspace/pretrained_models/upscale_a_video/vae/vae_3d.bin

# -----------------------------------------------------------------------------
# 2) Python deps
# -----------------------------------------------------------------------------
COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

# -----------------------------------------------------------------------------
# 3) Runtime code
# -----------------------------------------------------------------------------
COPY batch_uav.py /workspace/batch_uav.py
COPY uav_spatial.py /workspace/uav_spatial.py
COPY uav_videoio.py /workspace/uav_videoio.py
COPY models_video/ /workspace/models_video/

# -----------------------------------------------------------------------------
# 4) Provide "batch" in PATH
# -----------------------------------------------------------------------------
COPY uav_batch_entrypoint.sh /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

# -----------------------------------------------------------------------------
# 5) Sanity checks
# -----------------------------------------------------------------------------
RUN test -x /usr/bin/ffmpeg && \
    /usr/bin/ffmpeg -hide_banner -encoders | grep -q "libx264" && \
    test -d "/workspace/pretrained_models/upscale_a_video" && \
    test -f "/workspace/pretrained_models/upscale_a_video/unet/unet_video.bin" && \
    test -f "/workspace/pretrained_models/upscale_a_video/vae/vae_3d.bin" && \
    test -f "/workspace/pretrained_models/upscale_a_video/vae/vae_3d_config.json" && \
    test -f "/workspace/pretrained_models/upscale_a_video/unet/unet_video_config.json"

ENTRYPOINT ["batch"]
CMD ["--help"]