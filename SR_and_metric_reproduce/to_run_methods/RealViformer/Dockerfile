# syntax=docker/dockerfile:1.6

# RealViformer method image for SR orchestrator.
#
# Weights: downloaded from authors' Google Drive via gdown.
#   https://drive.google.com/drive/folders/1UzDfFSy5oELl7Z-umF_QhMQhUbUU378y

FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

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
        ffmpeg \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/RealViformer

ENV IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    FFMPEG_BIN=/usr/bin/ffmpeg

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

# -----------------------------------------------------------------------------
# 1) Download weights at build time from authors' Google Drive folder
# -----------------------------------------------------------------------------
# Authors' GDrive folder: 1UzDfFSy5oELl7Z-umF_QhMQhUbUU378y
# Contains: weights.pth
# Source: https://github.com/Yuehan717/RealViformer#usage
RUN pip install --no-cache-dir "gdown==5.2.0" && \
    mkdir -p /workspace/RealViformer/pretrained_models && \
    cd /tmp && \
    gdown --no-cookies --folder \
      "https://drive.google.com/drive/folders/1UzDfFSy5oELl7Z-umF_QhMQhUbUU378y" \
      -O realviformer_weights && \
    find /tmp/realviformer_weights -name "weights.pth" -print -exec \
      mv {} /workspace/RealViformer/pretrained_models/weights.pth \; && \
    rm -rf /tmp/realviformer_weights && \
    test -f /workspace/RealViformer/pretrained_models/weights.pth && \
    test "$(stat -c %s /workspace/RealViformer/pretrained_models/weights.pth)" -gt 10000000

ENV REALVIFORMER_MODEL_PATH=/workspace/RealViformer/pretrained_models/weights.pth

# -----------------------------------------------------------------------------
# 2) Python deps
# -----------------------------------------------------------------------------
COPY requirements.txt /workspace/RealViformer/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip && \
    python -m pip install -r /workspace/RealViformer/requirements.txt

# -----------------------------------------------------------------------------
# 3) Runtime code
# -----------------------------------------------------------------------------
COPY archs/ /workspace/RealViformer/archs/
COPY data_util.py /workspace/RealViformer/data_util.py
COPY img_util.py /workspace/RealViformer/img_util.py
COPY inference_realviformer.py /workspace/RealViformer/inference_realviformer.py
COPY README.md /workspace/RealViformer/README.md
COPY LICENSE /workspace/RealViformer/LICENSE

COPY batch_realviformer.py /workspace/RealViformer/batch_realviformer.py

# -----------------------------------------------------------------------------
# 4) Provide "batch" in PATH
# -----------------------------------------------------------------------------
COPY batch_realviformer_entrypoint.sh /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

# -----------------------------------------------------------------------------
# 5) Sanity checks
# -----------------------------------------------------------------------------
RUN test -x /usr/bin/ffmpeg && \
    /usr/bin/ffmpeg -hide_banner -encoders | grep -q "libx264" && \
    /usr/bin/ffmpeg -hide_banner -loglevel error \
      -f lavfi -i color=c=black:s=128x128:r=24 -frames:v 1 \
      -c:v libx264 -pix_fmt yuv420p /tmp/__x264_test.mp4 && \
    rm -f /tmp/__x264_test.mp4 && \
    test -f "/workspace/RealViformer/pretrained_models/weights.pth" && \
    test -f "/workspace/RealViformer/archs/realviformer_arch.py" && \
    test -f "/workspace/RealViformer/archs/spynet_arch.py" && \
    test -f "/workspace/RealViformer/batch_realviformer.py" && \
    test -x "/usr/local/bin/batch"

ENTRYPOINT ["batch"]
CMD ["--help"]