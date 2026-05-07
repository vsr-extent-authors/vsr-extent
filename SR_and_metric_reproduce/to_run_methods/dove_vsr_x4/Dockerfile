# syntax=docker/dockerfile:1.6

# DOVE method image for SR orchestrator.
#
# Weights: downloaded from authors' Google Drive via gdown.
#   Stage-2 (Final): 1Nl3XoJndMtpu6KPFcskUTkI0qWBiSXF2
#   https://drive.google.com/file/d/1Nl3XoJndMtpu6KPFcskUTkI0qWBiSXF2/view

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
        unzip \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENV IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    FFMPEG_BIN=/usr/bin/ffmpeg

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

# -----------------------------------------------------------------------------
# 1) Download weights at build time from authors' Google Drive
# -----------------------------------------------------------------------------
# Authors' GDrive file: 1Nl3XoJndMtpu6KPFcskUTkI0qWBiSXF2 (DOVE Stage-2, Final)
# Source: https://github.com/zhengchen1999/DOVE#-models
#
# The GDrive archive unpacks into pretrained_models/DOVE/ which is a full
# diffusers-style model folder with model_index.json and a "transformer"
# subdirectory. If the archive is a .pt single file, we still support both
# layouts: zip archive OR direct directory-in-zip OR tar.gz.
RUN pip install --no-cache-dir "gdown==5.2.0" && \
    mkdir -p pretrained_models && \
    cd /tmp && \
    gdown --no-cookies --fuzzy \
      "https://drive.google.com/file/d/1Nl3XoJndMtpu6KPFcskUTkI0qWBiSXF2/view" \
      -O dove_payload.bin && \
    test -s dove_payload.bin && \
    # detect archive type
    if file dove_payload.bin | grep -qi "Zip archive"; then \
        echo "[info] DOVE payload: zip"; \
        unzip -q dove_payload.bin -d /workspace/pretrained_models; \
    elif file dove_payload.bin | grep -qi "gzip compressed"; then \
        echo "[info] DOVE payload: tar.gz"; \
        tar -xzf dove_payload.bin -C /workspace/pretrained_models; \
    elif file dove_payload.bin | grep -qi "POSIX tar archive"; then \
        echo "[info] DOVE payload: tar"; \
        tar -xf dove_payload.bin -C /workspace/pretrained_models; \
    else \
        echo "[error] unknown DOVE payload format:" && \
        file dove_payload.bin && \
        exit 11; \
    fi && \
    rm -f dove_payload.bin && \
    # Normalize location: final path must be /workspace/pretrained_models/DOVE
    if [ ! -d /workspace/pretrained_models/DOVE ]; then \
        CAND=$(find /workspace/pretrained_models -maxdepth 2 -name "model_index.json" -exec dirname {} \; | head -n1); \
        echo "[info] normalizing DOVE dir from ${CAND}"; \
        test -n "${CAND}" && \
        [ "${CAND}" != "/workspace/pretrained_models/DOVE" ] && \
        mv "${CAND}" /workspace/pretrained_models/DOVE; \
    fi && \
    test -f /workspace/pretrained_models/DOVE/model_index.json && \
    test -d /workspace/pretrained_models/DOVE/transformer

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
COPY batch_dove.py /workspace/batch_dove.py
COPY batch_dove.py /workspace/batch.py
COPY dove_runtime.py /workspace/dove_runtime.py
COPY dove_spatial.py /workspace/dove_spatial.py
COPY dove_videoio.py /workspace/dove_videoio.py
COPY prompt_embeddings/ /workspace/pretrained_models/prompt_embeddings/

# -----------------------------------------------------------------------------
# 4) Provide "batch" in PATH
# -----------------------------------------------------------------------------
COPY batch_dove_entrypoint.sh /usr/local/bin/batch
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
    test -x "/usr/local/bin/batch" && \
    test -d "/workspace/pretrained_models/DOVE" && \
    test -f "/workspace/pretrained_models/DOVE/model_index.json" && \
    test -d "/workspace/pretrained_models/DOVE/transformer" && \
    test -f "/workspace/pretrained_models/prompt_embeddings/e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors" && \
    test -f "/workspace/batch.py" && \
    test -f "/workspace/batch_dove.py"

ENTRYPOINT ["batch"]
CMD ["--help"]