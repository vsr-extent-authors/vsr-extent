# syntax=docker/dockerfile:1.6
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# IMPORTANT:
# - metrics emitter запускает контейнер через: bash -lc "...", поэтому bash должен быть.
# - для video-visual нужен ffmpeg (пишем DataMaskV1 lossless mp4 через libx264rgb)
# - opencv-python-headless часто требует libglib2.0-0 и libgomp1.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      bash \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

# --- defaults (можно переопределять через env при запуске Slurm jobs) ---
ENV METRIC_NAME=ldl \
    LDL_KSIZE=7 \
    LDL_SHAPE_POLICY=strict \
    LDL_PREVIEW_PERCENTILE=99.9 \
    LDL_WRITE_RAW_NPY=1 \
    LDL_FRAME_STRIDE=1 \
    LDL_MAX_FRAMES=0 \
    LDL_FFMPEG_PRESET=ultrafast

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]