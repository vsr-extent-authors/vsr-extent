# syntax=docker/dockerfile:1.6
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# ffmpeg нужен для записи mask.mp4 (lossless DataMaskV1 через libx264rgb)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

# ---- Metric defaults (override via env in Slurm job if needed) ----
ENV METRIC_NAME=ssm_jup \
    SSM_SHAPE_POLICY=strict \
    SSM_LOCAL_WEIGHTS_KSIZE=33 \
    SSM_GAUSSIAN_KSIZE=103 \
    SSM_GAUSSIAN_SIGMA=33 \
    SSM_RANGE_MIN=-1.0 \
    SSM_RANGE_MAX=1.0 \
    SSM_WRITE_VISUAL=1 \
    SSM_FRAME_STRIDE=1 \
    SSM_MAX_FRAMES=0 \
    SSM_FFMPEG_PRESET=ultrafast

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]