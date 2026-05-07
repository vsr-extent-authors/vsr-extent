# syntax=docker/dockerfile:1.6
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/weights/torch \
    HF_HOME=/opt/weights/huggingface \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /workspace

# ffmpeg нужен для mask.mp4; libglib/libgomp - частые зависимости opencv
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt && \
    (pip uninstall -y opencv-python || true) && \
    pip install --no-cache-dir --force-reinstall opencv-python-headless

# --- Metric identity + defaults (IMPORTANT) ---
ENV METRIC_NAME=lpips \
    PYIQA_NAME=lpips \
    BLOCK_SIZE=32 \
    STRIDE=16 \
    PATCH_BATCH_SIZE=256 \
    SHAPE_POLICY=strict \
    WRITE_VISUAL=1 \
    FRAME_STRIDE=1 \
    MAX_FRAMES=0

# (Рекомендуется) Предзагрузка весов на этапе сборки, чтобы на кластере не тянуть интернет.
# Требует интернета НА builder-машине при docker build.
ENV HF_HUB_OFFLINE=0
RUN python3 - <<'PY'
import pyiqa
pyiqa.create_metric("lpips", device="cpu")
print("weights OK")
PY
ENV HF_HUB_OFFLINE=1

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]