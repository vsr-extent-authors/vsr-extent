# syntax=docker/dockerfile:1.6
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/weights/torch \
    HF_HOME=/opt/weights/huggingface \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /workspace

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

ENV METRIC_NAME=dists \
    PYIQA_NAME=dists \
    BLOCK_SIZE=16 \
    STRIDE=16 \
    PATCH_BATCH_SIZE=512 \
    SHAPE_POLICY=strict \
    WRITE_VISUAL=1 \
    FRAME_STRIDE=1 \
    MAX_FRAMES=0

ENV HF_HUB_OFFLINE=0
RUN python3 - <<PY
import pyiqa
pyiqa.create_metric("dists", device="cpu")
print("weights OK")
PY
ENV HF_HUB_OFFLINE=1

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]