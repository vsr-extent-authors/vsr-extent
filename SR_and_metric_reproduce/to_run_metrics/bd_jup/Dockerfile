# syntax=docker/dockerfile:1.6
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONNOUSERSITE=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TORCH_HOME=/opt/weights/torch

WORKDIR /workspace

# ffmpeg нужен для записи lossless mask.mp4 (DataMaskV1)
# libglib/libgomp — частые зависимости opencv-python-headless
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Готовим writable/readable cache/weights dirs для arbitrary docker --user
RUN mkdir -p \
      /opt/weights/torch/hub/checkpoints \
      /tmp/.cache

COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

# -----------------------------------------------------------------------------
# Предзагрузка LPIPS/torchvision весов В IMAGE, чтобы runtime не пытался качать
# их в /.cache или ~/.cache под arbitrary numeric user.
#
# Пекём оба trunk'а, которые поддерживает batch.py: alex и vgg.
# -----------------------------------------------------------------------------
RUN env -u PYTHONPATH -u PYTHONHOME -u PYTHONUSERBASE \
      HOME=/tmp XDG_CACHE_HOME=/tmp/.cache TORCH_HOME=/opt/weights/torch PYTHONNOUSERSITE=1 \
      python3 - <<'PY'
import lpips

for net in ("alex", "vgg"):
    m = lpips.LPIPS(net=net)
    m.eval()
    print(f"lpips weights baked for {net}")
PY

# Делаем baked weights доступными для произвольного UID/GID в docker run --user
RUN find /opt/weights -type d -exec chmod 0777 {} + && \
    find /opt/weights -type f -exec chmod a+r {} + && \
    chmod 0777 /tmp/.cache

# -----------------------------------------------------------------------------
# Метрика: bd_jup (параметры по умолчанию можно менять env-ами при запуске)
# -----------------------------------------------------------------------------
ENV METRIC_NAME=bd_jup \
    BD_LPIPS_NET=alex \
    BD_LPIPS_BLOCK=32 \
    BD_LPIPS_STRIDE=16 \
    BD_ERQA_BLOCK=8 \
    BD_ERQA_STRIDE=8 \
    BD_ERQA_THRESHOLD1=0.9 \
    BD_ERQA_THRESHOLD2=0.99 \
    BD_ERQA_WEIGHT=0.4 \
    BD_LPIPS_WEIGHT=0.6 \
    BD_LPIPS_PATCH_BATCH_SIZE=256 \
    BD_ERQA_PATCH_BATCH_SIZE=1024 \
    BD_FRAME_STRIDE=1 \
    BD_MAX_FRAMES=0 \
    SHAPE_POLICY=strict \
    WRITE_VISUAL=1 \
    MASK_RANGE_MIN=0.0 \
    MASK_RANGE_MAX=1.0 \
    FFMPEG_PRESET=ultrafast

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]