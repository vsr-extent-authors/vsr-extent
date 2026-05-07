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

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p \
      /opt/weights/torch/hub/checkpoints \
      /tmp/.cache

COPY requirements.txt /workspace/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt && \
    (pip uninstall -y opencv-python || true) && \
    pip install --no-cache-dir --force-reinstall opencv-python-headless

# Bake LPIPS/AlexNet weights into image so runtime does not need internet.
RUN env -u PYTHONPATH -u PYTHONHOME -u PYTHONUSERBASE \
      HOME=/tmp XDG_CACHE_HOME=/tmp/.cache TORCH_HOME=/opt/weights/torch PYTHONNOUSERSITE=1 \
      python3 - <<'PY'
import lpips
import torch

for spatial in (False, True):
    m = lpips.LPIPS(net="alex", spatial=spatial)
    m.eval()
    print(f"lpips alex weights baked, spatial={spatial}")

print("torch cuda available:", torch.cuda.is_available())
PY

RUN find /opt/weights -type d -exec chmod 0777 {} + && \
    find /opt/weights -type f -exec chmod a+r {} + && \
    chmod 0777 /tmp/.cache

ENV METRIC_NAME=tlp \
    TLP_NET=alex \
    TLP_SPATIAL=0 \
    TLP_SCALE=100.0 \
    TLP_CUT_FRAMES=0 \
    TLP_FRAME_STRIDE=1 \
    TLP_MAX_FRAMES=0 \
    TLP_SHAPE_POLICY=strict \
    TLP_RANGE_MIN=0.0 \
    TLP_RANGE_MAX=100.0

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]