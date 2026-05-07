# syntax=docker/dockerfile:1.6

# DeSRA metric image for SR orchestrator.
#
# Weights: SegFormer MiT-B5 (ADE20K, 640x640, 160k) from OpenMMLab — the
# upstream author of the SegFormer checkpoint used by DeSRA.
# Source:
#   https://download.openmmlab.com/mmsegmentation/v0.5/segformer/
#   segformer_mit-b5_640x640_160k_ade20k/
#   segformer_mit-b5_640x640_160k_ade20k_20210801_121243-41d2845b.pth

FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    DESRA_WEIGHTS_DIR=/opt/weights/desra \
    DESRA_CONFIG_PATH=/workspace/mmsegmentation/segformer_mit-b5_8xb2-160k_ade20k-640x640.py \
    DESRA_SEMANTIC_INTERVAL_TXT=/workspace/mmsegmentation/SSIM_MSE_GAN_threshold.txt

WORKDIR /workspace

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      wget \
      unzip \
      ca-certificates \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
      libsm6 \
      libxext6 \
      gcc \
      g++ \
      make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install \
      "setuptools==80.9.0" \
      wheel \
      ninja \
      "cython<3" && \
    pip install -r /workspace/requirements.txt

COPY mmsegmentation /workspace/mmsegmentation

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "mmengine==0.10.7" && \
    pip install -r /workspace/mmsegmentation/requirements/runtime.txt && \
    MAX_JOBS=4 MMCV_WITH_OPS=1 FORCE_CUDA=0 \
      pip install --no-build-isolation -v "mmcv==2.2.0" && \
    pip install --no-build-isolation -e /workspace/mmsegmentation

RUN env -u PYTHONPATH -u PYTHONHOME -u PYTHONUSERBASE PYTHONNOUSERSITE=1 \
    python - <<'PY'
import mmseg
from mmseg.apis import init_model, inference_model
print("mmseg import OK under sanitized env:", mmseg.__file__)
PY

# -----------------------------------------------------------------------------
# Download SegFormer MiT-B5 weights from upstream (OpenMMLab mirror).
# This is the same exact checkpoint DeSRA authors reference in their README.
# -----------------------------------------------------------------------------
ARG SEGFORMER_URL="https://download.openmmlab.com/mmsegmentation/v0.5/segformer/segformer_mit-b5_640x640_160k_ade20k/segformer_mit-b5_640x640_160k_ade20k_20210801_121243-41d2845b.pth"

RUN mkdir -p /opt/weights/desra && \
    cd /tmp && \
    wget -nv --tries=3 --timeout=60 \
      "${SEGFORMER_URL}" \
      -O segformer.pth && \
    test -f segformer.pth && \
    test "$(stat -c %s segformer.pth)" -gt 10000000 && \
    mv -f segformer.pth /opt/weights/desra/segformer.pth

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]