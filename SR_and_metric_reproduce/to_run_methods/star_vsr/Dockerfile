# syntax=docker/dockerfile:1.6

# STAR method image for SR orchestrator.
#
# Weights:
#   - heavy_deg.pt: authors' HuggingFace (SherryX/STAR).
#   - models/ (CLIP + VAE base components): third-party upstream
#     damo-vilab/i2vgen-xl on HuggingFace. STAR is built on top of I2VGen-XL
#     and reuses its CLIP/VAE, so this is the actual upstream source.

FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONNOUSERSITE=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        wget \
        unzip \
        ffmpeg \
        libglib2.0-0 \
        libgl1 \
        libsm6 \
        libxext6 \
        build-essential \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

ENV IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    FFMPEG_BIN=/usr/bin/ffmpeg

ENV HF_HUB_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0 \
    HF_DATASETS_OFFLINE=0

RUN test -x "${FFMPEG_BIN}" && \
    "${FFMPEG_BIN}" -hide_banner -encoders | grep -q "libx264" && \
    "${FFMPEG_BIN}" -hide_banner -loglevel error \
      -f lavfi -i color=c=black:s=128x128:r=24 -frames:v 1 \
      -c:v libx264 -pix_fmt yuv420p /tmp/__x264_test.mp4 && \
    rm -f /tmp/__x264_test.mp4

WORKDIR /workspace/star

# -----------------------------------------------------------------------------
# 1) Download STAR finetuned weight (heavy_deg.pt) from authors' HuggingFace
# -----------------------------------------------------------------------------
# Source: https://huggingface.co/SherryX/STAR
RUN mkdir -p pretrained_weights && \
    wget -nv --tries=3 --timeout=60 \
      "https://huggingface.co/SherryX/STAR/resolve/main/I2VGen-XL-based/heavy_deg.pt?download=true" \
      -O pretrained_weights/heavy_deg.pt && \
    test -f pretrained_weights/heavy_deg.pt && \
    test "$(stat -c %s pretrained_weights/heavy_deg.pt)" -gt 100000000

# -----------------------------------------------------------------------------
# 2) Download I2VGen-XL base components (CLIP + VAE) from upstream HuggingFace
# -----------------------------------------------------------------------------
# STAR reuses VGen / I2VGen-XL base model parts. Source:
#   https://huggingface.co/ali-vilab/i2vgen-xl  (or damo-vilab/i2vgen-xl)
# We pull only models/clip and models/vae subtrees. Adjust allow_patterns
# below if upstream repo layout changes.
RUN pip install --no-cache-dir "huggingface_hub==0.24.7" && \
    python - <<'PY'
import os
from huggingface_hub import snapshot_download

# Upstream I2VGen-XL by Alibaba (VGen). Both mirrors are acceptable;
# we prefer ali-vilab/i2vgen-xl, falling back to damo-vilab/i2vgen-xl.
candidates = ["ali-vilab/i2vgen-xl", "damo-vilab/i2vgen-xl"]
local_dir = "/workspace/star/pretrained_weights"
allow = [
    "models/clip/*",
    "models/vae/*",
    "models/v2-1_512-ema-pruned.ckpt",
]

last_err = None
for repo in candidates:
    try:
        print(f"[info] snapshot_download: {repo}")
        snapshot_download(
            repo_id=repo,
            repo_type="model",
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            allow_patterns=allow,
            max_workers=4,
        )
        print(f"[info] ok: {repo}")
        break
    except Exception as e:
        print(f"[warn] failed {repo}: {e}")
        last_err = e
else:
    raise RuntimeError(f"all upstream mirrors failed: {last_err}")

# sanity
clip_bin = os.path.join(local_dir, "models", "clip", "open_clip_pytorch_model.bin")
vae_dir  = os.path.join(local_dir, "models", "vae")
assert os.path.isfile(clip_bin), f"missing: {clip_bin}"
assert os.path.isdir(vae_dir),  f"missing: {vae_dir}"
print("[info] STAR base models ok")
PY

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1

# -----------------------------------------------------------------------------
# 3) Python deps
# -----------------------------------------------------------------------------
COPY requirements.txt /workspace/star/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip && \
    python -m pip install -r /workspace/star/requirements.txt

# -----------------------------------------------------------------------------
# 4) Runtime code
# -----------------------------------------------------------------------------
COPY star/ /workspace/star/

COPY batch_star.py /workspace/star/batch_star.py
COPY batch_star.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

# -----------------------------------------------------------------------------
# 5) Sanity checks
# -----------------------------------------------------------------------------
RUN test -f "/workspace/star/pretrained_weights/heavy_deg.pt" || \
    (echo "[error] STAR weights missing: /workspace/star/pretrained_weights/heavy_deg.pt" >&2; exit 10) && \
    test -f "/workspace/star/pretrained_weights/models/clip/open_clip_pytorch_model.bin" || \
    (echo "[error] STAR weights missing: /workspace/star/pretrained_weights/models/clip/open_clip_pytorch_model.bin" >&2; exit 10) && \
    test -d "/workspace/star/pretrained_weights/models/vae" || \
    (echo "[error] STAR weights missing: /workspace/star/pretrained_weights/models/vae" >&2; exit 10)

ENV STAR_MODEL_PATH=/workspace/star/pretrained_weights/heavy_deg.pt