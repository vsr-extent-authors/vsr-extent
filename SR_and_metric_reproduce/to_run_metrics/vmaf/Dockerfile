# syntax=docker/dockerfile:1.6

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Build deps for libvmaf + runtime deps for OpenCV.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      pkg-config \
      nasm \
      xxd \
      git \
      ca-certificates \
      python3 \
      python3-pip \
      python3-venv \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Use recent meson/ninja from pip, because distro meson can be old.
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install meson ninja

# Python deps for the orchestrator adapter.
COPY requirements.txt /tmp/vmaf_metric_requirements.txt
RUN python3 -m pip install -r /tmp/vmaf_metric_requirements.txt

# Copy full VMAF source checkout.
WORKDIR /opt/vmaf
COPY . /opt/vmaf

# Build libvmaf command-line tool.
#
# enable_float=true is useful because some models/features are float-based.
# default-library=static avoids LD_LIBRARY_PATH surprises.
RUN meson setup libvmaf/build libvmaf \
      --buildtype release \
      --default-library=static \
      -Denable_float=true && \
    ninja -C libvmaf/build

# Expose vmaf executable.
RUN test -x /opt/vmaf/libvmaf/build/tools/vmaf && \
    ln -sf /opt/vmaf/libvmaf/build/tools/vmaf /usr/local/bin/vmaf && \
    /usr/local/bin/vmaf --version || true

# Metric defaults. Can be overridden at runtime.
#
# VMAF_MODEL_SPEC:
#   Default uses built-in vmaf_v0.6.1 model.
#   For NEG, if available in your build, you can try:
#     VMAF_MODEL_SPEC=version=vmaf_v0.6.1neg
#   Or use explicit path syntax:
#     VMAF_MODEL_SPEC=path=/opt/vmaf/model/vmaf_float_v0.6.1.json
#
# VMAF_PIXEL_FORMAT=444:
#   Adapter writes temporary raw YUV444p 8-bit streams from decoded BGR frames.
#   This avoids even-width/even-height constraints of yuv420p crops.
ENV METRIC_NAME=vmaf \
    VMAF_EXECUTABLE=vmaf \
    VMAF_MODEL_SPEC=version=vmaf_v0.6.1 \
    VMAF_SCORE_KEY=vmaf \
    VMAF_THREADS=8 \
    VMAF_FRAME_STRIDE=1 \
    VMAF_MAX_FRAMES=0 \
    VMAF_SHAPE_POLICY=strict \
    VMAF_PIXEL_FORMAT=444 \
    VMAF_BITDEPTH=8 \
    VMAF_EXTRA_FEATURES="" \
    VMAF_TIMEOUT_SEC=0

# Install batch adapter.
COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

WORKDIR /workspace

ENTRYPOINT ["batch"]
CMD ["--help"]