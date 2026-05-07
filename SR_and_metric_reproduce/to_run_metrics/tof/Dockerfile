# syntax=docker/dockerfile:1.6

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# bash часто нужен, если внешний runner запускает контейнер через bash -lc.
# libglib/libgomp — частые runtime-зависимости opencv-python-headless.
# ffmpeg не обязателен для записи visual, потому что visual disabled,
# но полезен для диагностики/кодеков в окружении.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      bash \
      ffmpeg \
      libglib2.0-0 \
      libgomp1 \
      libsm6 \
      libxext6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

ENV METRIC_NAME=tof \
    TOF_FRAME_STRIDE=1 \
    TOF_MAX_FRAMES=0 \
    TOF_SHAPE_POLICY=strict \
    TOF_RANGE_MIN=0.0 \
    TOF_RANGE_MAX=10.0 \
    TOF_FARNEBACK_PYR_SCALE=0.5 \
    TOF_FARNEBACK_LEVELS=3 \
    TOF_FARNEBACK_WINSIZE=15 \
    TOF_FARNEBACK_ITERATIONS=3 \
    TOF_FARNEBACK_POLY_N=5 \
    TOF_FARNEBACK_POLY_SIGMA=1.2 \
    TOF_FARNEBACK_FLAGS=0

COPY batch.py /usr/local/bin/batch
RUN chmod +x /usr/local/bin/batch

ENTRYPOINT ["batch"]
CMD ["--help"]