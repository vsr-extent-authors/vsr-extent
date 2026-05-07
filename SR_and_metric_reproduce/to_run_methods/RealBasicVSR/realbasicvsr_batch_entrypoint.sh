#!/usr/bin/env bash
set -euo pipefail

# Orchestrator calls:
#   batch --manifest <PATH> --status-out <PATH>
#
# We run python with:
#   -s => disable user site-packages, avoiding host/user package pollution.

PY=python3
if ! command -v python3 >/dev/null 2>&1; then
  PY=python
fi

export PYTHONNOUSERSITE=1

exec "${PY}" -s /workspace/RealBasicVSR/batch_realbasicvsr.py batch "$@"