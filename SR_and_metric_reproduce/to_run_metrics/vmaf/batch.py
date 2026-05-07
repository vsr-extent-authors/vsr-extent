#!/usr/bin/env python3
"""
VMAF metric adapter for SR orchestrator.

Contract:
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record includes:
  - input_hash: str
  - input_type: "image" | "video"
  - rel_path: str
  - sr_output_path: str
  - gt_path: str
  - metric_json_path: str
  - metric_visual_path: str, intentionally ignored here

Behavior:
  - Spatial v6 crop: center 50% x 50%.
  - Video: full video by default, with VMAF_FRAME_STRIDE and VMAF_MAX_FRAMES.
  - VMAF is run on temporary raw YUV444p 8-bit cropped streams.
  - VMAF output is parsed from libvmaf JSON.
  - Main score direction is normalized to "higher = worse":

        vmaf_badness = 1 - clip(vmaf_score, 0, 100) / 100

  - clip_scalars/per_frame/histogram use vmaf_badness.
  - Original VMAF score and features are stored in extra.vmaf_per_frame.

Important:
  Standard VMAF includes motion2, which is temporal. This adapter runs VMAF once
  per cropped sequence, so per-frame scores are produced, but motion2 is computed
  using neighboring frames. This is canonical VMAF behavior.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np


# =============================================================================
# v6 window: center-crop 50% x 50% spatial
# =============================================================================

V6_SPATIAL_FRAC = 0.5
V6_TEMPORAL_SEC = 2.0


def v6_spatial_bbox(h: int, w: int, frac: float = V6_SPATIAL_FRAC) -> Tuple[int, int, int, int]:
    """Returns (x0, y0, x1, y1) for center crop of size round(frac*w) x round(frac*h)."""
    h = int(h)
    w = int(w)
    ch = max(1, int(round(float(frac) * h)))
    cw = max(1, int(round(float(frac) * w)))
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return x0, y0, x0 + cw, y0 + ch


def v6_temporal_bounds(
    n_total: int, fps: float, sec: float = V6_TEMPORAL_SEC
) -> Tuple[int, int, float, float]:
    """
    Present for schema compatibility, but not used by this adapter by default.
    Current behavior matches the other active metrics: temporal_mode=full_video.
    """
    n = int(max(0, int(n_total)))
    f = float(fps) if fps and fps > 0 else 0.0
    if n <= 0:
        return 0, 0, 0.0, 0.0
    if f <= 0:
        return 0, n, 0.0, 0.0
    k = int(round(float(sec) * f))
    if k <= 0 or k >= n:
        return 0, n, 0.0, float(n) / f
    f_start = max(0, (n - k) // 2)
    f_end = min(n, f_start + k)
    return f_start, f_end, float(f_start) / f, float(f_end) / f


# =============================================================================
# Scores schema helpers, aligned with your other metrics
# =============================================================================

SCORE_SCHEMA_VERSION = "1.0"
HIST_BINS_DEFAULT = 256
BBOX_MIN_AREA = 10


def _finite_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    if not math.isfinite(v):
        return float(default)
    return float(v)


def apply_metric_mode(raw: np.ndarray, mode: str) -> np.ndarray:
    """Direction normalization so that higher = worse."""
    if raw.ndim != 2:
        raise ValueError(f"expected 2D map, got {raw.shape}")

    r = raw.astype(np.float32, copy=False)

    if mode == "ssim":
        r = 1.0 - np.clip(r, 0.0, 1.0)
    elif mode == "badness":
        pass
    elif mode == "signed":
        r = np.maximum(r, 0.0)
    else:
        raise ValueError(f"unknown metric_mode: {mode!r}")

    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    return r.astype(np.float32, copy=False)


def _mean_topk(a: np.ndarray, k: int) -> float:
    a = a.reshape(-1)
    k = int(max(1, min(int(k), int(a.size))))
    if k >= a.size:
        return float(a.mean())
    idx = np.argpartition(a, a.size - k)[a.size - k:]
    return float(a[idx].mean())


def compute_frame_scores(m: np.ndarray) -> Dict[str, float]:
    """
    Generic 2D-map frame scores.

    VMAF adapter mostly uses FrameScoreAccumulator.add_constant(), because VMAF
    produces one scalar per frame, not a spatial heatmap.
    """
    if m.ndim != 2:
        raise ValueError(f"expected 2D, got {m.shape}")

    H, W = int(m.shape[0]), int(m.shape[1])
    flat = m.reshape(-1).astype(np.float64, copy=False)
    n = int(flat.size)

    if n == 0:
        return {
            "frame_mean": 0.0,
            "frame_peak": 0.0,
            "frame_p90": 0.0,
            "frame_p99": 0.0,
            "frame_top1pct": 0.0,
            "frame_top5pct": 0.0,
            "frame_top10pct": 0.0,
            "frame_entropy": 0.0,
            "frame_support_area_frac": 0.0,
            "frame_bbox_valid": 0,
            "frame_bbox_cx_rel": -1.0,
            "frame_bbox_cy_rel": -1.0,
            "frame_bbox_area_frac": 0.0,
        }

    frame_mean = float(flat.mean())
    frame_peak = float(flat.max())
    frame_p90 = float(np.percentile(flat, 90.0))
    frame_p99 = float(np.percentile(flat, 99.0))

    k1 = max(1, int(math.floor(0.01 * n)))
    k5 = max(1, int(math.floor(0.05 * n)))
    k10 = max(1, int(math.floor(0.10 * n)))

    frame_top1pct = _mean_topk(flat, k1)
    frame_top5pct = _mean_topk(flat, k5)
    frame_top10pct = _mean_topk(flat, k10)

    ssum = float(flat.sum())
    if ssum > 0.0 and n > 1:
        p = flat / ssum
        p_nz = p[p > 0.0]
        entropy = -float((p_nz * np.log(p_nz)).sum()) / float(math.log(n)) if p_nz.size else 0.0
    else:
        entropy = 0.0
    entropy = float(max(0.0, min(1.0, entropy)))

    if frame_peak > 1e-12:
        tau = max(frame_p90, 0.6 * frame_peak)
        mask_u8 = (m.astype(np.float64) >= float(tau)).astype(np.uint8)
        frame_support = float(mask_u8.mean())

        num, _labels, stats, _cents = cv2.connectedComponentsWithStats(mask_u8, 8)
        bbox_valid = 0
        cx_rel = -1.0
        cy_rel = -1.0
        bbox_area_frac = 0.0

        if num > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            if areas.size > 0 and int(areas.max()) >= int(BBOX_MIN_AREA):
                lidx = 1 + int(np.argmax(areas))
                x0 = int(stats[lidx, cv2.CC_STAT_LEFT])
                y0 = int(stats[lidx, cv2.CC_STAT_TOP])
                bw = int(stats[lidx, cv2.CC_STAT_WIDTH])
                bh = int(stats[lidx, cv2.CC_STAT_HEIGHT])

                bbox_valid = 1
                cx_rel = float(x0 + bw / 2.0) / float(W)
                cy_rel = float(y0 + bh / 2.0) / float(H)
                bbox_area_frac = float(bw * bh) / float(W * H)
    else:
        frame_support = 0.0
        bbox_valid = 0
        cx_rel = -1.0
        cy_rel = -1.0
        bbox_area_frac = 0.0

    return {
        "frame_mean": frame_mean,
        "frame_peak": frame_peak,
        "frame_p90": frame_p90,
        "frame_p99": frame_p99,
        "frame_top1pct": frame_top1pct,
        "frame_top5pct": frame_top5pct,
        "frame_top10pct": frame_top10pct,
        "frame_entropy": entropy,
        "frame_support_area_frac": frame_support,
        "frame_bbox_valid": int(bbox_valid),
        "frame_bbox_cx_rel": float(cx_rel),
        "frame_bbox_cy_rel": float(cy_rel),
        "frame_bbox_area_frac": float(bbox_area_frac),
    }


class FrameScoreAccumulator:
    _KEYS = (
        "frame_mean",
        "frame_peak",
        "frame_p90",
        "frame_p99",
        "frame_top1pct",
        "frame_top5pct",
        "frame_top10pct",
        "frame_entropy",
        "frame_support_area_frac",
        "frame_bbox_valid",
        "frame_bbox_cx_rel",
        "frame_bbox_cy_rel",
        "frame_bbox_area_frac",
    )

    def __init__(self, *, hist_range, hist_bins: int = HIST_BINS_DEFAULT):
        lo, hi = float(hist_range[0]), float(hist_range[1])
        if not (hi > lo):
            hi = lo + 1.0

        self._lo = lo
        self._hi = hi
        self._edges = np.linspace(lo, hi, int(hist_bins) + 1, dtype=np.float64)

        self._counts = np.zeros(int(hist_bins), dtype=np.int64)
        self._n_under = 0
        self._n_over = 0
        self._n_px = 0

        self._pf: Dict[str, list] = {k: [] for k in self._KEYS}

        self._frame_hist_counts: list[np.ndarray] = []
        self._frame_hist_under: list[int] = []
        self._frame_hist_over: list[int] = []
        self._frame_hist_npx: list[int] = []

    def _add_scores_and_hist(self, fs: Dict[str, float], h: np.ndarray, n_under: int, n_over: int, n_px: int) -> Dict[str, float]:
        for k in self._KEYS:
            self._pf[k].append(fs[k])

        h = h.astype(np.int64, copy=False)

        self._n_px += int(n_px)
        self._n_under += int(n_under)
        self._n_over += int(n_over)
        self._counts += h

        self._frame_hist_counts.append(h.copy())
        self._frame_hist_under.append(int(n_under))
        self._frame_hist_over.append(int(n_over))
        self._frame_hist_npx.append(int(n_px))

        return fs

    def add(self, m: np.ndarray) -> Dict[str, float]:
        fs = compute_frame_scores(m)

        flat = m.astype(np.float64, copy=False).ravel()
        n_px = int(flat.size)
        n_under = int(np.sum(flat < self._lo))
        n_over = int(np.sum(flat > self._hi))
        h, _ = np.histogram(flat, bins=self._edges)

        return self._add_scores_and_hist(fs, h.astype(np.int64), n_under, n_over, n_px)

    def add_constant(self, value: float, *, h: int, w: int) -> Dict[str, float]:
        """
        Add a constant HxW map without materializing it.

        VMAF returns a scalar per frame. To keep the same schema as spatial-map
        metrics, we treat that scalar as a constant map over the evaluated crop.
        """
        H = int(h)
        W = int(w)
        n = int(max(0, H * W))

        v = _finite_float(value, 0.0)
        v = float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))

        if n <= 0:
            fs = {
                "frame_mean": 0.0,
                "frame_peak": 0.0,
                "frame_p90": 0.0,
                "frame_p99": 0.0,
                "frame_top1pct": 0.0,
                "frame_top5pct": 0.0,
                "frame_top10pct": 0.0,
                "frame_entropy": 0.0,
                "frame_support_area_frac": 0.0,
                "frame_bbox_valid": 0,
                "frame_bbox_cx_rel": -1.0,
                "frame_bbox_cy_rel": -1.0,
                "frame_bbox_area_frac": 0.0,
            }
        else:
            if v > 1e-12:
                bbox_valid = 1 if n >= BBOX_MIN_AREA else 0
                cx_rel = 0.5 if bbox_valid else -1.0
                cy_rel = 0.5 if bbox_valid else -1.0
                bbox_area_frac = 1.0 if bbox_valid else 0.0
                support = 1.0
                entropy = 1.0 if n > 1 else 0.0
            else:
                bbox_valid = 0
                cx_rel = -1.0
                cy_rel = -1.0
                bbox_area_frac = 0.0
                support = 0.0
                entropy = 0.0

            fs = {
                "frame_mean": v,
                "frame_peak": v,
                "frame_p90": v,
                "frame_p99": v,
                "frame_top1pct": v,
                "frame_top5pct": v,
                "frame_top10pct": v,
                "frame_entropy": float(entropy),
                "frame_support_area_frac": float(support),
                "frame_bbox_valid": int(bbox_valid),
                "frame_bbox_cx_rel": float(cx_rel),
                "frame_bbox_cy_rel": float(cy_rel),
                "frame_bbox_area_frac": float(bbox_area_frac),
            }

        bins = int(len(self._edges) - 1)
        hist = np.zeros((bins,), dtype=np.int64)

        n_under = 0
        n_over = 0

        if n > 0:
            if v < self._lo:
                n_under = n
            elif v > self._hi:
                n_over = n
            else:
                idx = int(np.searchsorted(self._edges, v, side="right") - 1)
                if idx < 0:
                    n_under = n
                else:
                    if idx >= bins:
                        idx = bins - 1
                    hist[idx] = n

        return self._add_scores_and_hist(fs, hist, n_under, n_over, n)

    @property
    def n_frames(self) -> int:
        return len(self._pf["frame_mean"])

    def per_frame(self) -> Dict[str, list]:
        return {k: list(v) for k, v in self._pf.items()}

    def clip_scalars(self) -> Dict[str, float]:
        fm = np.asarray(self._pf["frame_mean"], dtype=np.float64)
        fp = np.asarray(self._pf["frame_peak"], dtype=np.float64)
        ft1 = np.asarray(self._pf["frame_top1pct"], dtype=np.float64)
        ft5 = np.asarray(self._pf["frame_top5pct"], dtype=np.float64)
        ft10 = np.asarray(self._pf["frame_top10pct"], dtype=np.float64)

        if fm.size == 0:
            return {
                "mean": 0.0,
                "peak": 0.0,
                "p50_of_means": 0.0,
                "p90_of_means": 0.0,
                "p99_of_means": 0.0,
                "std_of_means": 0.0,
                "mean_of_top1pct": 0.0,
                "mean_of_top5pct": 0.0,
                "mean_of_top10pct": 0.0,
            }

        return {
            "mean": float(fm.mean()),
            "peak": float(fp.max()),
            "p50_of_means": float(np.percentile(fm, 50.0)),
            "p90_of_means": float(np.percentile(fm, 90.0)),
            "p99_of_means": float(np.percentile(fm, 99.0)),
            "std_of_means": float(fm.std(ddof=0)),
            "mean_of_top1pct": float(ft1.mean()),
            "mean_of_top5pct": float(ft5.mean()),
            "mean_of_top10pct": float(ft10.mean()),
        }

    def histogram(self) -> Dict[str, Any]:
        return {
            "bin_edges": [float(x) for x in self._edges],
            "bin_counts": [int(x) for x in self._counts],
            "n_underflow": int(self._n_under),
            "n_overflow": int(self._n_over),
            "n_total_pixels": int(self._n_px),
            "range_lo": float(self._lo),
            "range_hi": float(self._hi),
        }

    def per_frame_histogram(self) -> Dict[str, Any]:
        return {
            "bin_edges": [float(x) for x in self._edges],
            "bin_counts": [[int(v) for v in row.tolist()] for row in self._frame_hist_counts],
            "n_underflow": [int(x) for x in self._frame_hist_under],
            "n_overflow": [int(x) for x in self._frame_hist_over],
            "n_total_pixels": [int(x) for x in self._frame_hist_npx],
            "range_lo": float(self._lo),
            "range_hi": float(self._hi),
            "n_bins": int(len(self._edges) - 1),
            "n_frames": int(len(self._frame_hist_counts)),
        }


def build_scores_json(
    *,
    metric_name: str,
    metric_mode: str,
    input_type: str,
    input_hash: str,
    rel_path: str,
    sr_path: Path,
    gt_path: Path,
    crop: Dict[str, Any],
    acc: FrameScoreAccumulator,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    obj = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "metric_name": str(metric_name),
        "metric_mode": str(metric_mode),
        "input_type": str(input_type),
        "input_hash": str(input_hash),
        "rel_path": str(rel_path),
        "sr_path": str(sr_path),
        "gt_path": str(gt_path),
        "sr_clip_mp4": str(Path(sr_path).name),
        "gt_clip_mp4": str(Path(gt_path).name),
        "crop": dict(crop),
        "clip_scalars": acc.clip_scalars(),
        "per_frame": acc.per_frame(),
        "histogram": acc.histogram(),
        "per_frame_histogram": acc.per_frame_histogram(),
    }
    if extra:
        obj["extra"] = dict(extra)
    return obj


# =============================================================================
# Env/config
# =============================================================================

def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v if v else str(default)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    if not v:
        return int(default)
    try:
        return int(v)
    except Exception:
        return int(default)


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name, "").strip()
    if not v:
        return float(default)
    try:
        return float(v)
    except Exception:
        return float(default)


METRIC_NAME = _env_str("METRIC_NAME", "vmaf").strip() or "vmaf"

VMAF_EXECUTABLE = _env_str("VMAF_EXECUTABLE", "vmaf").strip() or "vmaf"

# Recommended default for libvmaf v2/v3 CLI.
# Examples:
#   version=vmaf_v0.6.1
#   version=vmaf_v0.6.1neg
#   path=/opt/vmaf/model/vmaf_float_v0.6.1.json
VMAF_MODEL_SPEC = _env_str("VMAF_MODEL_SPEC", "version=vmaf_v0.6.1").strip()

# Used to pick score from libvmaf JSON frame metrics.
# Default frame metric key is usually "vmaf".
VMAF_SCORE_KEY = _env_str("VMAF_SCORE_KEY", "vmaf").strip()

VMAF_THREADS = max(1, _env_int("VMAF_THREADS", 8))
VMAF_FRAME_STRIDE = max(1, _env_int("VMAF_FRAME_STRIDE", 1))
VMAF_MAX_FRAMES = _env_int("VMAF_MAX_FRAMES", 0)

VMAF_SHAPE_POLICY = _env_str("VMAF_SHAPE_POLICY", "strict").strip().lower()
if VMAF_SHAPE_POLICY not in ("strict", "center_crop"):
    VMAF_SHAPE_POLICY = "strict"

# This adapter currently writes only raw yuv444p 8-bit.
VMAF_PIXEL_FORMAT = _env_str("VMAF_PIXEL_FORMAT", "444").strip()
VMAF_BITDEPTH = int(_env_int("VMAF_BITDEPTH", 8))

# Optional extra libvmaf features, comma-separated, for example:
#   VMAF_EXTRA_FEATURES=float_psnr,float_ssim
VMAF_EXTRA_FEATURES = [
    x.strip()
    for x in _env_str("VMAF_EXTRA_FEATURES", "").split(",")
    if x.strip()
]

# 0 means no timeout.
VMAF_TIMEOUT_SEC = float(_env_float("VMAF_TIMEOUT_SEC", 0.0))

METRIC_MODE = "badness"
HIST_RANGE = (0.0, 1.0)


# =============================================================================
# Logging / JSONL / atomic writes
# =============================================================================

def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception as e:
                raise RuntimeError(f"manifest json parse error at line {i}: {e}")
            if not isinstance(obj, dict):
                raise RuntimeError(f"manifest line {i}: expected object, got {type(obj).__name__}")
            yield i, obj


def _get_str(rec: Dict[str, Any], key: str) -> str:
    v = rec.get(key)
    if not isinstance(v, str) or not v.strip():
        return ""
    return v.strip()


def _detect_type(rec: Dict[str, Any]) -> str:
    t = _get_str(rec, "input_type").lower()
    if t in ("image", "video"):
        return t

    p = _get_str(rec, "sr_output_path").lower()
    if p.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")):
        return "image"
    if p.endswith((".mp4", ".mkv", ".mov", ".avi", ".webm", ".mpg", ".mpeg")):
        return "video"
    return ""


def ensure_parent(p: Path) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


# =============================================================================
# Image/video shape helpers
# =============================================================================

def read_bgr_u8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"failed to read image: {path}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise RuntimeError(f"unexpected image shape for {path}: {img.shape}")
    return img


def center_crop_to_min(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    h = min(int(ha), int(hb))
    w = min(int(wa), int(wb))
    if h <= 0 or w <= 0:
        raise ValueError("empty crop")

    def crop(x: np.ndarray, hh: int, ww: int) -> np.ndarray:
        H, W = x.shape[:2]
        y0 = max(0, (int(H) - int(hh)) // 2)
        x0 = max(0, (int(W) - int(ww)) // 2)
        return x[y0:y0 + hh, x0:x0 + ww, :]

    return crop(a, h, w), crop(b, h, w)


def match_pair_np(sr: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if sr.ndim != 3 or gt.ndim != 3:
        raise ValueError(f"expected HxWxC arrays, got sr={sr.shape}, gt={gt.shape}")

    if VMAF_SHAPE_POLICY == "strict":
        if sr.shape[:2] != gt.shape[:2]:
            raise RuntimeError(f"shape mismatch (strict): sr={sr.shape} gt={gt.shape}")
        meta = {
            "policy": "strict",
            "sr_shape": list(map(int, sr.shape)),
            "gt_shape": list(map(int, gt.shape)),
            "used_shape": list(map(int, sr.shape)),
        }
        return sr, gt, meta

    sr_shape = list(map(int, sr.shape))
    gt_shape = list(map(int, gt.shape))
    sr2, gt2 = center_crop_to_min(sr, gt)
    meta = {
        "policy": "center_crop_to_min",
        "sr_shape": sr_shape,
        "gt_shape": gt_shape,
        "used_shape": list(map(int, sr2.shape)),
    }
    return sr2, gt2, meta


# =============================================================================
# Raw YUV writer for libvmaf CLI
# =============================================================================

def assert_supported_writer_format() -> None:
    if VMAF_PIXEL_FORMAT != "444" or int(VMAF_BITDEPTH) != 8:
        raise RuntimeError(
            "This adapter currently writes only raw yuv444p 8-bit streams. "
            f"Got VMAF_PIXEL_FORMAT={VMAF_PIXEL_FORMAT!r}, VMAF_BITDEPTH={VMAF_BITDEPTH!r}."
        )


def write_bgr_as_yuv444p8_frame(fp, bgr: np.ndarray) -> None:
    """
    Write one BGR uint8 frame as planar YUV444p 8-bit.

    Plane order:
      Y plane HxW
      U plane HxW
      V plane HxW
    """
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expected uint8 BGR HxWx3, got {bgr.dtype} {bgr.shape}")

    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)

    y = np.ascontiguousarray(yuv[:, :, 0])
    u = np.ascontiguousarray(yuv[:, :, 1])
    v = np.ascontiguousarray(yuv[:, :, 2])

    fp.write(y.tobytes())
    fp.write(u.tobytes())
    fp.write(v.tobytes())


# =============================================================================
# libvmaf invocation / parsing
# =============================================================================

def run_vmaf_cli(
    *,
    ref_yuv: Path,
    dis_yuv: Path,
    width: int,
    height: int,
    out_json: Path,
) -> Dict[str, Any]:
    exe = VMAF_EXECUTABLE

    if os.path.sep not in exe and shutil.which(exe) is None:
        raise RuntimeError(f"VMAF executable not found in PATH: {exe!r}")

    cmd = [
        exe,
        "--reference", str(ref_yuv),
        "--distorted", str(dis_yuv),
        "--width", str(int(width)),
        "--height", str(int(height)),
        "--pixel_format", str(VMAF_PIXEL_FORMAT),
        "--bitdepth", str(int(VMAF_BITDEPTH)),
        "--output", str(out_json),
        "--json",
        "--threads", str(int(VMAF_THREADS)),
    ]

    if VMAF_MODEL_SPEC:
        cmd += ["--model", str(VMAF_MODEL_SPEC)]

    for feature in VMAF_EXTRA_FEATURES:
        cmd += ["--feature", str(feature)]

    timeout = None if VMAF_TIMEOUT_SEC <= 0 else float(VMAF_TIMEOUT_SEC)

    cp = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )

    if cp.returncode != 0:
        raise RuntimeError(
            "vmaf command failed\n"
            f"cmd: {' '.join(cmd)}\n"
            f"rc: {cp.returncode}\n"
            f"stdout:\n{cp.stdout}\n"
            f"stderr:\n{cp.stderr}\n"
        )

    if not out_json.exists():
        raise RuntimeError(f"vmaf did not create output json: {out_json}")

    try:
        return json.loads(out_json.read_text(encoding="utf-8"))
    except Exception as e:
        raise RuntimeError(f"failed to parse vmaf json {out_json}: {e}") from e


def _num_or_none(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except Exception:
        return None
    if not math.isfinite(x):
        return None
    return float(x)


def _flatten_frame_metrics(frame_obj: Dict[str, Any]) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    nested = frame_obj.get("metrics")
    if isinstance(nested, dict):
        for k, v in nested.items():
            fv = _num_or_none(v)
            if fv is not None:
                metrics[str(k)] = float(fv)

    for k, v in frame_obj.items():
        if k in ("metrics", "frameNum", "frame_num", "frame"):
            continue
        fv = _num_or_none(v)
        if fv is not None:
            metrics[str(k)] = float(fv)

    return metrics


def _find_vmaf_score(metrics: Dict[str, float]) -> Tuple[str, float]:
    if VMAF_SCORE_KEY and VMAF_SCORE_KEY in metrics:
        return VMAF_SCORE_KEY, float(metrics[VMAF_SCORE_KEY])

    # Common libvmaf JSON key.
    for key in ("vmaf", "VMAF", "VMAF_score", "vmaf_score"):
        if key in metrics:
            return key, float(metrics[key])

    # Bootstrap or custom model names.
    for k, v in metrics.items():
        lk = k.lower()
        if lk in ("vmaf", "vmaf_score"):
            return k, float(v)

    for k, v in metrics.items():
        lk = k.lower()
        if "vmaf" in lk and ("score" in lk or lk.endswith("vmaf")):
            return k, float(v)

    raise RuntimeError(
        "could not find VMAF score in frame metrics. "
        f"Set VMAF_SCORE_KEY explicitly. Available keys: {sorted(metrics.keys())}"
    )


def parse_vmaf_frames(vmaf_json: Dict[str, Any]) -> list[Dict[str, Any]]:
    frames = vmaf_json.get("frames")
    if not isinstance(frames, list):
        raise RuntimeError("vmaf json has no list field 'frames'")

    out: list[Dict[str, Any]] = []

    for i, fr in enumerate(frames):
        if not isinstance(fr, dict):
            continue

        metrics = _flatten_frame_metrics(fr)
        score_key, score = _find_vmaf_score(metrics)

        frame_num_raw = fr.get("frameNum", fr.get("frame_num", i))
        try:
            frame_num = int(frame_num_raw)
        except Exception:
            frame_num = int(i)

        out.append(
            {
                "vmaf_frame_num": int(frame_num),
                "score_key": str(score_key),
                "score": float(score),
                "metrics": metrics,
            }
        )

    if not out:
        raise RuntimeError("vmaf json contains zero parsed frames")

    return out


def vmaf_score_to_badness(score: float) -> float:
    s = _finite_float(score, 0.0)
    s = float(np.clip(s, 0.0, 100.0))
    return float(1.0 - s / 100.0)


def summarize_quality_scores(scores: list[float]) -> Dict[str, float]:
    if not scores:
        return {
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p01": 0.0,
            "p05": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "std": 0.0,
        }

    a = np.asarray(scores, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "min": float(a.min()),
        "max": float(a.max()),
        "p01": float(np.percentile(a, 1.0)),
        "p05": float(np.percentile(a, 5.0)),
        "p50": float(np.percentile(a, 50.0)),
        "p95": float(np.percentile(a, 95.0)),
        "p99": float(np.percentile(a, 99.0)),
        "std": float(a.std(ddof=0)),
    }


def transpose_vmaf_metrics(parsed_frames: list[Dict[str, Any]]) -> Dict[str, list]:
    keys = set()
    for fr in parsed_frames:
        metrics = fr.get("metrics", {})
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                if _num_or_none(v) is not None:
                    keys.add(str(k))

    out: Dict[str, list] = {}
    for k in sorted(keys):
        vals = []
        for fr in parsed_frames:
            metrics = fr.get("metrics", {})
            v = metrics.get(k) if isinstance(metrics, dict) else None
            fv = _num_or_none(v)
            vals.append(None if fv is None else float(fv))
        out[k] = vals

    return out


def add_vmaf_scores_to_acc(
    *,
    parsed_frames: list[Dict[str, Any]],
    crop_h: int,
    crop_w: int,
    acc: FrameScoreAccumulator,
) -> Tuple[list[float], list[float]]:
    vmaf_scores: list[float] = []
    badness_values: list[float] = []

    for fr in parsed_frames:
        score = _finite_float(fr["score"], 0.0)
        badness = vmaf_score_to_badness(score)

        vmaf_scores.append(float(score))
        badness_values.append(float(badness))

        # VMAF is scalar per frame. Represent as constant map over evaluated crop.
        acc.add_constant(float(badness), h=int(crop_h), w=int(crop_w))

    return vmaf_scores, badness_values


# =============================================================================
# Compute image/video
# =============================================================================

def compute_one_image(
    *,
    input_hash: str,
    rel_path: str,
    sr_path: Path,
    gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    assert_supported_writer_format()

    sr = read_bgr_u8(sr_path)
    gt = read_bgr_u8(gt_path)

    sr2, gt2, shape_meta = match_pair_np(sr, gt)

    H, W = sr2.shape[:2]
    x0, y0, x1, y1 = v6_spatial_bbox(H, W)

    sr_c = sr2[y0:y1, x0:x1, :]
    gt_c = gt2[y0:y1, x0:x1, :]

    crop_h = int(y1 - y0)
    crop_w = int(x1 - x0)

    with tempfile.TemporaryDirectory(prefix="vmaf_metric_") as td_s:
        td = Path(td_s)
        ref_yuv = td / "ref.yuv"
        dis_yuv = td / "dis.yuv"
        log_json = td / "vmaf.json"

        with ref_yuv.open("wb") as f_ref, dis_yuv.open("wb") as f_dis:
            # VMAF reference is GT, distorted is SR.
            write_bgr_as_yuv444p8_frame(f_ref, gt_c)
            write_bgr_as_yuv444p8_frame(f_dis, sr_c)

        vmaf_json = run_vmaf_cli(
            ref_yuv=ref_yuv,
            dis_yuv=dis_yuv,
            width=crop_w,
            height=crop_h,
            out_json=log_json,
        )

    parsed_frames = parse_vmaf_frames(vmaf_json)
    if len(parsed_frames) != 1:
        raise RuntimeError(f"image vmaf returned {len(parsed_frames)} frames, expected 1")

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)
    vmaf_scores, badness_values = add_vmaf_scores_to_acc(
        parsed_frames=parsed_frames,
        crop_h=crop_h,
        crop_w=crop_w,
        acc=acc,
    )

    crop = {
        "spatial_frac": float(V6_SPATIAL_FRAC),
        "temporal_sec": 0.0,
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
        "t_start_sec": 0.0,
        "t_end_sec": 0.0,
        "crop_w": int(crop_w),
        "crop_h": int(crop_h),
        "n_frames": 1,
        "fps": 0.0,
        "full_w": int(W),
        "full_h": int(H),
    }

    metrics_obj = build_scores_json(
        metric_name=METRIC_NAME,
        metric_mode=METRIC_MODE,
        input_type="image",
        input_hash=input_hash,
        rel_path=rel_path,
        sr_path=sr_path,
        gt_path=gt_path,
        crop=crop,
        acc=acc,
        extra={
            "shape_policy_meta": shape_meta,
            "vmaf_config": {
                "executable": str(VMAF_EXECUTABLE),
                "model_spec": str(VMAF_MODEL_SPEC),
                "score_key": str(parsed_frames[0]["score_key"]),
                "threads": int(VMAF_THREADS),
                "pixel_format": str(VMAF_PIXEL_FORMAT),
                "bitdepth": int(VMAF_BITDEPTH),
                "extra_features": list(VMAF_EXTRA_FEATURES),
                "badness_formula": "1 - clip(vmaf_score, 0, 100) / 100",
                "standard_vmaf_note": (
                    "For image input, VMAF is run as a one-frame video. "
                    "Motion-related features are therefore single-frame behavior."
                ),
            },
            "vmaf_quality_scalars": summarize_quality_scores(vmaf_scores),
            "vmaf_per_frame": {
                "source_frame_indices": [0],
                "vmaf_frame_nums": [int(x["vmaf_frame_num"]) for x in parsed_frames],
                "vmaf_score": [float(x) for x in vmaf_scores],
                "vmaf_badness": [float(x) for x in badness_values],
                "features": transpose_vmaf_metrics(parsed_frames),
            },
            "hist_range": list(HIST_RANGE),
        },
    )

    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj


def compute_one_video(
    *,
    input_hash: str,
    rel_path: str,
    sr_path: Path,
    gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    assert_supported_writer_format()

    cap_sr = cv2.VideoCapture(str(sr_path))
    cap_gt = cv2.VideoCapture(str(gt_path))

    if not cap_sr.isOpened():
        raise RuntimeError(f"failed to open SR video: {sr_path}")
    if not cap_gt.isOpened():
        raise RuntimeError(f"failed to open GT video: {gt_path}")

    fps_in = float(cap_sr.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = float(cap_gt.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = 25.0

    shape_meta_first: Optional[Dict[str, Any]] = None
    bbox: Optional[Tuple[int, int, int, int, int, int]] = None

    frame_idx = 0
    compared = 0
    frame_indices: list[int] = []

    with tempfile.TemporaryDirectory(prefix="vmaf_metric_") as td_s:
        td = Path(td_s)
        ref_yuv = td / "ref.yuv"
        dis_yuv = td / "dis.yuv"
        log_json = td / "vmaf.json"

        try:
            with ref_yuv.open("wb") as f_ref, dis_yuv.open("wb") as f_dis:
                while True:
                    ok1, fr_sr = cap_sr.read()
                    ok2, fr_gt = cap_gt.read()

                    if not ok1 or fr_sr is None or not ok2 or fr_gt is None:
                        break

                    if (frame_idx % int(VMAF_FRAME_STRIDE)) != 0:
                        frame_idx += 1
                        continue

                    sr2, gt2, shape_meta = match_pair_np(fr_sr, fr_gt)

                    H, W = sr2.shape[:2]

                    if shape_meta_first is None:
                        shape_meta_first = dict(shape_meta)
                        x0, y0, x1, y1 = v6_spatial_bbox(H, W)
                        bbox = (x0, y0, x1, y1, H, W)
                    else:
                        assert bbox is not None
                        _x0, _y0, _x1, _y1, first_H, first_W = bbox
                        if int(H) != int(first_H) or int(W) != int(first_W):
                            raise RuntimeError(
                                "video frame used shape changed across frames: "
                                f"first={first_W}x{first_H}, current={W}x{H}"
                            )

                    assert bbox is not None
                    x0, y0, x1, y1, _fH, _fW = bbox

                    sr_c = sr2[y0:y1, x0:x1, :]
                    gt_c = gt2[y0:y1, x0:x1, :]

                    # VMAF reference is GT, distorted is SR.
                    write_bgr_as_yuv444p8_frame(f_ref, gt_c)
                    write_bgr_as_yuv444p8_frame(f_dis, sr_c)

                    frame_indices.append(int(frame_idx))
                    compared += 1

                    frame_idx += 1

                    if VMAF_MAX_FRAMES and compared >= int(VMAF_MAX_FRAMES):
                        break

        finally:
            cap_sr.release()
            cap_gt.release()

        if compared <= 0:
            raise RuntimeError("no frames compared")

        assert bbox is not None
        x0, y0, x1, y1, fH, fW = bbox
        crop_w = int(x1 - x0)
        crop_h = int(y1 - y0)

        vmaf_json = run_vmaf_cli(
            ref_yuv=ref_yuv,
            dis_yuv=dis_yuv,
            width=crop_w,
            height=crop_h,
            out_json=log_json,
        )

    parsed_frames = parse_vmaf_frames(vmaf_json)

    if len(parsed_frames) != compared:
        raise RuntimeError(f"vmaf returned {len(parsed_frames)} frames, expected {compared}")

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)
    vmaf_scores, badness_values = add_vmaf_scores_to_acc(
        parsed_frames=parsed_frames,
        crop_h=int(y1 - y0),
        crop_w=int(x1 - x0),
        acc=acc,
    )

    compared_fps = float(fps_in) / float(VMAF_FRAME_STRIDE)
    t_end = float(frame_indices[-1] + 1) / float(fps_in) if frame_indices else 0.0

    crop = {
        "spatial_frac": float(V6_SPATIAL_FRAC),
        "temporal_sec": 0.0,
        "temporal_mode": "full_video",
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
        "t_start_sec": 0.0,
        "t_end_sec": float(t_end),
        "crop_w": int(x1 - x0),
        "crop_h": int(y1 - y0),
        "n_frames": int(acc.n_frames),
        "fps": float(compared_fps),
        "full_w": int(fW),
        "full_h": int(fH),
        "orig_fps": float(fps_in),
        "compared_fps": float(compared_fps),
        "frame_stride": int(VMAF_FRAME_STRIDE),
        "max_frames": int(VMAF_MAX_FRAMES),
    }

    metrics_obj = build_scores_json(
        metric_name=METRIC_NAME,
        metric_mode=METRIC_MODE,
        input_type="video",
        input_hash=input_hash,
        rel_path=rel_path,
        sr_path=sr_path,
        gt_path=gt_path,
        crop=crop,
        acc=acc,
        extra={
            "shape_policy_meta": shape_meta_first or {},
            "frame_indices": [int(x) for x in frame_indices],
            "vmaf_config": {
                "executable": str(VMAF_EXECUTABLE),
                "model_spec": str(VMAF_MODEL_SPEC),
                "score_key": str(parsed_frames[0]["score_key"]) if parsed_frames else str(VMAF_SCORE_KEY),
                "threads": int(VMAF_THREADS),
                "pixel_format": str(VMAF_PIXEL_FORMAT),
                "bitdepth": int(VMAF_BITDEPTH),
                "extra_features": list(VMAF_EXTRA_FEATURES),
                "badness_formula": "1 - clip(vmaf_score, 0, 100) / 100",
                "standard_vmaf_note": (
                    "VMAF is run once on the cropped sequence. Per-frame VMAF scores "
                    "are emitted by libvmaf. Motion features are temporal and may use "
                    "neighboring frames, which is canonical VMAF behavior."
                ),
            },
            "vmaf_quality_scalars": summarize_quality_scores(vmaf_scores),
            "vmaf_per_frame": {
                "source_frame_indices": [int(x) for x in frame_indices],
                "vmaf_frame_nums": [int(x["vmaf_frame_num"]) for x in parsed_frames],
                "vmaf_score": [float(x) for x in vmaf_scores],
                "vmaf_badness": [float(x) for x in badness_values],
                "features": transpose_vmaf_metrics(parsed_frames),
            },
            "hist_range": list(HIST_RANGE),
        },
    )

    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="batch", description="VMAF metric batch runner.")
    ap.add_argument("--manifest", required=True, type=str, help="Path to manifest JSONL.")
    ap.add_argument("--status-out", required=True, type=str, help="Path to status JSONL.")
    return ap


def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    status_out_path = Path(args.status_out)

    if not manifest_path.exists():
        eprint(f"[{METRIC_NAME}][error] manifest not found: {manifest_path}")
        return 2

    ensure_parent(status_out_path)

    eprint(
        f"[{METRIC_NAME}] start: "
        f"exe={VMAF_EXECUTABLE} "
        f"model_spec={VMAF_MODEL_SPEC!r} "
        f"score_key={VMAF_SCORE_KEY!r} "
        f"threads={VMAF_THREADS} "
        f"shape_policy={VMAF_SHAPE_POLICY} "
        f"frame_stride={VMAF_FRAME_STRIDE} "
        f"max_frames={VMAF_MAX_FRAMES} "
        f"v6_spatial_frac={V6_SPATIAL_FRAC} "
        f"v6_temporal_sec={V6_TEMPORAL_SEC} "
        f"pixel_format={VMAF_PIXEL_FORMAT} "
        f"bitdepth={VMAF_BITDEPTH} "
        f"extra_features={VMAF_EXTRA_FEATURES} "
        f"visual_output=disabled"
    )

    n_total = 0
    n_success = 0
    n_failed = 0

    def write_status(stf, ih: str, status: str, *, error: str = "") -> None:
        obj: Dict[str, Any] = {
            "input_hash": ih,
            "status": status,
            "has_visual": False,
        }
        if error:
            obj["error"] = str(error)
        stf.write(json.dumps(obj, ensure_ascii=False) + "\n")
        stf.flush()

    with status_out_path.open("w", encoding="utf-8") as stf:
        for line_no, rec in iter_jsonl(manifest_path):
            n_total += 1

            ih = _get_str(rec, "input_hash")
            rel = _get_str(rec, "rel_path")
            itype = _detect_type(rec)

            sr_path_s = _get_str(rec, "sr_output_path")
            gt_path_s = _get_str(rec, "gt_path")
            json_out_s = _get_str(rec, "metric_json_path")

            # metric_visual_path intentionally ignored.
            # vis_out_s = _get_str(rec, "metric_visual_path")

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue

            if itype not in ("image", "video"):
                write_status(stf, ih, "failed", error=f"line {line_no}: unknown input_type={itype!r}")
                n_failed += 1
                continue

            if not sr_path_s or not gt_path_s or not json_out_s:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields")
                n_failed += 1
                continue

            sr_path = Path(sr_path_s)
            gt_path = Path(gt_path_s)
            out_json = Path(json_out_s)

            try:
                if not sr_path.exists():
                    raise FileNotFoundError(f"SR output missing: {sr_path}")
                if not gt_path.exists():
                    raise FileNotFoundError(f"GT missing: {gt_path}")

                ensure_parent(out_json)

                if itype == "image":
                    compute_one_image(
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                    )
                else:
                    compute_one_video(
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                    )

                write_status(stf, ih, "success")
                n_success += 1

            except Exception as e:
                write_status(stf, ih, "failed", error=str(e))
                n_failed += 1

    eprint(f"[{METRIC_NAME}] done: total={n_total} success={n_success} failed={n_failed}")

    # Do not fail whole job because of per-item errors.
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))


if __name__ == "__main__":
    raise SystemExit(main())