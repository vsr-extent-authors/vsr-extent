#!/usr/bin/env python3
"""
tOF metric adapter for SR orchestrator.

Contract:
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record includes at least:
  - input_hash: str
  - input_type: "video"
  - rel_path: str
  - sr_output_path: str
  - gt_path: str
  - metric_json_path: str
  - metric_visual_path: str  # intentionally ignored, visual output disabled like current active v6 metrics

Metric:
  tOF = temporal Optical Flow error from TecoGAN metrics.py, adapted to the v6 scoring contract.

For each compared transition prev -> cur:
  1. Apply shape policy to SR/GT frames.
  2. Take center spatial crop 50% x 50%.
  3. Convert cropped frames to grayscale.
  4. Compute Farneback optical flow:
       flow_gt = OF(gt_prev_crop, gt_cur_crop)
       flow_sr = OF(sr_prev_crop, sr_cur_crop)
  5. Produce badness map:
       tof_map = sqrt((flow_gt_x - flow_sr_x)^2 + (flow_gt_y - flow_sr_y)^2)
  6. Compute per-frame map statistics over all pixels of this crop map.

Important:
  - tOF is temporal, so the first compared source frame has no tOF map.
  - A tOF map is assigned to the current frame index of the transition.
  - FRAME_STRIDE=1 means transitions 0->1, 1->2, 2->3, ...
  - FRAME_STRIDE=2 means transitions 0->2, 2->4, 4->6, ...
    because only kept frames participate in the metric.

Env knobs:
  - METRIC_NAME                       default "tof"
  - TOF_FRAME_STRIDE                  default 1
  - TOF_MAX_FRAMES                    default 0, unlimited number of tOF maps/transitions
  - TOF_SHAPE_POLICY                  "strict" | "center_crop", default "strict"
  - TOF_RANGE_MIN                     default 0.0, histogram range min
  - TOF_RANGE_MAX                     default 10.0, histogram range max

  Farneback params:
  - TOF_FARNEBACK_PYR_SCALE           default 0.5
  - TOF_FARNEBACK_LEVELS              default 3
  - TOF_FARNEBACK_WINSIZE             default 15
  - TOF_FARNEBACK_ITERATIONS          default 3
  - TOF_FARNEBACK_POLY_N              default 5
  - TOF_FARNEBACK_POLY_SIGMA          default 1.2
  - TOF_FARNEBACK_FLAGS               default 0

Outputs:
  - metrics.json at metric_json_path
  - status JSONL line with has_visual=false

Visual masks are intentionally disabled to match the current active versions of
the other seven batch.py files, where metric_visual_path is ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
    """
    Returns (x0, y0, x1, y1) for center-crop of size:
      round(frac*w) x round(frac*h)

    With frac=0.5 this is 50% width and 50% height, i.e. about 25% of area.
    """
    h = int(h)
    w = int(w)
    ch = max(1, int(round(float(frac) * h)))
    cw = max(1, int(round(float(frac) * w)))
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return x0, y0, x0 + cw, y0 + ch


def v6_temporal_bounds(
    n_total: int,
    fps: float,
    sec: float = V6_TEMPORAL_SEC,
) -> Tuple[int, int, float, float]:
    """
    Present for schema consistency with the other metrics, but intentionally not used.

    Current v6 metric scripts process the full video by default, with optional
    FRAME_STRIDE/MAX_FRAMES. They do not apply central 2s temporal cropping.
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


def crop_hw_np(arr: np.ndarray, *, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return arr[int(y0):int(y1), int(x0):int(x1), ...]


# =============================================================================
# Scores over v6 metric maps
# =============================================================================

SCORE_SCHEMA_VERSION = "1.0"
HIST_BINS_DEFAULT = 256
BBOX_MIN_AREA = 10


def apply_metric_mode(raw: np.ndarray, mode: str) -> np.ndarray:
    """
    Direction normalization so that higher = worse.

    For tOF raw map is already badness, so mode="badness".
    """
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
    Compute scalar summaries over a 2D badness map.
    """
    import math as _math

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

    k1 = max(1, int(_math.floor(0.01 * n)))
    k5 = max(1, int(_math.floor(0.05 * n)))
    k10 = max(1, int(_math.floor(0.10 * n)))

    frame_top1pct = _mean_topk(flat, k1)
    frame_top5pct = _mean_topk(flat, k5)
    frame_top10pct = _mean_topk(flat, k10)

    ssum = float(flat.sum())
    if ssum > 0.0 and n > 1:
        p = flat / ssum
        p_nz = p[p > 0.0]
        entropy = -float((p_nz * np.log(p_nz)).sum()) / float(_math.log(n)) if p_nz.size > 0 else 0.0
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

    def add(self, m: np.ndarray) -> Dict[str, float]:
        fs = compute_frame_scores(m)

        for k in self._KEYS:
            self._pf[k].append(fs[k])

        flat = m.astype(np.float64, copy=False).ravel()
        n_px = int(flat.size)

        n_under = int(np.sum(flat < self._lo))
        n_over = int(np.sum(flat > self._hi))

        h, _ = np.histogram(flat, bins=self._edges)
        h = h.astype(np.int64)

        self._n_px += n_px
        self._n_under += n_under
        self._n_over += n_over
        self._counts += h

        self._frame_hist_counts.append(h.copy())
        self._frame_hist_under.append(n_under)
        self._frame_hist_over.append(n_over)
        self._frame_hist_npx.append(n_px)

        return fs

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
            "bin_counts": [
                [int(v) for v in row.tolist()]
                for row in self._frame_hist_counts
            ],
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
# Env helpers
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


METRIC_NAME = _env_str("METRIC_NAME", "tof").strip() or "tof"

TOF_FRAME_STRIDE = max(1, _env_int("TOF_FRAME_STRIDE", 1))
TOF_MAX_FRAMES = max(0, _env_int("TOF_MAX_FRAMES", 0))

TOF_SHAPE_POLICY = _env_str("TOF_SHAPE_POLICY", "strict").strip().lower()
if TOF_SHAPE_POLICY not in ("strict", "center_crop"):
    TOF_SHAPE_POLICY = "strict"

TOF_RANGE_MIN = float(_env_float("TOF_RANGE_MIN", 0.0))
TOF_RANGE_MAX = float(_env_float("TOF_RANGE_MAX", 10.0))
if not (TOF_RANGE_MAX > TOF_RANGE_MIN):
    TOF_RANGE_MIN, TOF_RANGE_MAX = 0.0, 10.0

TOF_FB_PYR_SCALE = float(_env_float("TOF_FARNEBACK_PYR_SCALE", 0.5))
TOF_FB_LEVELS = max(1, _env_int("TOF_FARNEBACK_LEVELS", 3))
TOF_FB_WINSIZE = max(1, _env_int("TOF_FARNEBACK_WINSIZE", 15))
TOF_FB_ITERATIONS = max(1, _env_int("TOF_FARNEBACK_ITERATIONS", 3))
TOF_FB_POLY_N = max(1, _env_int("TOF_FARNEBACK_POLY_N", 5))
TOF_FB_POLY_SIGMA = float(_env_float("TOF_FARNEBACK_POLY_SIGMA", 1.2))
TOF_FB_FLAGS = int(_env_int("TOF_FARNEBACK_FLAGS", 0))

METRIC_MODE = "badness"
HIST_RANGE = (float(TOF_RANGE_MIN), float(TOF_RANGE_MAX))


# =============================================================================
# Logging / JSONL / FS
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
# Shape handling
# =============================================================================

def _center_crop_to_hw(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    H, W = arr.shape[:2]
    h2 = min(int(h), int(H))
    w2 = min(int(w), int(W))

    if h2 <= 0 or w2 <= 0:
        raise ValueError("empty crop")

    y0 = max(0, (H - h2) // 2)
    x0 = max(0, (W - w2) // 2)

    return arr[y0:y0 + h2, x0:x0 + w2, ...]


def center_crop_to_min(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]

    h = min(int(ha), int(hb))
    w = min(int(wa), int(wb))

    if h <= 0 or w <= 0:
        raise ValueError("empty crop")

    return _center_crop_to_hw(a, h, w), _center_crop_to_hw(b, h, w)


def match_pair_bgr(
    sr: np.ndarray,
    gt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    sr/gt are BGR frames, usually uint8 HxWx3.
    """
    if sr is None or gt is None:
        raise ValueError("sr/gt frame is None")

    if sr.ndim != 3 or gt.ndim != 3:
        raise ValueError(f"expected color frames HxWxC, got sr={sr.shape} gt={gt.shape}")

    if TOF_SHAPE_POLICY == "strict":
        if sr.shape != gt.shape:
            raise RuntimeError(f"shape mismatch (strict): sr={sr.shape} gt={gt.shape}")

        meta = {
            "policy": "strict",
            "sr_shape": list(map(int, sr.shape)),
            "gt_shape": list(map(int, gt.shape)),
            "used_shape": list(map(int, sr.shape)),
        }
        return sr, gt, meta

    sr2, gt2 = center_crop_to_min(sr, gt)

    meta2 = {
        "policy": "center_crop_to_min",
        "sr_shape": list(map(int, sr.shape)),
        "gt_shape": list(map(int, gt.shape)),
        "used_shape": list(map(int, sr2.shape)),
    }
    return sr2, gt2, meta2


# =============================================================================
# tOF core
# =============================================================================

def bgr_or_gray_to_gray_u8(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("image is None")

    if img.ndim == 2:
        g = img
    elif img.ndim == 3 and img.shape[2] >= 3:
        g = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"unsupported image shape for grayscale conversion: {img.shape}")

    if g.dtype == np.uint8:
        return g

    return np.clip(g, 0, 255).astype(np.uint8)


def calc_farneback(prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """
    Returns optical flow HxWx2 in pixel units.
    """
    if prev_gray.ndim != 2 or cur_gray.ndim != 2:
        raise ValueError(f"expected 2D gray frames, got {prev_gray.shape}, {cur_gray.shape}")

    if prev_gray.shape != cur_gray.shape:
        raise ValueError(f"gray shape mismatch: prev={prev_gray.shape} cur={cur_gray.shape}")

    h, w = prev_gray.shape[:2]
    if h < 2 or w < 2:
        raise RuntimeError(f"crop too small for optical flow: {w}x{h}")

    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        cur_gray,
        None,
        float(TOF_FB_PYR_SCALE),
        int(TOF_FB_LEVELS),
        int(TOF_FB_WINSIZE),
        int(TOF_FB_ITERATIONS),
        int(TOF_FB_POLY_N),
        float(TOF_FB_POLY_SIGMA),
        int(TOF_FB_FLAGS),
    )


def compute_tof_map(
    *,
    prev_sr_gray: np.ndarray,
    cur_sr_gray: np.ndarray,
    prev_gt_gray: np.ndarray,
    cur_gt_gray: np.ndarray,
) -> np.ndarray:
    """
    Compute tOF badness map:
      sqrt((gt_u - sr_u)^2 + (gt_v - sr_v)^2)

    Returns float32 HxW, higher=worse.
    """
    flow_gt = calc_farneback(prev_gt_gray, cur_gt_gray).astype(np.float32)
    flow_sr = calc_farneback(prev_sr_gray, cur_sr_gray).astype(np.float32)

    if flow_gt.shape != flow_sr.shape:
        raise RuntimeError(f"flow shape mismatch: gt={flow_gt.shape} sr={flow_sr.shape}")

    d = flow_gt - flow_sr
    m = np.sqrt(np.sum(d * d, axis=2)).astype(np.float32)
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    m = np.maximum(m, 0.0).astype(np.float32, copy=False)

    return m


# =============================================================================
# Compute video
# =============================================================================

def compute_one_video(
    *,
    input_hash: str,
    rel_path: str,
    sr_path: Path,
    gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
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

    n_total_sr = int(cap_sr.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n_total_gt = int(cap_gt.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)

    shape_meta_first: Optional[Dict[str, Any]] = None
    bbox: Optional[Tuple[int, int, int, int, int, int]] = None

    frame_idx = 0
    decoded_source_frames = 0
    kept_source_frames = 0

    kept_frame_indices: list[int] = []
    transition_indices: list[list[int]] = []

    prev_sr_gray: Optional[np.ndarray] = None
    prev_gt_gray: Optional[np.ndarray] = None
    prev_idx: Optional[int] = None

    try:
        while True:
            ok1, fr_sr = cap_sr.read()
            ok2, fr_gt = cap_gt.read()

            if not ok1 or fr_sr is None or not ok2 or fr_gt is None:
                break

            cur_idx = int(frame_idx)
            frame_idx += 1
            decoded_source_frames += 1

            if (cur_idx % int(TOF_FRAME_STRIDE)) != 0:
                continue

            sr2, gt2, shape_meta = match_pair_bgr(fr_sr, fr_gt)

            if shape_meta_first is None:
                shape_meta_first = dict(shape_meta)

                H, W = sr2.shape[:2]
                x0, y0, x1, y1 = v6_spatial_bbox(H, W)
                bbox = (int(x0), int(y0), int(x1), int(y1), int(H), int(W))

            assert bbox is not None
            x0, y0, x1, y1, full_h, full_w = bbox

            sr_c = crop_hw_np(sr2, x0=x0, y0=y0, x1=x1, y1=y1)
            gt_c = crop_hw_np(gt2, x0=x0, y0=y0, x1=x1, y1=y1)

            crop_h = int(y1 - y0)
            crop_w = int(x1 - x0)

            if sr_c.shape[0] != crop_h or sr_c.shape[1] != crop_w:
                raise RuntimeError(
                    f"current SR crop shape changed: got {sr_c.shape[:2]}, expected {(crop_h, crop_w)}"
                )

            if gt_c.shape[0] != crop_h or gt_c.shape[1] != crop_w:
                raise RuntimeError(
                    f"current GT crop shape changed: got {gt_c.shape[:2]}, expected {(crop_h, crop_w)}"
                )

            cur_sr_gray = bgr_or_gray_to_gray_u8(sr_c)
            cur_gt_gray = bgr_or_gray_to_gray_u8(gt_c)

            kept_frame_indices.append(cur_idx)
            kept_source_frames += 1

            if prev_sr_gray is not None and prev_gt_gray is not None and prev_idx is not None:
                raw = compute_tof_map(
                    prev_sr_gray=prev_sr_gray,
                    cur_sr_gray=cur_sr_gray,
                    prev_gt_gray=prev_gt_gray,
                    cur_gt_gray=cur_gt_gray,
                )

                m = apply_metric_mode(raw, METRIC_MODE)
                acc.add(m)

                transition_indices.append([int(prev_idx), int(cur_idx)])

                if TOF_MAX_FRAMES and acc.n_frames >= int(TOF_MAX_FRAMES):
                    break

            prev_sr_gray = cur_sr_gray
            prev_gt_gray = cur_gt_gray
            prev_idx = cur_idx

    finally:
        cap_sr.release()
        cap_gt.release()

    if kept_source_frames <= 1 or acc.n_frames <= 0:
        raise RuntimeError(
            "not enough compared frames for tOF: need at least 2 kept video frames "
            f"(kept_source_frames={kept_source_frames}, frame_stride={TOF_FRAME_STRIDE})"
        )

    assert bbox is not None
    x0, y0, x1, y1, full_h, full_w = bbox

    compared_fps = float(fps_in) / float(TOF_FRAME_STRIDE)

    first_transition_start = int(transition_indices[0][0]) if transition_indices else 0
    last_transition_end = int(transition_indices[-1][1]) if transition_indices else 0

    t_start = float(first_transition_start) / float(fps_in) if fps_in > 0 else 0.0
    t_end = float(last_transition_end + 1) / float(fps_in) if fps_in > 0 else 0.0

    crop = {
        "spatial_frac": float(V6_SPATIAL_FRAC),
        "temporal_sec": 0.0,
        "temporal_mode": "full_video_transitions",
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
        "t_start_sec": float(t_start),
        "t_end_sec": float(t_end),
        "crop_w": int(x1 - x0),
        "crop_h": int(y1 - y0),
        "n_frames": int(acc.n_frames),
        "fps": float(compared_fps),
        "full_w": int(full_w),
        "full_h": int(full_h),
        "orig_fps": float(fps_in),
        "compared_fps": float(compared_fps),
        "frame_stride": int(TOF_FRAME_STRIDE),
        "max_frames": int(TOF_MAX_FRAMES),
        "n_source_frames_kept": int(kept_source_frames),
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
            "frame_indices": [int(pair[1]) for pair in transition_indices],
            "transition_frame_indices": [
                [int(pair[0]), int(pair[1])] for pair in transition_indices
            ],
            "kept_source_frame_indices": [int(x) for x in kept_frame_indices],
            "source_video": {
                "decoded_source_frames": int(decoded_source_frames),
                "reported_frame_count_sr": int(n_total_sr),
                "reported_frame_count_gt": int(n_total_gt),
            },
            "tof": {
                "definition": "sqrt((flow_gt_x-flow_sr_x)^2 + (flow_gt_y-flow_sr_y)^2)",
                "flow_units": "pixels per compared-frame step",
                "assigned_to": "current frame of each transition",
                "crop_before_flow": True,
                "grayscale_before_flow": True,
                "farneback": {
                    "pyr_scale": float(TOF_FB_PYR_SCALE),
                    "levels": int(TOF_FB_LEVELS),
                    "winsize": int(TOF_FB_WINSIZE),
                    "iterations": int(TOF_FB_ITERATIONS),
                    "poly_n": int(TOF_FB_POLY_N),
                    "poly_sigma": float(TOF_FB_POLY_SIGMA),
                    "flags": int(TOF_FB_FLAGS),
                },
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
    ap = argparse.ArgumentParser(
        prog="batch",
        description="tOF metric batch runner for SR orchestrator.",
    )
    ap.add_argument("--manifest", required=True, type=str, help="Path to manifest JSONL inside container.")
    ap.add_argument("--status-out", required=True, type=str, help="Path to status JSONL inside container.")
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
        f"shape_policy={TOF_SHAPE_POLICY} "
        f"frame_stride={TOF_FRAME_STRIDE} "
        f"max_frames={TOF_MAX_FRAMES} "
        f"v6_spatial_frac={V6_SPATIAL_FRAC} "
        f"v6_temporal_sec={V6_TEMPORAL_SEC} "
        f"temporal_mode=full_video_transitions "
        f"hist_range=[{TOF_RANGE_MIN},{TOF_RANGE_MAX}] "
        f"farneback=("
        f"pyr_scale={TOF_FB_PYR_SCALE}, "
        f"levels={TOF_FB_LEVELS}, "
        f"winsize={TOF_FB_WINSIZE}, "
        f"iterations={TOF_FB_ITERATIONS}, "
        f"poly_n={TOF_FB_POLY_N}, "
        f"poly_sigma={TOF_FB_POLY_SIGMA}, "
        f"flags={TOF_FB_FLAGS}"
        f") "
        f"visual_output=disabled"
    )

    n_total = 0
    n_success = 0
    n_failed = 0
    n_skipped = 0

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

            # metric_visual_path intentionally ignored, like current active v6 metrics.
            # _ = _get_str(rec, "metric_visual_path")

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue

            if itype == "image":
                write_status(stf, ih, "skipped", error="tOF is video-only")
                n_skipped += 1
                continue

            if itype != "video":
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

    eprint(
        f"[{METRIC_NAME}] done: "
        f"total={n_total} success={n_success} skipped={n_skipped} failed={n_failed}"
    )

    # Do not fail the whole job because of per-item errors.
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))


if __name__ == "__main__":
    raise SystemExit(main())