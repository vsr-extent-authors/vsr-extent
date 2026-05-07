#!/usr/bin/env python3
"""
LDL metric for SR Orchestrator (image + video), aligned with the other metrics.

Contract:
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record (one JSON per line) from orchestrator includes at least:
  - input_hash: str
  - input_type: "image" | "video"
  - rel_path: str
  - input_path: str          (LR input inside container; used for bicubic baseline)
  - sr_output_path: str      (SR output inside container)
  - gt_path: str             (GT inside container; required for this metric)
  - metric_json_path: str    (output: metrics.json)
  - metric_visual_path: str  (output: mask.png OR mask.mp4)

Outputs:
  - metrics.json at metric_json_path
  - image:
      * mask.png (16-bit PNG, RAW fixed-range DataMaskV1) if LDL_WRITE_VISUAL=1
      * heatmap.npy.gz (optional exact raw float32 heatmap) if LDL_WRITE_RAW_NPY=1
  - video:
      * mask.mp4 (lossless DataMaskV1, fixed-range RAW map) if LDL_WRITE_VISUAL=1
      * frames.jsonl next to metrics.json
      * optional small per-frame series:
          - heatmap_mean.npy.gz
          - heatmap_max.npy.gz
        if LDL_WRITE_RAW_NPY=1

Algorithm (same core LDL logic as before):
  residual_rf = sum_c |GT - RF|
  residual_sr = sum_c |GT - SR|

  patch_level_weight = var(residual_sr, unbiased) ** (1/5)
  pixel_level_weight = local_var(residual_sr, ksize, reflect padding, unbiased)

  heatmap = patch_level_weight * pixel_level_weight
  heatmap[residual_sr < residual_rf] = 0

IMPORTANT CHANGE vs old LDL:
  - No preview-percentile scaling for mask.mp4 anymore.
  - mask.png / mask.mp4 now store RAW heatmap clipped to a FIXED range:
      [LDL_RANGE_MIN .. LDL_RANGE_MAX]
    just like the other metrics in this repo.

Env knobs:
  LDL_KSIZE            : local variance kernel size (default 7)
  LDL_SHAPE_POLICY     : "strict" | "center_crop" (default strict)

  LDL_RANGE_MIN        : fixed raw storage range minimum (default 0.0)
  LDL_RANGE_MAX        : fixed raw storage range maximum (default 1.0)

  LDL_WRITE_VISUAL     : 1/0 (default 1)
  LDL_WRITE_RAW_NPY    : 1/0 (default 1)

  LDL_FRAME_STRIDE     : compare every Nth frame for video (default 1)
  LDL_MAX_FRAMES       : cap compared frames for video, 0=unlimited (default 0)

  LDL_FFMPEG_PRESET    : ffmpeg x264 preset for mask.mp4 (default ultrafast)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# =============================================================================
# v6 window: center-crop 50% x 50% spatial + center 2.0s temporal
# =============================================================================

V6_SPATIAL_FRAC = 0.5
V6_TEMPORAL_SEC = 2.0


def v6_spatial_bbox(h: int, w: int, frac: float = V6_SPATIAL_FRAC) -> Tuple[int, int, int, int]:
    """Returns (x0, y0, x1, y1) for center-crop of size (round(frac*w), round(frac*h))."""
    h = int(h); w = int(w)
    ch = max(1, int(round(float(frac) * h)))
    cw = max(1, int(round(float(frac) * w)))
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return x0, y0, x0 + cw, y0 + ch


def v6_temporal_bounds(
    n_total: int, fps: float, sec: float = V6_TEMPORAL_SEC
) -> Tuple[int, int, float, float]:
    """Returns (f_start, f_end_exclusive, t_start_sec, t_end_sec). If shorter than `sec`: whole clip."""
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


def crop_hw_t(t, *, x0: int, y0: int, x1: int, y1: int):
    return t[..., int(y0):int(y1), int(x0):int(x1)]


# =============================================================================
# Scores over v6 metric maps (per pseudocode)
# =============================================================================

SCORE_SCHEMA_VERSION = "1.0"
HIST_BINS_DEFAULT = 256
BBOX_MIN_AREA = 10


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
    import math as _math
    if m.ndim != 2:
        raise ValueError(f"expected 2D, got {m.shape}")
    H, W = int(m.shape[0]), int(m.shape[1])
    flat = m.reshape(-1).astype(np.float64, copy=False)
    n = int(flat.size)
    if n == 0:
        return {
            "frame_mean": 0.0, "frame_peak": 0.0,
            "frame_p90": 0.0, "frame_p99": 0.0,
            "frame_top1pct": 0.0, "frame_top5pct": 0.0, "frame_top10pct": 0.0,
            "frame_entropy": 0.0, "frame_support_area_frac": 0.0,
            "frame_bbox_valid": 0,
            "frame_bbox_cx_rel": -1.0, "frame_bbox_cy_rel": -1.0,
            "frame_bbox_area_frac": 0.0,
        }

    frame_mean = float(flat.mean())
    frame_peak = float(flat.max())
    frame_p90  = float(np.percentile(flat, 90.0))
    frame_p99  = float(np.percentile(flat, 99.0))

    k1  = max(1, int(_math.floor(0.01 * n)))
    k5  = max(1, int(_math.floor(0.05 * n)))
    k10 = max(1, int(_math.floor(0.10 * n)))
    frame_top1pct  = _mean_topk(flat, k1)
    frame_top5pct  = _mean_topk(flat, k5)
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
        cx_rel = -1.0; cy_rel = -1.0; bbox_area_frac = 0.0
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
        cx_rel = -1.0; cy_rel = -1.0; bbox_area_frac = 0.0

    return {
        "frame_mean": frame_mean, "frame_peak": frame_peak,
        "frame_p90": frame_p90, "frame_p99": frame_p99,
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
        "frame_mean", "frame_peak", "frame_p90", "frame_p99",
        "frame_top1pct", "frame_top5pct", "frame_top10pct",
        "frame_entropy", "frame_support_area_frac",
        "frame_bbox_valid", "frame_bbox_cx_rel", "frame_bbox_cy_rel",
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

        # exact per-frame histogram payload for later 2s reconstruction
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
        fm  = np.asarray(self._pf["frame_mean"],     dtype=np.float64)
        fp  = np.asarray(self._pf["frame_peak"],     dtype=np.float64)
        ft1 = np.asarray(self._pf["frame_top1pct"],  dtype=np.float64)
        ft5 = np.asarray(self._pf["frame_top5pct"],  dtype=np.float64)
        ft10= np.asarray(self._pf["frame_top10pct"], dtype=np.float64)

        if fm.size == 0:
            return {
                "mean": 0.0, "peak": 0.0,
                "p50_of_means": 0.0, "p90_of_means": 0.0, "p99_of_means": 0.0,
                "std_of_means": 0.0,
                "mean_of_top1pct": 0.0, "mean_of_top5pct": 0.0, "mean_of_top10pct": 0.0,
            }

        return {
            "mean": float(fm.mean()),
            "peak": float(fp.max()),
            "p50_of_means": float(np.percentile(fm, 50.0)),
            "p90_of_means": float(np.percentile(fm, 90.0)),
            "p99_of_means": float(np.percentile(fm, 99.0)),
            "std_of_means": float(fm.std(ddof=0)),
            "mean_of_top1pct":  float(ft1.mean()),
            "mean_of_top5pct":  float(ft5.mean()),
            "mean_of_top10pct": float(ft10.mean()),
        }

    def histogram(self) -> Dict[str, Any]:
        return {
            "bin_edges":  [float(x) for x in self._edges],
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
    metric_name: str, metric_mode: str, input_type: str,
    input_hash: str, rel_path: str,
    sr_path: Path, gt_path: Path,
    crop: Dict[str, Any],
    acc: "FrameScoreAccumulator",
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


# ----------------------------
# env helpers
# ----------------------------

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


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return bool(default)
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    return bool(default)


METRIC_NAME = _env_str("METRIC_NAME", "ldl").strip() or "ldl"

LDL_KSIZE = max(1, _env_int("LDL_KSIZE", 7))

LDL_SHAPE_POLICY = _env_str("LDL_SHAPE_POLICY", "strict").strip().lower()
if LDL_SHAPE_POLICY not in ("strict", "center_crop"):
    LDL_SHAPE_POLICY = "strict"

# Fixed RAW storage range (aligned with the other metrics)
LDL_RANGE_MIN = float(_env_float("LDL_RANGE_MIN", 0.0))
LDL_RANGE_MAX = float(_env_float("LDL_RANGE_MAX", 3.0))
if not (LDL_RANGE_MAX > LDL_RANGE_MIN):
    LDL_RANGE_MIN, LDL_RANGE_MAX = 0.0, 1.0

LDL_WRITE_VISUAL = bool(_env_bool("LDL_WRITE_VISUAL", True))
LDL_WRITE_RAW_NPY = bool(_env_bool("LDL_WRITE_RAW_NPY", True))

# video knobs
LDL_FRAME_STRIDE = max(1, _env_int("LDL_FRAME_STRIDE", 1))
LDL_MAX_FRAMES = _env_int("LDL_MAX_FRAMES", 0)  # 0 = unlimited
LDL_FFMPEG_PRESET = _env_str("LDL_FFMPEG_PRESET", "ultrafast").strip() or "ultrafast"


# ----------------------------
# logging
# ----------------------------

def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


# ----------------------------
# jsonl helpers
# ----------------------------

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
    # fallback by SR extension
    p = _get_str(rec, "sr_output_path").lower()
    if p.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")):
        return "image"
    if p.endswith((".mp4", ".mkv", ".mov", ".avi", ".webm", ".mpg", ".mpeg")):
        return "video"
    return ""


# ----------------------------
# atomic-ish writers
# ----------------------------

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


def atomic_write_png_u16(path: Path, u16: np.ndarray) -> None:
    """
    Write uint16 HxW PNG atomically using cv2.
    """
    path = Path(path)
    ensure_parent(path)
    if u16.dtype != np.uint16 or u16.ndim != 2:
        raise ValueError(f"expected uint16 HxW, got {u16.dtype} {u16.shape}")

    ok, buf = cv2.imencode(".png", u16)
    if not ok:
        raise RuntimeError("cv2.imencode(.png, uint16) failed")

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(path)


def atomic_write_npy_gz(path: Path, arr: np.ndarray) -> None:
    path = Path(path)
    ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    tmp.replace(path)


# ----------------------------
# basic image helpers
# ----------------------------

def _pil_bicubic_resample():
    try:
        return Image.Resampling.BICUBIC  # type: ignore[attr-defined]
    except Exception:
        return Image.BICUBIC


def read_rgb_f32(path: Path) -> np.ndarray:
    """
    Returns RGB float32 HxWx3 in [0..1].
    """
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8).astype(np.float32) / 255.0
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"unexpected RGB array shape: {arr.shape}")
    return arr


def resize_bicubic_pil_to(arr_rgb: np.ndarray, *, w: int, h: int) -> np.ndarray:
    """
    Bicubic resize using PIL.
    """
    a8 = np.clip(arr_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    img = Image.fromarray(a8, mode="RGB")
    img2 = img.resize((int(w), int(h)), resample=_pil_bicubic_resample())
    out = np.asarray(img2, dtype=np.uint8).astype(np.float32) / 255.0
    return out


def center_crop(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    H, W = int(arr.shape[0]), int(arr.shape[1])
    h2 = min(int(h), H)
    w2 = min(int(w), W)
    if h2 <= 0 or w2 <= 0:
        raise ValueError("empty crop")
    y0 = max(0, (H - h2) // 2)
    x0 = max(0, (W - w2) // 2)
    return arr[y0 : y0 + h2, x0 : x0 + w2, ...]


def match_triplet(
    sr: np.ndarray,
    gt: np.ndarray,
    rf: np.ndarray,
    *,
    policy: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Make (sr,gt,rf) shapes consistent.
    """
    if policy == "strict":
        if sr.shape != gt.shape:
            raise RuntimeError(f"shape mismatch (strict): sr={sr.shape} gt={gt.shape}")
        if rf.shape != gt.shape:
            raise RuntimeError(f"shape mismatch (strict): rf={rf.shape} gt={gt.shape}")
        meta = {
            "policy": "strict",
            "sr_shape": list(map(int, sr.shape)),
            "gt_shape": list(map(int, gt.shape)),
            "rf_shape": list(map(int, rf.shape)),
            "used_shape": list(map(int, gt.shape)),
        }
        return sr, gt, rf, meta

    h = min(int(sr.shape[0]), int(gt.shape[0]), int(rf.shape[0]))
    w = min(int(sr.shape[1]), int(gt.shape[1]), int(rf.shape[1]))
    sr2 = center_crop(sr, h, w)
    gt2 = center_crop(gt, h, w)
    rf2 = center_crop(rf, h, w)
    meta2 = {
        "policy": "center_crop_to_min",
        "sr_shape": list(map(int, sr.shape)),
        "gt_shape": list(map(int, gt.shape)),
        "rf_shape": list(map(int, rf.shape)),
        "used_shape": list(map(int, gt2.shape)),
    }
    return sr2, gt2, rf2, meta2


# ----------------------------
# LDL math
# ----------------------------

_BORDER = cv2.BORDER_REFLECT_101  # good match for reflect padding semantics


def local_var_unbiased_reflect(x: np.ndarray, ksize: int) -> np.ndarray:
    """
    Local unbiased variance over ksize x ksize window with reflect-like border.
    x: float32 HxW
    """
    if x.ndim != 2:
        raise ValueError("local_var expects 2D array")

    x = x.astype(np.float32, copy=False)

    mean = cv2.blur(x, (int(ksize), int(ksize)), borderType=_BORDER)
    mean2 = cv2.blur(x * x, (int(ksize), int(ksize)), borderType=_BORDER)

    var = mean2 - mean * mean
    var = np.maximum(var, 0.0)

    n = int(ksize) * int(ksize)
    if n > 1:
        var *= float(n) / float(n - 1)  # unbiased correction

    var = np.nan_to_num(var, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return var


def compute_ldl_heatmap(
    *,
    sr_rgb: np.ndarray,  # float32 [0..1], HxWx3
    gt_rgb: np.ndarray,  # float32 [0..1], HxWx3
    rf_rgb: np.ndarray,  # float32 [0..1], HxWx3
    ksize: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    residual_sr = np.abs(gt_rgb - sr_rgb).sum(axis=2).astype(np.float32)  # HxW
    residual_rf = np.abs(gt_rgb - rf_rgb).sum(axis=2).astype(np.float32)  # HxW

    if residual_sr.size <= 1:
        patch_var = 0.0
    else:
        patch_var = float(np.var(residual_sr, ddof=1))  # unbiased

    patch_level_weight = float((patch_var ** 0.2) if patch_var > 0.0 else 0.0)  # **(1/5)
    pixel_level_weight = local_var_unbiased_reflect(residual_sr, int(ksize))

    heatmap = (patch_level_weight * pixel_level_weight).astype(np.float32)

    better_mask = residual_sr < residual_rf
    heatmap[better_mask] = 0.0

    heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    heatmap = np.maximum(heatmap, 0.0)
    meta = {
        "patch_var_unbiased": float(patch_var),
        "patch_level_weight": float(patch_level_weight),
        "ksize": int(ksize),
        "border": "reflect_101",
        "zeroed_where_sr_better_than_bicubic_frac": float(np.mean(better_mask)) if better_mask.size else 0.0,
    }
    return heatmap, meta


def _pct(arr: np.ndarray, p: float) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, p))


def summarize_heatmap(hm: np.ndarray) -> Dict[str, Any]:
    x = np.nan_to_num(hm.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)

    nz = x[x > 0.0]
    zeros_frac = float(1.0 - (nz.size / x.size)) if x.size else 0.0

    return {
        "mean": float(x.mean()) if x.size else 0.0,
        "max": float(x.max()) if x.size else 0.0,
        "p50": _pct(x, 50.0),
        "p90": _pct(x, 90.0),
        "p99": _pct(x, 99.0),
        "p999": _pct(x, 99.9),
        "nonzero_mean": float(nz.mean()) if nz.size else 0.0,
        "nonzero_max": float(nz.max()) if nz.size else 0.0,
        "zeros_frac": zeros_frac,
    }


def clip_stats(hm: np.ndarray, *, rmin: float, rmax: float) -> Dict[str, float]:
    x = np.nan_to_num(hm.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return {"clip_lo_frac": 0.0, "clip_hi_frac": 0.0}
    return {
        "clip_lo_frac": float(np.mean(x < float(rmin))),
        "clip_hi_frac": float(np.mean(x > float(rmax))),
    }


# ----------------------------
# DataMaskV1 (raw fixed-range)
# ----------------------------

def quantize_raw_to_u16(
    heatmap: np.ndarray,
    *,
    rmin: float,
    rmax: float,
) -> np.ndarray:
    """
    Clip raw heatmap to [rmin..rmax] and quantize to uint16 [0..65535].
    """
    if heatmap.ndim != 2:
        raise ValueError("heatmap must be 2D")
    if not (float(rmax) > float(rmin)):
        raise ValueError("invalid range")

    x = np.clip(heatmap.astype(np.float64), float(rmin), float(rmax))
    x = (x - float(rmin)) / float(rmax - rmin)
    x = np.clip(x, 0.0, 1.0)
    return np.rint(x * 65535.0).astype(np.uint16)


def _which(cmd: str) -> Optional[str]:
    from shutil import which
    return which(cmd)


def ffmpeg_has_encoder(name: str) -> bool:
    if not _which("ffmpeg"):
        return False
    try:
        cp = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except Exception:
        return False
    out = (cp.stdout or "") + "\n" + (cp.stderr or "")
    return (name in out)


def _tmp_video_path(final_mp4: Path) -> Path:
    final_mp4 = Path(final_mp4)
    return final_mp4.with_name(final_mp4.stem + ".tmp" + final_mp4.suffix)


def _even_pad_hw(h: int, w: int) -> Tuple[int, int, int, int]:
    h2 = int(h)
    w2 = int(w)
    pad_b = 0
    pad_r = 0
    if h2 % 2 == 1:
        h2 += 1
        pad_b = 1
    if w2 % 2 == 1:
        w2 += 1
        pad_r = 1
    return h2, w2, pad_b, pad_r


def pad_u16_bottom_right(u16: np.ndarray, *, h2: int, w2: int) -> np.ndarray:
    h, w = u16.shape[:2]
    if h2 == h and w2 == w:
        return u16
    out = np.zeros((int(h2), int(w2)), dtype=np.uint16)
    out[:h, :w] = u16
    return out


def pack_u16_to_rgb24(u16: np.ndarray) -> np.ndarray:
    """
    Pack uint16 HxW into RGB uint8 HxWx3:
      R = low byte
      G = high byte
      B = 0
    """
    if u16.dtype != np.uint16 or u16.ndim != 2:
        raise ValueError("expected uint16 HxW")
    lo = (u16 & 0xFF).astype(np.uint8)
    hi = (u16 >> 8).astype(np.uint8)
    h, w = u16.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = lo
    rgb[:, :, 1] = hi
    rgb[:, :, 2] = 0
    return rgb


class FFmpegLosslessRGBWriter:
    """
    rawvideo rgb24 -> libx264rgb lossless -> mp4
    """
    def __init__(self, out_mp4: Path, *, w: int, h: int, fps: float, preset: str):
        out_mp4 = Path(out_mp4)
        ensure_parent(out_mp4)
        self.out_final = out_mp4
        self.out_tmp = _tmp_video_path(out_mp4)

        self.w = int(w)
        self.h = int(h)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.preset = str(preset or "ultrafast").strip() or "ultrafast"

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.w}x{self.h}",
            "-r", str(self.fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264rgb",
            "-crf", "0",
            "-preset", self.preset,
            "-pix_fmt", "rgb24",
            str(self.out_tmp),
        ]
        self._cmd = cmd
        self._p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if self._p.stdin is None:
            raise RuntimeError("ffmpeg stdin is None")

    def write(self, rgb_u8: np.ndarray) -> None:
        if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"expected uint8 RGB HxWx3, got {rgb_u8.dtype} {rgb_u8.shape}")
        if rgb_u8.shape[0] != self.h or rgb_u8.shape[1] != self.w:
            raise ValueError(f"frame shape mismatch: got {rgb_u8.shape}, expected ({self.h},{self.w},3)")
        assert self._p.stdin is not None
        self._p.stdin.write(rgb_u8.tobytes())

    def close(self) -> None:
        if self._p.stdin is not None:
            try:
                self._p.stdin.close()
            except Exception:
                pass
        rc = self._p.wait()
        if rc != 0:
            err = b""
            if self._p.stderr is not None:
                try:
                    err = self._p.stderr.read() or b""
                except Exception:
                    err = b""
            raise RuntimeError(f"ffmpeg failed rc={rc} cmd={self._cmd} stderr={err.decode('utf-8','replace')}")
        self.out_tmp.replace(self.out_final)

    def abort(self) -> None:
        try:
            if self._p.stdin is not None:
                self._p.stdin.close()
        except Exception:
            pass
        try:
            self._p.kill()
        except Exception:
            pass
        try:
            self._p.wait(timeout=1)
        except Exception:
            pass
        try:
            if self.out_tmp.exists():
                self.out_tmp.unlink()
        except Exception:
            pass


# ----------------------------
# Compute: IMAGE
# ----------------------------


# ----------------------------
# Compute: VIDEO
# ----------------------------

def _bgr_u8_to_rgb_f32(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("expected BGR HxWx3 frame")
    rgb = frame_bgr[:, :, ::-1].copy()
    return rgb.astype(np.float32) / 255.0


METRIC_MODE = "badness"
HIST_RANGE = (0.0, float(LDL_RANGE_MAX))


def compute_one_image(
    *, input_hash: str, rel_path: str,
    input_path: Path, sr_path: Path, gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    sr_rgb = read_rgb_f32(sr_path); gt_rgb = read_rgb_f32(gt_path)
    lr_rgb = read_rgb_f32(input_path)
    rf_rgb = resize_bicubic_pil_to(lr_rgb, w=int(gt_rgb.shape[1]), h=int(gt_rgb.shape[0]))
    sr2, gt2, rf2, shape_meta = match_triplet(sr_rgb, gt_rgb, rf_rgb, policy=LDL_SHAPE_POLICY)

    H, W = int(gt2.shape[0]), int(gt2.shape[1])
    x0, y0, x1, y1 = v6_spatial_bbox(H, W)
    sr_c = sr2[y0:y1, x0:x1, :]
    gt_c = gt2[y0:y1, x0:x1, :]
    rf_c = rf2[y0:y1, x0:x1, :]

    raw, algo_meta = compute_ldl_heatmap(sr_rgb=sr_c, gt_rgb=gt_c, rf_rgb=rf_c, ksize=LDL_KSIZE)
    m = apply_metric_mode(raw.astype(np.float32), METRIC_MODE)

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE); acc.add(m)
    crop = {
        "spatial_frac": float(V6_SPATIAL_FRAC), "temporal_sec": 0.0,
        "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
        "t_start_sec": 0.0, "t_end_sec": 0.0,
        "crop_w": int(x1 - x0), "crop_h": int(y1 - y0),
        "n_frames": 1, "fps": 0.0,
        "full_w": int(W), "full_h": int(H),
    }
    metrics_obj = build_scores_json(
        metric_name=METRIC_NAME, metric_mode=METRIC_MODE, input_type="image",
        input_hash=input_hash, rel_path=rel_path,
        sr_path=sr_path, gt_path=gt_path,
        crop=crop, acc=acc,
        extra={
            "shape_policy_meta": shape_meta, "algo": algo_meta,
            "params": {"ksize": int(LDL_KSIZE), "shape_policy": str(LDL_SHAPE_POLICY),
                       "baseline": "bicubic(input -> gt_size) via PIL"},
            "hist_range": list(HIST_RANGE),
        },
    )
    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj

def compute_one_video(
    *, input_hash: str, rel_path: str,
    input_path: Path, sr_path: Path, gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    cap_sr = cv2.VideoCapture(str(sr_path))
    cap_gt = cv2.VideoCapture(str(gt_path))
    cap_lr = cv2.VideoCapture(str(input_path))

    if not cap_sr.isOpened():
        raise RuntimeError(f"failed to open SR video: {sr_path}")
    if not cap_gt.isOpened():
        raise RuntimeError(f"failed to open GT video: {gt_path}")
    if not cap_lr.isOpened():
        raise RuntimeError(f"failed to open input(LR) video: {input_path}")

    fps_in = float(cap_sr.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = float(cap_gt.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = float(cap_lr.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = 25.0

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)
    shape_meta_first = None
    bbox = None

    frame_idx = 0
    compared = 0
    frame_indices: list[int] = []

    try:
        while True:
            ok1, fr_sr = cap_sr.read()
            ok2, fr_gt = cap_gt.read()
            ok3, fr_lr = cap_lr.read()
            if not ok1 or fr_sr is None or not ok2 or fr_gt is None or not ok3 or fr_lr is None:
                break

            if (frame_idx % int(LDL_FRAME_STRIDE)) != 0:
                frame_idx += 1
                continue

            sr_rgb = _bgr_u8_to_rgb_f32(fr_sr)
            gt_rgb = _bgr_u8_to_rgb_f32(fr_gt)
            lr_rgb = _bgr_u8_to_rgb_f32(fr_lr)

            rf_rgb = cv2.resize(
                lr_rgb,
                (int(gt_rgb.shape[1]), int(gt_rgb.shape[0])),
                interpolation=cv2.INTER_CUBIC,
            ).astype(np.float32)

            sr2, gt2, rf2, shape_meta = match_triplet(sr_rgb, gt_rgb, rf_rgb, policy=LDL_SHAPE_POLICY)

            if shape_meta_first is None:
                shape_meta_first = dict(shape_meta)
                H, W = int(gt2.shape[0]), int(gt2.shape[1])
                bbox = (*v6_spatial_bbox(H, W), H, W)

            x0, y0, x1, y1, fH, fW = bbox
            sr_c = sr2[y0:y1, x0:x1, :]
            gt_c = gt2[y0:y1, x0:x1, :]
            rf_c = rf2[y0:y1, x0:x1, :]

            raw, _algo = compute_ldl_heatmap(sr_rgb=sr_c, gt_rgb=gt_c, rf_rgb=rf_c, ksize=LDL_KSIZE)
            m = apply_metric_mode(raw.astype(np.float32), METRIC_MODE)
            acc.add(m)

            frame_indices.append(int(frame_idx))
            compared += 1

            if LDL_MAX_FRAMES and compared >= int(LDL_MAX_FRAMES):
                break

            frame_idx += 1

    finally:
        cap_sr.release()
        cap_gt.release()
        cap_lr.release()

    if compared <= 0:
        raise RuntimeError("no frames compared")

    x0, y0, x1, y1, fH, fW = bbox
    compared_fps = float(fps_in) / float(LDL_FRAME_STRIDE)
    t_end = float(frame_indices[-1] + 1) / float(fps_in) if frame_indices else 0.0

    crop = {
        "spatial_frac": float(V6_SPATIAL_FRAC),
        "temporal_sec": 0.0,
        "temporal_mode": "full_video",
        "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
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
        "frame_stride": int(LDL_FRAME_STRIDE),
        "max_frames": int(LDL_MAX_FRAMES),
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
            "params": {
                "ksize": int(LDL_KSIZE),
                "shape_policy": str(LDL_SHAPE_POLICY),
                "baseline": "bicubic(input -> gt_size) via cv2.INTER_CUBIC",
            },
            "hist_range": list(HIST_RANGE),
            "raw_range": [float(LDL_RANGE_MIN), float(LDL_RANGE_MAX)],
        },
    )
    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj

# ----------------------------
# CLI
# ----------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="batch", description="LDL metric batch runner (manifest JSONL).")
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
        f"ksize={LDL_KSIZE} "
        f"shape_policy={LDL_SHAPE_POLICY} "
        f"range=[{LDL_RANGE_MIN},{LDL_RANGE_MAX}] "
        f"write_visual={int(LDL_WRITE_VISUAL)} "
        f"write_raw_npy={int(LDL_WRITE_RAW_NPY)} "
        f"frame_stride={LDL_FRAME_STRIDE} "
        f"max_frames={LDL_MAX_FRAMES}"
    )

    n_total = n_success = n_failed = n_skipped = 0

    def write_status(stf, ih: str, status: str, *, has_visual: Optional[bool] = None, error: str = "") -> None:
        obj: Dict[str, Any] = {"input_hash": ih, "status": status}
        if has_visual is not None:
            obj["has_visual"] = bool(has_visual)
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

            input_path_s = _get_str(rec, "input_path")
            sr_path_s = _get_str(rec, "sr_output_path")
            gt_path_s = _get_str(rec, "gt_path")

            json_out_s = _get_str(rec, "metric_json_path")
            vis_out_s = _get_str(rec, "metric_visual_path")

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue

            if itype not in ("image", "video"):
                write_status(stf, ih, "failed", error=f"line {line_no}: unknown input_type={itype!r}")
                n_failed += 1
                continue

            # GT required by policy
            if not (input_path_s and sr_path_s and gt_path_s and json_out_s and vis_out_s):
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields")
                n_failed += 1
                continue

            input_path = Path(input_path_s)
            sr_path = Path(sr_path_s)
            gt_path = Path(gt_path_s)
            out_json = Path(json_out_s)
            out_vis = Path(vis_out_s)

            try:
                if not input_path.exists():
                    raise FileNotFoundError(f"input missing: {input_path}")
                if not sr_path.exists():
                    raise FileNotFoundError(f"SR output missing: {sr_path}")
                if not gt_path.exists():
                    raise FileNotFoundError(f"GT missing: {gt_path}")

                if itype == "image":
                    _metrics, has_vis = compute_one_image(
                        input_hash=ih,
                        rel_path=rel,
                        input_path=input_path,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                        out_mask_png=out_vis,
                    )
                    write_status(stf, ih, "success", has_visual=has_vis)
                    n_success += 1
                else:
                    _metrics, has_vis = compute_one_video(
                        input_hash=ih,
                        rel_path=rel,
                        input_path=input_path,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                        out_mask_mp4=out_vis,
                    )
                    write_status(stf, ih, "success", has_visual=has_vis)
                    n_success += 1

            except Exception as e:
                write_status(stf, ih, "failed", has_visual=False, error=str(e))
                n_failed += 1

    eprint(f"[{METRIC_NAME}] done: total={n_total} success={n_success} skipped={n_skipped} failed={n_failed}")
    # Не валим job из-за частичных ошибок: orchestrator читает per-item status.
    return 0

def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    status_out_path = Path(args.status_out)

    if not manifest_path.exists():
        eprint(f"[{METRIC_NAME}][error] manifest not found: {manifest_path}")
        return 2

    ensure_parent(status_out_path)

    eprint(
        f"[{METRIC_NAME}] start: "
        f"ksize={LDL_KSIZE} "
        f"shape_policy={LDL_SHAPE_POLICY} "
        f"range=[{LDL_RANGE_MIN},{LDL_RANGE_MAX}] "
        f"frame_stride={LDL_FRAME_STRIDE} "
        f"max_frames={LDL_MAX_FRAMES} "
        f"v6_spatial_frac={V6_SPATIAL_FRAC} "
        f"v6_temporal_sec={V6_TEMPORAL_SEC} "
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

            input_path_s = _get_str(rec, "input_path")
            sr_path_s = _get_str(rec, "sr_output_path")
            gt_path_s = _get_str(rec, "gt_path")
            json_out_s = _get_str(rec, "metric_json_path")

            # metric_visual_path intentionally ignored

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue

            if itype not in ("image", "video"):
                write_status(stf, ih, "failed", error=f"line {line_no}: unknown input_type={itype!r}")
                n_failed += 1
                continue

            if not (input_path_s and sr_path_s and gt_path_s and json_out_s):
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields")
                n_failed += 1
                continue

            input_path = Path(input_path_s)
            sr_path = Path(sr_path_s)
            gt_path = Path(gt_path_s)
            out_json = Path(json_out_s)

            try:
                if not input_path.exists():
                    raise FileNotFoundError(f"input missing: {input_path}")
                if not sr_path.exists():
                    raise FileNotFoundError(f"SR output missing: {sr_path}")
                if not gt_path.exists():
                    raise FileNotFoundError(f"GT missing: {gt_path}")

                ensure_parent(out_json)

                if itype == "image":
                    compute_one_image(
                        input_hash=ih,
                        rel_path=rel,
                        input_path=input_path,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                    )
                else:
                    compute_one_video(
                        input_hash=ih,
                        rel_path=rel,
                        input_path=input_path,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                    )

                write_status(stf, ih, "success")
                n_success += 1

            except Exception as e:
                write_status(stf, ih, "failed", error=str(e))
                n_failed += 1

    eprint(f"[{METRIC_NAME}] done: total={n_total} success={n_success} skipped={n_skipped} failed={n_failed}")
    return 0
    

def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))


if __name__ == "__main__":
    raise SystemExit(main())