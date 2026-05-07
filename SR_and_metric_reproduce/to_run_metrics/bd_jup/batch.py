#!/usr/bin/env python3
"""
bd_jup metric for sr_orchestrator (Slurm/enroot).

Contract (called by orchestrator inside container):
  batch --manifest <JSONL> --status-out <JSONL>

Manifest line (JSON per line) from orchestrator includes at minimum:
  - input_hash: str
  - input_type: "image" | "video"
  - rel_path: str
  - sr_output_path: str
  - metric_json_path: str       -> must write metrics.json
  - metric_visual_path: str     -> must write mask.(png|mp4)
  - gt_path: str                -> required (gt_mode="required")

Outputs:
  - metrics.json
  - mask.png (image) or mask.mp4 (video) in DataMaskV1 lossless format
  - frames.jsonl for video (next to metrics.json) with per-frame scalar summaries

Notes:
  - This metric is a combination heatmap:
      final_map = ERQA_WEIGHT * (1 - ERQA_F1_map) + LPIPS_WEIGHT * LPIPS_map
    where both maps are computed patch-wise and folded back to full resolution.

  - For the mask visual we store a quantized uint16 representation of final_map
    normalized into [MASK_RANGE_MIN..MASK_RANGE_MAX] and clipped.

  - IMPORTANT:
    This image is often launched with docker/enroot under an arbitrary numeric user.
    So we default cache paths BEFORE importing lpips/torchvision:
      HOME=/tmp
      XDG_CACHE_HOME=/tmp/.cache
      TORCH_HOME=/opt/weights/torch

Env knobs (set in Dockerfile, can be overridden at runtime):
  - BD_LPIPS_NET               (alex|vgg, default alex)
  - BD_LPIPS_BLOCK             (int, default 32)
  - BD_LPIPS_STRIDE            (int, default 16)
  - BD_LPIPS_PATCH_BATCH_SIZE  (int, default 256)

  - BD_ERQA_BLOCK              (int, default 8)
  - BD_ERQA_STRIDE             (int, default 8)
  - BD_ERQA_THRESHOLD1         (float, default 0.9)
  - BD_ERQA_THRESHOLD2         (float, default 0.99)
  - BD_ERQA_PATCH_BATCH_SIZE   (int, default 1024)

  - BD_ERQA_WEIGHT             (float, default 0.4)
  - BD_LPIPS_WEIGHT            (float, default 0.6)

  - BD_FRAME_STRIDE            (int, default 1)
  - BD_MAX_FRAMES              (int, default 0, unlimited)

  - SHAPE_POLICY               ("strict"|"center_crop", default strict)
  - WRITE_VISUAL               (bool-ish, default 1)
  - MASK_RANGE_MIN             (float, default 0.0)
  - MASK_RANGE_MAX             (float, default 1.0)
  - FFMPEG_PRESET              (default ultrafast)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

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

# ----------------------------------------------------------------------
# Runtime cache defaults for arbitrary docker --user <uid>:<gid>
# Must be set BEFORE importing lpips / torchvision code paths.
# ----------------------------------------------------------------------
os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("TORCH_HOME", "/opt/weights/torch")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

try:
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
except Exception:
    os.environ["XDG_CACHE_HOME"] = "/tmp/.cache"
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import torch

import cv2
import kornia as K
import lpips
from PIL import Image


# ----------------------------
# Env helpers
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


METRIC_NAME = _env_str("METRIC_NAME", "bd_jup")

LPIPS_NET = _env_str("BD_LPIPS_NET", "alex").strip().lower()
if LPIPS_NET not in ("alex", "vgg"):
    LPIPS_NET = "alex"

LPIPS_BLOCK = max(1, _env_int("BD_LPIPS_BLOCK", 32))
LPIPS_STRIDE = max(1, _env_int("BD_LPIPS_STRIDE", 16))
LPIPS_PATCH_BS = max(1, _env_int("BD_LPIPS_PATCH_BATCH_SIZE", 256))

ERQA_BLOCK = max(1, _env_int("BD_ERQA_BLOCK", 8))
ERQA_STRIDE = max(1, _env_int("BD_ERQA_STRIDE", 8))
ERQA_T1 = float(_env_float("BD_ERQA_THRESHOLD1", 0.9))
ERQA_T2 = float(_env_float("BD_ERQA_THRESHOLD2", 0.99))
ERQA_PATCH_BS = max(1, _env_int("BD_ERQA_PATCH_BATCH_SIZE", 1024))

ERQA_WEIGHT = float(_env_float("BD_ERQA_WEIGHT", 0.4))
LPIPS_WEIGHT = float(_env_float("BD_LPIPS_WEIGHT", 0.6))

FRAME_STRIDE = max(1, _env_int("BD_FRAME_STRIDE", 1))
MAX_FRAMES = _env_int("BD_MAX_FRAMES", 0)

SHAPE_POLICY = _env_str("SHAPE_POLICY", "strict").strip().lower()
if SHAPE_POLICY not in ("strict", "center_crop"):
    SHAPE_POLICY = "strict"

WRITE_VISUAL = _env_bool("WRITE_VISUAL", True)

MASK_RANGE_MIN = float(_env_float("MASK_RANGE_MIN", 0.0))
MASK_RANGE_MAX = float(_env_float("MASK_RANGE_MAX", 1.0))
if not (MASK_RANGE_MAX > MASK_RANGE_MIN):
    MASK_RANGE_MIN, MASK_RANGE_MAX = 0.0, 1.0

FFMPEG_PRESET = _env_str("FFMPEG_PRESET", "ultrafast").strip() or "ultrafast"


# ----------------------------
# Logging
# ----------------------------

def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


# ----------------------------
# JSONL helpers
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

    # fallback by extension of SR output
    p = _get_str(rec, "sr_output_path").lower()
    if p.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")):
        return "image"
    if p.endswith((".mp4", ".mkv", ".mov", ".avi", ".webm", ".mpg", ".mpeg")):
        return "video"
    return ""


# ----------------------------
# Atomic-ish writers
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

def _tmp_video_path(final_mp4: Path) -> Path:
    final_mp4 = Path(final_mp4)
    return final_mp4.with_name(final_mp4.stem + ".tmp" + final_mp4.suffix)


# ----------------------------
# Mask packing (DataMaskV1)
# ----------------------------

def quantize_range_to_u16(x: np.ndarray, *, rmin: float, rmax: float) -> np.ndarray:
    """
    Clip x to [rmin..rmax] and quantize to uint16 [0..65535].
    """
    if x.ndim != 2:
        raise ValueError("expected 2D array")
    denom = float(rmax - rmin)
    if denom <= 0:
        raise ValueError("invalid range")
    y = (x.astype(np.float64) - float(rmin)) / denom
    y = np.clip(y, 0.0, 1.0)
    q = np.rint(y * 65535.0).astype(np.uint16)
    return q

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


# ----------------------------
# Shape handling
# ----------------------------

def _center_crop_tensor(img: torch.Tensor, h: int, w: int) -> torch.Tensor:
    # img: [1,C,H,W]
    H, W = int(img.shape[-2]), int(img.shape[-1])
    h2 = min(int(h), H)
    w2 = min(int(w), W)
    if h2 <= 0 or w2 <= 0:
        raise ValueError("empty crop")
    y0 = max(0, (H - h2) // 2)
    x0 = max(0, (W - w2) // 2)
    return img[..., y0:y0 + h2, x0:x0 + w2]

def match_pair(sr: torch.Tensor, gt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    sr/gt: [1,3,H,W]
    """
    if sr.ndim != 4 or gt.ndim != 4:
        raise ValueError(f"expected BCHW, got sr={tuple(sr.shape)} gt={tuple(gt.shape)}")

    if SHAPE_POLICY == "strict":
        if tuple(sr.shape) != tuple(gt.shape):
            raise RuntimeError(f"shape mismatch (strict): sr={tuple(sr.shape)} gt={tuple(gt.shape)}")
        meta = {
            "policy": "strict",
            "sr_shape": list(map(int, sr.shape)),
            "gt_shape": list(map(int, gt.shape)),
            "used_shape": list(map(int, sr.shape)),
        }
        return sr, gt, meta

    h = min(int(sr.shape[-2]), int(gt.shape[-2]))
    w = min(int(sr.shape[-1]), int(gt.shape[-1]))
    sr2 = _center_crop_tensor(sr, h, w)
    gt2 = _center_crop_tensor(gt, h, w)
    meta2 = {
        "policy": "center_crop_to_min",
        "sr_shape": list(map(int, sr.shape)),
        "gt_shape": list(map(int, gt.shape)),
        "used_shape": list(map(int, sr2.shape)),
    }
    return sr2, gt2, meta2


# ----------------------------
# bd_jup core: ERQA + patch-wise folding helpers
# ----------------------------

def get_padding(side: int, patch_size: int, stride: int) -> int:
    subd = int(side) - int(patch_size)
    # keep behavior stable even for side < patch_size
    return int(np.ceil(subd / float(stride))) * int(stride) - int(subd)

def smart_unfold(image: torch.Tensor, patch_size: int, stride: Optional[int] = None) -> torch.Tensor:
    """
    Splits image into blocks of patch_size with stride.

    Input:
      image: [C,H,W] or [1,C,H,W]

    Returns:
      [1, C, patch, patch, N]
    """
    import torch.nn.functional as F

    if image.ndim == 3:
        image = image.unsqueeze(0)
    if stride is None:
        stride = patch_size
    *_, h, w = image.shape
    pad_h = get_padding(h, patch_size, stride) // 2
    pad_w = get_padding(w, patch_size, stride) // 2
    # F.unfold padding is symmetric only if we pass same padding for both sides;
    # this matches the original code behavior closely.
    padding = (pad_h, pad_w)

    unfolded = F.unfold(image, patch_size, stride=stride, padding=padding)
    unfolded = unfolded.view(1, int(image.shape[1]), patch_size, patch_size, -1)
    return unfolded

def get_fold_divisor(image: torch.Tensor, patch_size: int, stride: int, padding: Tuple[int, int]) -> torch.Tensor:
    import torch.nn.functional as F

    if image.ndim == 3:
        image = image.unsqueeze(0)

    # Remove redundant samples and channels
    image = image[:1, :1]
    ones = torch.ones(image.shape, dtype=image.dtype, device=image.device)

    div = F.fold(
        F.unfold(ones, patch_size, stride=stride, padding=padding),
        image.shape[-2:],
        patch_size,
        stride=stride,
        padding=padding,
    )
    return div

def probs_fold(
    probs: torch.Tensor,
    output_size: Tuple[int, int],
    patch_size: int,
    stride: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Fold scalar per-patch values back to an image-like map.

    probs: [B, N]
    Returns: [B, 1, H, W]
    """
    import torch.nn.functional as F

    probs_repeated = (
        probs[:, None, None]
        .repeat(1, patch_size, patch_size, 1)
        .view(probs.shape[0], -1, probs.shape[1])
    )

    h, w = int(output_size[0]), int(output_size[1])
    pad_h = get_padding(h, patch_size, stride) // 2
    pad_w = get_padding(w, patch_size, stride) // 2
    padding = (pad_h, pad_w)

    folded = F.fold(probs_repeated, (h, w), patch_size, stride=stride, padding=padding)
    divisor = get_fold_divisor(folded, patch_size, stride, padding).to(device)
    return folded / divisor

def lpips_forward_scalar(metric: lpips.LPIPS, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    metric(x,y) -> [B] float32
    """
    rv = metric(x, y)
    if not isinstance(rv, torch.Tensor):
        rv = torch.as_tensor(rv)
    if rv.ndim == 0:
        rv = rv.unsqueeze(0)
    # typical lpips: [B,1,1,1]
    rv = rv.reshape(rv.shape[0], -1).mean(dim=1)
    return rv.to(dtype=torch.float32)

class ERQA:
    """
    Edge-based quality assessment: returns F1 score of edge matches (higher is better).
    We later convert to "artifact heatmap" via (1 - f1_map).

    Implementation: based on your existing bd_jup code, but corrected to shift in spatial dims.
    """
    def __init__(
        self,
        *,
        shift_compensation: bool = True,
        penalize_wider_edges: Optional[bool] = None,
        version: str = "1.1",
        threshold1: float = 100 / 255,
        threshold2: float = 200 / 255,
    ):
        self.shift_compensation = bool(shift_compensation)

        if version == "1.0":
            self.penalize_wider_edges = False
        elif version == "1.1":
            self.penalize_wider_edges = True
        else:
            raise ValueError(f"Unsupported ERQA version: {version}")

        if penalize_wider_edges is not None:
            self.penalize_wider_edges = bool(penalize_wider_edges)

        self.edge_detector = lambda img: K.filters.canny(
            img,
            low_threshold=float(threshold1),
            high_threshold=float(threshold2),
        )

    def __call__(self, img: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        img/gt: [B,3,H,W] or [B,1,H,W]
        Returns: [B] float32 F1 score
        """
        if img.ndim != 4 or gt.ndim != 4:
            raise ValueError(f"ERQA expects BCHW, got img={tuple(img.shape)} gt={tuple(gt.shape)}")
        if img.shape != gt.shape:
            raise ValueError(f"ERQA shape mismatch: img={tuple(img.shape)} gt={tuple(gt.shape)}")

        # convert to grayscale 1-channel to make canny predictable
        if img.shape[1] == 3:
            img_g = K.color.rgb_to_grayscale(img)
            gt_g = K.color.rgb_to_grayscale(gt)
        else:
            img_g = img
            gt_g = gt

        edge = self.edge_detector(img_g)[1] > 0.5      # [B,1,H,W] bool
        gt_edge = self.edge_detector(gt_g)[1] > 0.5    # [B,1,H,W] bool

        tp_mask, fn_mask = self.match_edges(edge, gt_edge)

        tp = tp_mask.sum(dim=(1, 2, 3)).to(dtype=torch.float32)
        fp = (edge.sum(dim=(1, 2, 3)).to(dtype=torch.float32) - tp).clamp(min=0.0)
        fn = fn_mask.sum(dim=(1, 2, 3)).to(dtype=torch.float32)

        prec = torch.zeros_like(tp)
        rec = torch.zeros_like(tp)

        m1 = (tp + fp) > 0
        prec[m1] = tp[m1] / (tp[m1] + fp[m1])

        m2 = (tp + fn) > 0
        rec[m2] = tp[m2] / (tp[m2] + fn[m2])

        f1 = torch.zeros_like(tp)
        m3 = (prec + rec) > 0
        f1[m3] = (2.0 * prec[m3] * rec[m3]) / (prec[m3] + rec[m3])

        # Special cases (as in original logic):
        # - no predicted edges => if also no gt edges => perfect (1), else 0
        no_pred = (tp + fp) == 0
        no_gt = (tp + fn) == 0
        f1[no_pred & no_gt] = 1.0
        f1[no_pred & (~no_gt)] = 0.0

        f1 = torch.nan_to_num(f1, nan=0.0, posinf=0.0, neginf=0.0)
        return f1.to(dtype=torch.float32)

    def match_edges(self, edge: torch.Tensor, gt_edge: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        edge/gt_edge: [B,1,H,W] bool
        Returns:
          true_positive_mask: [B,1,H,W] bool
          false_negative_mask: [B,1,H,W] bool (remaining GT edges not matched)
        """
        if edge.shape != gt_edge.shape:
            raise ValueError("edge shape mismatch")
        if edge.ndim != 4:
            raise ValueError("edge must be 4D")

        true_positive = torch.zeros_like(edge, dtype=torch.bool)
        false_negative = gt_edge.clone()

        window_range = 1 if self.shift_compensation else 0
        window = sorted(range(-window_range, window_range + 1), key=abs)

        # shift in spatial dims: H=2, W=3
        for dy in window:
            for dx in window:
                gt_shift = torch.roll(false_negative, shifts=(dy, dx), dims=(2, 3))
                ad = edge & gt_shift & (~true_positive)

                true_positive = true_positive | ad

                if self.penalize_wider_edges:
                    # Unmark already used GT edges
                    ad_back = torch.roll(ad, shifts=(-dy, -dx), dims=(2, 3))
                    false_negative = false_negative & (~ad_back)

        if not self.penalize_wider_edges:
            false_negative = gt_edge & (~true_positive)

        return true_positive, false_negative


def patch_lpips_map(
    *,
    gt: torch.Tensor,      # [1,3,H,W]
    sr: torch.Tensor,      # [1,3,H,W]
    patch_size: int,
    stride: int,
    metric: lpips.LPIPS,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """
    Returns: [H,W] float32
    """
    gt_blocks = smart_unfold(gt, patch_size, stride)      # [1,3,P,P,N]
    sr_blocks = smart_unfold(sr, patch_size, stride)      # [1,3,P,P,N]

    gt_blocks = torch.movedim(gt_blocks, -1, 1)           # [1,N,3,P,P]
    sr_blocks = torch.movedim(sr_blocks, -1, 1)           # [1,N,3,P,P]

    B, N, C, P, _ = gt_blocks.shape
    gt_flat = gt_blocks.reshape(B * N, C, P, P)
    sr_flat = sr_blocks.reshape(B * N, C, P, P)

    scores: list[torch.Tensor] = []
    for i in range(0, int(B * N), int(batch_size)):
        x = gt_flat[i : i + batch_size]
        y = sr_flat[i : i + batch_size]
        scores.append(lpips_forward_scalar(metric, x, y))

    s = torch.cat(scores, dim=0).reshape(B, N)  # [1,N]
    folded = probs_fold(s, gt.shape[-2:], patch_size, stride=stride, device=device)  # [1,1,H,W]
    return folded[0, 0].to(dtype=torch.float32)


def patch_erqa_f1_map(
    *,
    gt: torch.Tensor,   # [1,3,H,W]
    sr: torch.Tensor,   # [1,3,H,W]
    patch_size: int,
    stride: int,
    metric: ERQA,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """
    Returns: [H,W] float32, ERQA F1 map (higher is better)
    """
    gt_blocks = smart_unfold(gt, patch_size, stride)      # [1,3,P,P,N]
    sr_blocks = smart_unfold(sr, patch_size, stride)      # [1,3,P,P,N]

    gt_blocks = torch.movedim(gt_blocks, -1, 1)[0]        # [N,3,P,P]
    sr_blocks = torch.movedim(sr_blocks, -1, 1)[0]        # [N,3,P,P]

    n_blocks = int(gt_blocks.shape[0])
    scores: list[torch.Tensor] = []

    for i in range(0, n_blocks, int(batch_size)):
        sr_b = sr_blocks[i : i + batch_size]
        gt_b = gt_blocks[i : i + batch_size]
        scores.append(metric(sr_b, gt_b))  # [b]

    s = torch.cat(scores, dim=0).to(dtype=torch.float32).reshape(1, n_blocks)  # [1,N]
    folded = probs_fold(s, gt.shape[-2:], patch_size, stride=stride, device=device)  # [1,1,H,W]
    return folded[0, 0].to(dtype=torch.float32)


def bd_jup_map(
    *,
    sr: torch.Tensor,   # [1,3,H,W] in [-1,1]
    gt: torch.Tensor,   # [1,3,H,W] in [-1,1]
    device: torch.device,
    lpips_metric: lpips.LPIPS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Returns:
      final_map: [H,W] float32 (raw, not normalized)
      meta: dict with component stats
    """
    erqa = ERQA(
        shift_compensation=True,
        penalize_wider_edges=None,
        version="1.1",
        threshold1=float(ERQA_T1),
        threshold2=float(ERQA_T2),
    )

    lp_map = patch_lpips_map(
        gt=gt,
        sr=sr,
        patch_size=int(LPIPS_BLOCK),
        stride=int(LPIPS_STRIDE),
        metric=lpips_metric,
        device=device,
        batch_size=int(LPIPS_PATCH_BS),
    )

    erqa_f1 = patch_erqa_f1_map(
        gt=gt,
        sr=sr,
        patch_size=int(ERQA_BLOCK),
        stride=int(ERQA_STRIDE),
        metric=erqa,
        device=device,
        batch_size=int(ERQA_PATCH_BS),
    )

    heat_erqa = 1.0 - erqa_f1
    heat_lpips = lp_map

    final = float(ERQA_WEIGHT) * heat_erqa + float(LPIPS_WEIGHT) * heat_lpips

    # Replace NaN/inf robustly
    finite = torch.isfinite(final)
    if finite.any():
        m = final[finite].mean()
        final = torch.where(finite, final, m)
    else:
        final = torch.zeros_like(final)

    final = torch.nan_to_num(final, nan=0.0, posinf=0.0, neginf=0.0)

    meta = {
        "lpips": {
            "block": int(LPIPS_BLOCK),
            "stride": int(LPIPS_STRIDE),
            "patch_bs": int(LPIPS_PATCH_BS),
            "map_mean": float(lp_map.mean().item()),
            "map_min": float(lp_map.min().item()),
            "map_max": float(lp_map.max().item()),
        },
        "erqa": {
            "block": int(ERQA_BLOCK),
            "stride": int(ERQA_STRIDE),
            "patch_bs": int(ERQA_PATCH_BS),
            "threshold1": float(ERQA_T1),
            "threshold2": float(ERQA_T2),
            "f1_mean": float(erqa_f1.mean().item()),
            "f1_min": float(erqa_f1.min().item()),
            "f1_max": float(erqa_f1.max().item()),
        },
        "weights": {
            "erqa_weight": float(ERQA_WEIGHT),
            "lpips_weight": float(LPIPS_WEIGHT),
        },
    }
    return final.to(dtype=torch.float32), meta


# ----------------------------
# IO: load tensors
# ----------------------------

def pil_to_torch_minus1_1(img: Image.Image, *, device: torch.device) -> torch.Tensor:
    """
    PIL RGB -> torch [1,3,H,W] float in [-1,1]
    """
    img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0  # H,W,3
    t = torch.from_numpy(arr).to(device=device)
    t = t.permute(2, 0, 1).contiguous()  # 3,H,W
    t = t.unsqueeze(0)  # 1,3,H,W
    t = t * 2.0 - 1.0
    return t

def bgr_u8_to_torch_minus1_1(frame_bgr: np.ndarray, *, device: torch.device) -> torch.Tensor:
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("expected BGR HxWx3")
    rgb = frame_bgr[:, :, ::-1].copy()
    arr = rgb.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).to(device=device)
    t = t.permute(2, 0, 1).contiguous().unsqueeze(0)
    t = t * 2.0 - 1.0
    return t


# ----------------------------
# Compute: image/video
# ----------------------------



METRIC_MODE = "badness"
HIST_RANGE = (float(MASK_RANGE_MIN), float(MASK_RANGE_MAX))


def compute_one_image(
    *, device, lpips_metric,
    input_hash: str, rel_path: str,
    sr_path: Path, gt_path: Path,
    out_json: Path,
) -> Dict[str, Any]:
    sr = pil_to_torch_minus1_1(Image.open(sr_path), device=device)
    gt = pil_to_torch_minus1_1(Image.open(gt_path), device=device)
    sr2, gt2, shape_meta = match_pair(sr, gt)

    H, W = int(sr2.shape[-2]), int(sr2.shape[-1])
    x0, y0, x1, y1 = v6_spatial_bbox(H, W)
    sr_c = crop_hw_t(sr2, x0=x0, y0=y0, x1=x1, y1=y1)
    gt_c = crop_hw_t(gt2, x0=x0, y0=y0, x1=x1, y1=y1)

    raw_t, comp_meta = bd_jup_map(sr=sr_c, gt=gt_c, device=device, lpips_metric=lpips_metric)
    raw = raw_t.detach().cpu().numpy().astype(np.float32)
    m = apply_metric_mode(raw, METRIC_MODE)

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
            "shape_policy_meta": shape_meta,
            "components": comp_meta,
            "hist_range": list(HIST_RANGE),
            "raw_range": [float(MASK_RANGE_MIN), float(MASK_RANGE_MAX)],
        },
    )
    atomic_write_json(out_json, metrics_obj)
    return metrics_obj

def compute_one_video(
    *, device, lpips_metric,
    input_hash: str, rel_path: str,
    sr_path: Path, gt_path: Path,
    out_json: Path,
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

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)
    shape_meta_first = None
    bbox = None

    frame_idx = 0
    compared = 0
    frame_indices: list[int] = []

    try:
        while True:
            ok1, fr1 = cap_sr.read()
            ok2, fr2 = cap_gt.read()
            if not ok1 or fr1 is None or not ok2 or fr2 is None:
                break

            if (frame_idx % int(FRAME_STRIDE)) != 0:
                frame_idx += 1
                continue

            sr = bgr_u8_to_torch_minus1_1(fr1, device=device)
            gt = bgr_u8_to_torch_minus1_1(fr2, device=device)
            sr2, gt2, shape_meta = match_pair(sr, gt)

            if shape_meta_first is None:
                shape_meta_first = dict(shape_meta)
                H, W = int(sr2.shape[-2]), int(sr2.shape[-1])
                bbox = (*v6_spatial_bbox(H, W), H, W)

            x0, y0, x1, y1, fH, fW = bbox
            sr_c = crop_hw_t(sr2, x0=x0, y0=y0, x1=x1, y1=y1)
            gt_c = crop_hw_t(gt2, x0=x0, y0=y0, x1=x1, y1=y1)

            raw_t, _meta = bd_jup_map(sr=sr_c, gt=gt_c, device=device, lpips_metric=lpips_metric)
            raw = raw_t.detach().cpu().numpy().astype(np.float32)
            m = apply_metric_mode(raw, METRIC_MODE)
            acc.add(m)

            frame_indices.append(int(frame_idx))
            compared += 1

            if MAX_FRAMES and compared >= int(MAX_FRAMES):
                break

            frame_idx += 1

    finally:
        cap_sr.release()
        cap_gt.release()

    if compared <= 0:
        raise RuntimeError("no frames compared")

    x0, y0, x1, y1, fH, fW = bbox
    compared_fps = float(fps_in) / float(FRAME_STRIDE)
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
        "frame_stride": int(FRAME_STRIDE),
        "max_frames": int(MAX_FRAMES),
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
            "components_hint": {
                "lpips": {"net": str(LPIPS_NET), "block": int(LPIPS_BLOCK), "stride": int(LPIPS_STRIDE)},
                "erqa": {
                    "block": int(ERQA_BLOCK),
                    "stride": int(ERQA_STRIDE),
                    "t1": float(ERQA_T1),
                    "t2": float(ERQA_T2),
                },
                "weights": {
                    "erqa_weight": float(ERQA_WEIGHT),
                    "lpips_weight": float(LPIPS_WEIGHT),
                },
            },
            "hist_range": list(HIST_RANGE),
            "raw_range": [float(MASK_RANGE_MIN), float(MASK_RANGE_MAX)],
        },
    )
    atomic_write_json(out_json, metrics_obj)
    return metrics_obj


# ----------------------------
# CLI
# ----------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="batch", description="bd_jup metric batch runner (orchestrator contract).")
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eprint(
        f"[{METRIC_NAME}] cache "
        f"HOME={os.environ.get('HOME', '')} "
        f"XDG_CACHE_HOME={os.environ.get('XDG_CACHE_HOME', '')} "
        f"TORCH_HOME={os.environ.get('TORCH_HOME', '')}"
    )

    lp = lpips.LPIPS(net=str(LPIPS_NET)).to(device)
    lp.eval()

    eprint(
        f"[{METRIC_NAME}] device={device} "
        f"lpips_net={LPIPS_NET} lp_block={LPIPS_BLOCK} lp_stride={LPIPS_STRIDE} lp_patch_bs={LPIPS_PATCH_BS} "
        f"erqa_block={ERQA_BLOCK} erqa_stride={ERQA_STRIDE} erqa_t1={ERQA_T1} erqa_t2={ERQA_T2} erqa_patch_bs={ERQA_PATCH_BS} "
        f"weights(erqa={ERQA_WEIGHT}, lpips={LPIPS_WEIGHT}) "
        f"frame_stride={FRAME_STRIDE} max_frames={MAX_FRAMES} "
        f"shape_policy={SHAPE_POLICY} write_visual={int(WRITE_VISUAL)} mask_range=[{MASK_RANGE_MIN},{MASK_RANGE_MAX}]"
    )

    n_total = 0
    n_success = 0
    n_failed = 0

    def write_status(stf, ih: str, status: str, *, has_visual: Optional[bool] = None, error: str = "") -> None:
        obj: Dict[str, Any] = {"input_hash": ih, "status": status}
        if has_visual is not None:
            obj["has_visual"] = bool(has_visual)
        if error:
            obj["error"] = str(error)
        stf.write(json.dumps(obj, ensure_ascii=False) + "\n")
        stf.flush()

    with torch.inference_mode(), status_out_path.open("w", encoding="utf-8") as stf:
        for line_no, rec in iter_jsonl(manifest_path):
            n_total += 1

            ih = _get_str(rec, "input_hash")
            rel = _get_str(rec, "rel_path")
            itype = _detect_type(rec)

            sr_path_s = _get_str(rec, "sr_output_path")
            gt_path_s = _get_str(rec, "gt_path")

            json_out_s = _get_str(rec, "metric_json_path")
            vis_out_s = _get_str(rec, "metric_visual_path")

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue
            if itype not in ("image", "video"):
                write_status(stf, ih, "failed", error=f"line {line_no}: unknown input_type")
                n_failed += 1
                continue
            if not sr_path_s or not gt_path_s or not json_out_s or not vis_out_s:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields (sr/gt/json/visual)")
                n_failed += 1
                continue

            sr_path = Path(sr_path_s)
            gt_path = Path(gt_path_s)
            out_json = Path(json_out_s)
            out_vis = Path(vis_out_s)

            try:
                if itype == "image":
                    _metrics, has_vis = compute_one_image(
                        device=device,
                        lpips_metric=lp,
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_json=out_json,
                        out_png=out_vis,
                    )
                    write_status(stf, ih, "success", has_visual=has_vis)
                    n_success += 1
                else:
                    _metrics, has_vis = compute_one_video(
                        device=device,
                        lpips_metric=lp,
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_json=out_json,
                        out_mp4=out_vis,
                    )
                    write_status(stf, ih, "success", has_visual=has_vis)
                    n_success += 1

            except Exception as e:
                write_status(stf, ih, "failed", has_visual=False, error=str(e))
                n_failed += 1

    eprint(f"[{METRIC_NAME}] done: total={n_total} success={n_success} failed={n_failed}")
    # как у вас в других метриках: не валим весь job из-за частичных ошибок
    return 0

def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    status_out_path = Path(args.status_out)

    if not manifest_path.exists():
        eprint(f"[{METRIC_NAME}][error] manifest not found: {manifest_path}")
        return 2

    ensure_parent(status_out_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eprint(
        f"[{METRIC_NAME}] cache "
        f"HOME={os.environ.get('HOME', '')} "
        f"XDG_CACHE_HOME={os.environ.get('XDG_CACHE_HOME', '')} "
        f"TORCH_HOME={os.environ.get('TORCH_HOME', '')}"
    )

    lp = lpips.LPIPS(net=str(LPIPS_NET)).to(device)
    lp.eval()

    eprint(
        f"[{METRIC_NAME}] device={device} "
        f"lpips_net={LPIPS_NET} lp_block={LPIPS_BLOCK} lp_stride={LPIPS_STRIDE} lp_patch_bs={LPIPS_PATCH_BS} "
        f"erqa_block={ERQA_BLOCK} erqa_stride={ERQA_STRIDE} erqa_t1={ERQA_T1} erqa_t2={ERQA_T2} erqa_patch_bs={ERQA_PATCH_BS} "
        f"weights(erqa={ERQA_WEIGHT}, lpips={LPIPS_WEIGHT}) "
        f"frame_stride={FRAME_STRIDE} max_frames={MAX_FRAMES} "
        f"shape_policy={SHAPE_POLICY} "
        f"v6_spatial_frac={V6_SPATIAL_FRAC} v6_temporal_sec={V6_TEMPORAL_SEC} "
        f"visual_output=disabled "
        f"mask_range=[{MASK_RANGE_MIN},{MASK_RANGE_MAX}]"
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

    with torch.inference_mode(), status_out_path.open("w", encoding="utf-8") as stf:
        for line_no, rec in iter_jsonl(manifest_path):
            n_total += 1

            ih = _get_str(rec, "input_hash")
            rel = _get_str(rec, "rel_path")
            itype = _detect_type(rec)

            sr_path_s = _get_str(rec, "sr_output_path")
            gt_path_s = _get_str(rec, "gt_path")
            json_out_s = _get_str(rec, "metric_json_path")

            # metric_visual_path intentionally ignored

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue

            if itype not in ("image", "video"):
                write_status(stf, ih, "failed", error=f"line {line_no}: unknown input_type")
                n_failed += 1
                continue

            if not sr_path_s or not gt_path_s or not json_out_s:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields (sr/gt/json)")
                n_failed += 1
                continue

            sr_path = Path(sr_path_s)
            gt_path = Path(gt_path_s)
            out_json = Path(json_out_s)

            try:
                if itype == "image":
                    compute_one_image(
                        device=device,
                        lpips_metric=lp,
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_json=out_json,
                    )
                else:
                    compute_one_video(
                        device=device,
                        lpips_metric=lp,
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_json=out_json,
                    )

                write_status(stf, ih, "success")
                n_success += 1

            except Exception as e:
                write_status(stf, ih, "failed", error=str(e))
                n_failed += 1

    eprint(f"[{METRIC_NAME}] done: total={n_total} success={n_success} failed={n_failed}")
    return 0

def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))

if __name__ == "__main__":
    raise SystemExit(main())