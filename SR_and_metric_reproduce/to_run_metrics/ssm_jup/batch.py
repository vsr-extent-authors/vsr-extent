#!/usr/bin/env python3
"""
ssm_jup metric for SR-orchestrator (Slurm/enroot), supports image + video.

Contract:
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record (per line) contains at minimum:
  - input_hash: str
  - input_type: "image" | "video"
  - rel_path: str
  - input_path: str              (original input under /mnt/in_root)
  - sr_output_path: str          (SR output under /mnt/out_root)
  - metric_json_path: str        -> write metrics.json
  - metric_visual_path: str      -> write mask.png (image) OR mask.mp4 (video)
  - gt_path: str                 -> required (gt_mode="required")

RF baseline:
  - We need RF (bicubic_x4) like in your old pipeline, but orchestrator doesn't mount RF explicitly.
  - Here RF is synthesized inside container:
      RF = bicubic_resize(input -> GT size)   (image or per-frame for video)

Outputs:
  - metrics.json at metric_json_path
  - image: mask.png (16-bit PNG) at metric_visual_path (optional; SSM_WRITE_VISUAL)
  - video: mask.mp4 (DataMaskV1 lossless, libx264rgb) at metric_visual_path (optional)
           plus frames.jsonl next to metrics.json (per-frame scalars)

Env knobs:
  SSM_SHAPE_POLICY: strict | center_crop
  SSM_LOCAL_WEIGHTS_KSIZE: int
  SSM_GAUSSIAN_KSIZE: int
  SSM_GAUSSIAN_SIGMA: float
  SSM_RANGE_MIN / SSM_RANGE_MAX: quantization range for masks
  SSM_WRITE_VISUAL: 1/0
  SSM_FRAME_STRIDE: compare every Nth frame (video)
  SSM_MAX_FRAMES: cap compared frames (0=no cap)
  SSM_FFMPEG_PRESET: x264 preset for mp4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import cv2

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
# Env helpers
# ----------------------------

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

def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v if v else str(default)

def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return bool(default)
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    return bool(default)


METRIC_NAME = _env_str("METRIC_NAME", "ssm_jup").strip() or "ssm_jup"

SHAPE_POLICY = _env_str("SSM_SHAPE_POLICY", "strict").strip().lower()
if SHAPE_POLICY not in ("strict", "center_crop"):
    SHAPE_POLICY = "strict"

LOCAL_WEIGHTS_KSIZE = max(1, _env_int("SSM_LOCAL_WEIGHTS_KSIZE", 33))
GAUSS_KSIZE = max(1, _env_int("SSM_GAUSSIAN_KSIZE", 103))
GAUSS_SIGMA = float(_env_float("SSM_GAUSSIAN_SIGMA", 33.0))

RANGE_MIN = float(_env_float("SSM_RANGE_MIN", -1.0))
RANGE_MAX = float(_env_float("SSM_RANGE_MAX", 1.0))
if not (RANGE_MAX > RANGE_MIN):
    RANGE_MIN, RANGE_MAX = -1.0, 1.0

WRITE_VISUAL = _env_bool("SSM_WRITE_VISUAL", True)

FRAME_STRIDE = max(1, _env_int("SSM_FRAME_STRIDE", 1))
MAX_FRAMES = _env_int("SSM_MAX_FRAMES", 0)

FFMPEG_PRESET = _env_str("SSM_FFMPEG_PRESET", "ultrafast").strip() or "ultrafast"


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
    """
    Write 16-bit single-channel PNG atomically using Pillow.
    """
    path = Path(path)
    ensure_parent(path)

    if u16.dtype != np.uint16 or u16.ndim != 2:
        raise ValueError(f"expected uint16 HxW, got {u16.dtype} {u16.shape}")

    tmp = path.with_suffix(path.suffix + ".tmp")
    img = Image.fromarray(u16, mode="I;16")
    img.save(tmp, format="PNG")
    tmp.replace(path)

def _tmp_video_path(final_mp4: Path) -> Path:
    final_mp4 = Path(final_mp4)
    return final_mp4.with_name(final_mp4.stem + ".tmp" + final_mp4.suffix)


# ----------------------------
# Image helpers
# ----------------------------

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

def pil_open_rgb(path: Path) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im

def pil_to_tensor_rgb01(im: Image.Image, *, device: torch.device) -> torch.Tensor:
    arr = np.array(im, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"unexpected image array shape: {arr.shape}")
    arr = arr[:, :, :3]
    t = torch.from_numpy(arr).to(device=device)
    t = t.permute(2, 0, 1).contiguous().to(dtype=torch.float32) / 255.0
    return t.unsqueeze(0)  # [1,3,H,W]

def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std

def _bgr_u8_to_rgb_tensor01(frame_bgr: np.ndarray, *, device: torch.device) -> torch.Tensor:
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        raise ValueError(f"bad frame shape: {None if frame_bgr is None else frame_bgr.shape}")
    rgb = frame_bgr[:, :, ::-1].copy()  # BGR->RGB
    rgb = rgb[:, :, :3]
    t = torch.from_numpy(rgb).to(device=device)
    t = t.permute(2, 0, 1).contiguous().to(dtype=torch.float32) / 255.0
    return t.unsqueeze(0)  # [1,3,H,W]

def bicubic_resize_tensor01(x01: torch.Tensor, *, size_hw: Tuple[int, int]) -> torch.Tensor:
    """
    x01: [1,3,H,W] float 0..1
    size_hw: (H_out, W_out)
    """
    H2, W2 = int(size_hw[0]), int(size_hw[1])
    if H2 <= 0 or W2 <= 0:
        raise ValueError("invalid resize target")
    return F.interpolate(x01, size=(H2, W2), mode="bicubic", align_corners=False)


# ----------------------------
# Shape matching
# ----------------------------

def _center_crop_4d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    H, W = int(x.shape[-2]), int(x.shape[-1])
    h2 = min(int(h), H)
    w2 = min(int(w), W)
    if h2 <= 0 or w2 <= 0:
        raise ValueError("empty crop")
    y0 = max(0, (H - h2) // 2)
    x0 = max(0, (W - w2) // 2)
    return x[..., y0 : y0 + h2, x0 : x0 + w2]

def match_triplet(
    sr: torch.Tensor,
    gt: torch.Tensor,
    rf: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    if sr.ndim != 4 or gt.ndim != 4 or rf.ndim != 4:
        raise ValueError("expected BCHW tensors")

    if SHAPE_POLICY == "strict":
        if tuple(sr.shape) != tuple(gt.shape) or tuple(rf.shape) != tuple(gt.shape):
            raise RuntimeError(
                f"shape mismatch (strict): sr={tuple(sr.shape)} gt={tuple(gt.shape)} rf={tuple(rf.shape)}"
            )
        meta = {
            "policy": "strict",
            "sr_shape": list(map(int, sr.shape)),
            "gt_shape": list(map(int, gt.shape)),
            "rf_shape": list(map(int, rf.shape)),
            "used_shape": list(map(int, gt.shape)),
        }
        return sr, gt, rf, meta

    h = min(int(sr.shape[-2]), int(gt.shape[-2]), int(rf.shape[-2]))
    w = min(int(sr.shape[-1]), int(gt.shape[-1]), int(rf.shape[-1]))

    sr2 = _center_crop_4d(sr, h, w)
    gt2 = _center_crop_4d(gt, h, w)
    rf2 = _center_crop_4d(rf, h, w)

    meta2 = {
        "policy": "center_crop_to_min",
        "sr_shape": list(map(int, sr.shape)),
        "gt_shape": list(map(int, gt.shape)),
        "rf_shape": list(map(int, rf.shape)),
        "used_shape": list(map(int, sr2.shape)),
    }
    return sr2, gt2, rf2, meta2


# ----------------------------
# Kernels (cached)
# ----------------------------

_GAUSS1D_CACHE: Dict[Tuple[int, float, str, str], torch.Tensor] = {}
_UNIFORM2D_CACHE: Dict[Tuple[int, str, str], torch.Tensor] = {}

def _odd_leq(n: int, max_n: int) -> int:
    n = int(n)
    max_n = int(max_n)
    if max_n <= 1:
        return 1
    if n > max_n:
        n = max_n
    if n < 1:
        n = 1
    if n % 2 == 0:
        n -= 1
    return max(1, n)

def gaussian_kernel1d(ksize: int, sigma: float, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ksize = int(ksize)
    sigma = float(sigma)
    key = (ksize, sigma, str(device), str(dtype))
    if key in _GAUSS1D_CACHE:
        return _GAUSS1D_CACHE[key]

    if ksize <= 1:
        k = torch.ones((1,), device=device, dtype=dtype)
        _GAUSS1D_CACHE[key] = k
        return k

    half = (ksize - 1) / 2.0
    xs = torch.arange(ksize, device=device, dtype=dtype) - half
    if sigma <= 0:
        k = torch.zeros((ksize,), device=device, dtype=dtype)
        k[int(half)] = 1.0
    else:
        k = torch.exp(-(xs * xs) / (2.0 * (sigma * sigma)))
        k = k / torch.sum(k)

    _GAUSS1D_CACHE[key] = k
    return k

def uniform_kernel2d(ksize: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ksize = int(ksize)
    key = (ksize, str(device), str(dtype))
    if key in _UNIFORM2D_CACHE:
        return _UNIFORM2D_CACHE[key]

    if ksize <= 1:
        w = torch.ones((1, 1, 1, 1), device=device, dtype=dtype)
    else:
        w = torch.ones((1, 1, ksize, ksize), device=device, dtype=dtype) / float(ksize * ksize)

    _UNIFORM2D_CACHE[key] = w
    return w


# ----------------------------
# Core metric
# ----------------------------

def local_variance_map(residual: torch.Tensor, ksize: int) -> torch.Tensor:
    """
    residual: [B,1,H,W]
    return:   [B,1,H,W] unbiased local variance over ksize x ksize window
    """
    if residual.ndim != 4 or residual.shape[1] != 1:
        raise ValueError(f"expected [B,1,H,W], got {tuple(residual.shape)}")

    H, W = int(residual.shape[-2]), int(residual.shape[-1])
    k = _odd_leq(int(ksize), min(H, W))
    if k <= 1:
        return torch.zeros_like(residual)

    pad = k // 2
    x = F.pad(residual, (pad, pad, pad, pad), mode="reflect")

    w = uniform_kernel2d(k, device=residual.device, dtype=residual.dtype)
    mean = F.conv2d(x, w)
    mean2 = F.conv2d(x * x, w)

    var_pop = mean2 - mean * mean
    var_pop = torch.clamp(var_pop, min=0.0)

    N = float(k * k)
    if N > 1.0:
        var_unb = var_pop * (N / (N - 1.0))
    else:
        var_unb = var_pop
    return var_unb

def gaussian_blur_1ch(x: torch.Tensor, ksize: int, sigma: float) -> torch.Tensor:
    """
    Separable gaussian blur for x: [B,1,H,W]
    """
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"expected [B,1,H,W], got {tuple(x.shape)}")

    H, W = int(x.shape[-2]), int(x.shape[-1])
    k = _odd_leq(int(ksize), min(H, W))
    if k <= 1:
        return x

    pad = k // 2
    k1d = gaussian_kernel1d(k, float(sigma), device=x.device, dtype=x.dtype)

    # horizontal
    w = k1d.view(1, 1, 1, k)
    xw = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    y = F.conv2d(xw, w)

    # vertical
    h = k1d.view(1, 1, k, 1)
    yh = F.pad(y, (0, 0, pad, pad), mode="reflect")
    z = F.conv2d(yh, h)
    return z

def refined_artifact_map(img_a: torch.Tensor, img_b: torch.Tensor, *, local_ksize: int) -> torch.Tensor:
    """
    img_a/img_b: [B,3,H,W] normalized
    returns:      [B,1,H,W]
    """
    residual = torch.sum(torch.abs(img_a - img_b), dim=1, keepdim=True)  # [B,1,H,W]
    patch_var = torch.var(residual, dim=(1, 2, 3), keepdim=True, unbiased=True)
    patch_weight = torch.pow(torch.clamp(patch_var, min=0.0), 1.0 / 5.0)
    pixel_weight = local_variance_map(residual, int(local_ksize))
    return patch_weight * pixel_weight

def compute_ssm_jup_heatmap(
    *,
    sr: torch.Tensor,
    gt: torch.Tensor,
    rf: torch.Tensor,
    local_ksize: int,
    blur_ksize: int,
    blur_sigma: float,
) -> torch.Tensor:
    m_sr = refined_artifact_map(sr, gt, local_ksize=local_ksize)
    m_rf = refined_artifact_map(rf, gt, local_ksize=local_ksize)
    b_sr = gaussian_blur_1ch(m_sr, blur_ksize, blur_sigma)
    b_rf = gaussian_blur_1ch(m_rf, blur_ksize, blur_sigma)
    return b_sr - b_rf  # [B,1,H,W]


# ----------------------------
# Quantization
# ----------------------------

def quantize_to_u16(x: np.ndarray, *, rmin: float, rmax: float) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError(f"expected 2D array, got shape={x.shape}")
    if not (float(rmax) > float(rmin)):
        raise ValueError("invalid range")
    y = np.clip(x.astype(np.float64), float(rmin), float(rmax))
    y = (y - float(rmin)) / float(rmax - rmin)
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
    Pack uint16 map into RGB uint8 for DataMaskV1:
      R = low byte, G = high byte, B = 0
    """
    lo = (u16 & 0xFF).astype(np.uint8)
    hi = (u16 >> 8).astype(np.uint8)
    h, w = u16.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = lo
    rgb[:, :, 1] = hi
    rgb[:, :, 2] = 0
    return rgb


# ----------------------------
# ffmpeg writer (lossless libx264rgb)
# ----------------------------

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
# Compute: image
# ----------------------------


METRIC_MODE = "signed"
HIST_RANGE = (0.0, float(RANGE_MAX))


def compute_one_image(
    *, device,
    input_hash: str, rel_path: str,
    input_path: Path, sr_path: Path, gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    try: _BICUBIC = Image.Resampling.BICUBIC
    except Exception: _BICUBIC = Image.BICUBIC

    sr_im = pil_open_rgb(sr_path); gt_im = pil_open_rgb(gt_path)
    lr_im = pil_open_rgb(input_path)
    rf_im = lr_im.resize(gt_im.size, resample=_BICUBIC)

    sr_t = imagenet_normalize(pil_to_tensor_rgb01(sr_im, device=device))
    gt_t = imagenet_normalize(pil_to_tensor_rgb01(gt_im, device=device))
    rf_t = imagenet_normalize(pil_to_tensor_rgb01(rf_im, device=device))
    sr_t, gt_t, rf_t, shape_meta = match_triplet(sr_t, gt_t, rf_t)

    H, W = int(gt_t.shape[-2]), int(gt_t.shape[-1])
    x0, y0, x1, y1 = v6_spatial_bbox(H, W)
    sr_c = crop_hw_t(sr_t, x0=x0, y0=y0, x1=x1, y1=y1)
    gt_c = crop_hw_t(gt_t, x0=x0, y0=y0, x1=x1, y1=y1)
    rf_c = crop_hw_t(rf_t, x0=x0, y0=y0, x1=x1, y1=y1)

    heat = compute_ssm_jup_heatmap(
        sr=sr_c, gt=gt_c, rf=rf_c,
        local_ksize=int(LOCAL_WEIGHTS_KSIZE),
        blur_ksize=int(GAUSS_KSIZE), blur_sigma=float(GAUSS_SIGMA),
    )
    raw = heat[0, 0].detach().cpu().numpy().astype(np.float32)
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
            "params": {
                "imagenet_norm": {"mean": list(_IMAGENET_MEAN), "std": list(_IMAGENET_STD)},
                "local_weights_ksize": int(LOCAL_WEIGHTS_KSIZE),
                "gaussian_ksize": int(GAUSS_KSIZE),
                "gaussian_sigma": float(GAUSS_SIGMA),
            },
            "hist_range": list(HIST_RANGE),
            "raw_range": [float(RANGE_MIN), float(RANGE_MAX)],
        },
    )
    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj

def compute_one_video(
    *, device,
    input_hash: str, rel_path: str,
    input_path: Path, sr_path: Path, gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    cap_sr = cv2.VideoCapture(str(sr_path))
    cap_gt = cv2.VideoCapture(str(gt_path))
    cap_in = cv2.VideoCapture(str(input_path))

    if not cap_sr.isOpened():
        raise RuntimeError(f"failed to open SR video: {sr_path}")
    if not cap_gt.isOpened():
        raise RuntimeError(f"failed to open GT video: {gt_path}")
    if not cap_in.isOpened():
        raise RuntimeError(f"failed to open input video: {input_path}")

    fps_in = float(cap_sr.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = float(cap_gt.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = float(cap_in.get(cv2.CAP_PROP_FPS) or 0.0)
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
            ok3, fr_in = cap_in.read()
            if not ok1 or fr_sr is None or not ok2 or fr_gt is None or not ok3 or fr_in is None:
                break

            if (frame_idx % int(FRAME_STRIDE)) != 0:
                frame_idx += 1
                continue

            sr01 = _bgr_u8_to_rgb_tensor01(fr_sr, device=device)
            gt01 = _bgr_u8_to_rgb_tensor01(fr_gt, device=device)
            in01 = _bgr_u8_to_rgb_tensor01(fr_in, device=device)

            Hgt, Wgt = int(gt01.shape[-2]), int(gt01.shape[-1])
            rf01 = bicubic_resize_tensor01(in01, size_hw=(Hgt, Wgt))

            sr = imagenet_normalize(sr01)
            gt = imagenet_normalize(gt01)
            rf = imagenet_normalize(rf01)

            sr2, gt2, rf2, shape_meta = match_triplet(sr, gt, rf)

            if shape_meta_first is None:
                shape_meta_first = dict(shape_meta)
                H, W = int(gt2.shape[-2]), int(gt2.shape[-1])
                bbox = (*v6_spatial_bbox(H, W), H, W)

            x0, y0, x1, y1, fH, fW = bbox
            sr_c = crop_hw_t(sr2, x0=x0, y0=y0, x1=x1, y1=y1)
            gt_c = crop_hw_t(gt2, x0=x0, y0=y0, x1=x1, y1=y1)
            rf_c = crop_hw_t(rf2, x0=x0, y0=y0, x1=x1, y1=y1)

            heat = compute_ssm_jup_heatmap(
                sr=sr_c,
                gt=gt_c,
                rf=rf_c,
                local_ksize=int(LOCAL_WEIGHTS_KSIZE),
                blur_ksize=int(GAUSS_KSIZE),
                blur_sigma=float(GAUSS_SIGMA),
            )
            raw = heat[0, 0].detach().cpu().numpy().astype(np.float32)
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
        cap_in.release()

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
            "params": {
                "imagenet_norm": {"mean": list(_IMAGENET_MEAN), "std": list(_IMAGENET_STD)},
                "local_weights_ksize": int(LOCAL_WEIGHTS_KSIZE),
                "gaussian_ksize": int(GAUSS_KSIZE),
                "gaussian_sigma": float(GAUSS_SIGMA),
            },
            "hist_range": list(HIST_RANGE),
            "raw_range": [float(RANGE_MIN), float(RANGE_MAX)],
        },
    )
    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj

# ----------------------------
# CLI
# ----------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="batch", description="ssm_jup metric batch runner (orchestrator contract).")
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
        f"[{METRIC_NAME}] device={device} "
        f"shape_policy={SHAPE_POLICY} "
        f"local_ksize={LOCAL_WEIGHTS_KSIZE} blur_ksize={GAUSS_KSIZE} blur_sigma={GAUSS_SIGMA} "
        f"range=[{RANGE_MIN},{RANGE_MAX}] write_visual={int(WRITE_VISUAL)} "
        f"frame_stride={FRAME_STRIDE} max_frames={MAX_FRAMES}"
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

            if not input_path_s or not sr_path_s or not gt_path_s or not json_out_s or not vis_out_s:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields")
                n_failed += 1
                continue

            try:
                input_path = Path(input_path_s)
                sr_path = Path(sr_path_s)
                gt_path = Path(gt_path_s)

                out_json = Path(json_out_s)
                out_vis = Path(vis_out_s)

                if not input_path.exists():
                    raise FileNotFoundError(f"input missing (needed for RF baseline): {input_path}")
                if not sr_path.exists():
                    raise FileNotFoundError(f"SR output missing: {sr_path}")
                if not gt_path.exists():
                    raise FileNotFoundError(f"GT missing: {gt_path}")

                ensure_parent(out_json)
                ensure_parent(out_vis)

                if itype == "image":
                    _m, has_vis = compute_one_image(
                        device=device,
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
                    _m, has_vis = compute_one_video(
                        device=device,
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
    # orchestrator читает per-item status; не валим job целиком из-за частичных ошибок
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
        f"[{METRIC_NAME}] device={device} "
        f"shape_policy={SHAPE_POLICY} "
        f"local_ksize={LOCAL_WEIGHTS_KSIZE} blur_ksize={GAUSS_KSIZE} blur_sigma={GAUSS_SIGMA} "
        f"range=[{RANGE_MIN},{RANGE_MAX}] "
        f"frame_stride={FRAME_STRIDE} max_frames={MAX_FRAMES} "
        f"v6_spatial_frac={V6_SPATIAL_FRAC} v6_temporal_sec={V6_TEMPORAL_SEC} "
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

    with torch.inference_mode(), status_out_path.open("w", encoding="utf-8") as stf:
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

            if not input_path_s or not sr_path_s or not gt_path_s or not json_out_s:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields")
                n_failed += 1
                continue

            try:
                input_path = Path(input_path_s)
                sr_path = Path(sr_path_s)
                gt_path = Path(gt_path_s)
                out_json = Path(json_out_s)

                if not input_path.exists():
                    raise FileNotFoundError(f"input missing (needed for RF baseline): {input_path}")
                if not sr_path.exists():
                    raise FileNotFoundError(f"SR output missing: {sr_path}")
                if not gt_path.exists():
                    raise FileNotFoundError(f"GT missing: {gt_path}")

                ensure_parent(out_json)

                if itype == "image":
                    compute_one_image(
                        device=device,
                        input_hash=ih,
                        rel_path=rel,
                        input_path=input_path,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                    )
                else:
                    compute_one_video(
                        device=device,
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