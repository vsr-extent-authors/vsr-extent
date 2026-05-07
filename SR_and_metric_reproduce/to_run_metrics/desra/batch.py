#!/usr/bin/env python3
"""
DeSRa metric adapter for SR orchestrator (Slurm/enroot) with image + video support.

Contract (inside container):
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record (per line) includes at least:
  - input_hash: str
  - input_type: "image" | "video"
  - rel_path: str
  - sr_output_path: str
  - metric_json_path: str
  - metric_visual_path: str
  - gt_path: str (required for gt_mode="required")

Outputs per input:
  - metrics.json at metric_json_path
  - mask.png (image) OR mask.mp4 (video) at metric_visual_path (DataMaskV1)
  - optional frames.jsonl for video (next to metrics.json)
  - status JSONL line:
      {"input_hash":..., "status":"success|skipped|failed", "has_visual": bool?, "error": str?}

Video mask encoding (DataMaskV1):
  - mp4, codec libx264rgb lossless (crf=0), pix_fmt rgb24
  - packing uint16 q into RGB bytes for each pixel:
      R = low_byte(q)
      G = high_byte(q)
      B = 0
  - OpenCV reads mp4 frames as BGR:
      lo = frame[:,:,2]  # R
      hi = frame[:,:,1]  # G
      q  = lo + (hi<<8)
      map01 = q/65535
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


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
# Logging
# ----------------------------

def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


# ----------------------------
# Env helpers
# ----------------------------

def _env_str(name: str, default: str = "") -> str:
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


DESRA_FRAME_STRIDE = max(1, _env_int("DESRA_FRAME_STRIDE", 1))
DESRA_MAX_FRAMES = _env_int("DESRA_MAX_FRAMES", 0)
DESRA_WRITE_VISUAL = _env_bool("DESRA_WRITE_VISUAL", True)
DESRA_FFMPEG_PRESET = _env_str("DESRA_FFMPEG_PRESET", "ultrafast").strip() or "ultrafast"

DESRA_SHAPE_POLICY = _env_str("DESRA_SHAPE_POLICY", "strict").strip().lower()
if DESRA_SHAPE_POLICY not in ("strict", "center_crop"):
    DESRA_SHAPE_POLICY = "strict"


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
    # fallback by extension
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


# ----------------------------
# Image helpers
# ----------------------------

def read_bgr_u8(path: Path) -> np.ndarray:
    path = Path(path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(f"failed to read image: {path}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise RuntimeError(f"unexpected image shape for {path}: {img.shape}")
    return img

def center_crop_to_min(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    h = min(ha, hb)
    w = min(wa, wb)
    if h <= 0 or w <= 0:
        raise ValueError("empty crop")
    def crop(x: np.ndarray, h: int, w: int) -> np.ndarray:
        H, W = x.shape[:2]
        y0 = max(0, (H - h) // 2)
        x0 = max(0, (W - w) // 2)
        return x[y0:y0+h, x0:x0+w]
    return crop(a, h, w), crop(b, h, w)


# ----------------------------
# DataMaskV1 packing helpers (video)
# ----------------------------

def quantize_01_to_u16(map01: np.ndarray) -> np.ndarray:
    x = np.clip(map01.astype(np.float64), 0.0, 1.0)
    return np.rint(x * 65535.0).astype(np.uint16)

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
    if u16.dtype != np.uint16 or u16.ndim != 2:
        raise ValueError("expected uint16 HxW")
    lo = (u16 & 0xFF).astype(np.uint8)
    hi = (u16 >> 8).astype(np.uint8)
    h, w = u16.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = lo  # R
    rgb[:, :, 1] = hi  # G
    rgb[:, :, 2] = 0   # B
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

def _tmp_video_path(final_mp4: Path) -> Path:
    final_mp4 = Path(final_mp4)
    return final_mp4.with_name(final_mp4.stem + ".tmp" + final_mp4.suffix)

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
# DESRA core
# ----------------------------

class DESRA:
    # ADE20K-150 classes (as in your reference code)
    CLASSES = [
        "wall","building","sky","floor","tree","ceiling","road","bed","windowpane","grass",
        "cabinet","sidewalk","person","earth","door","table","mountain","plant","curtain","chair",
        "car","water","painting","sofa","shelf","house","sea","mirror","rug","field",
        "armchair","seat","fence","desk","rock","wardrobe","lamp","bathtub","railing","cushion",
        "base","box","column","signboard","chest of drawers","counter","sand","sink","skyscraper","fireplace",
        "refrigerator","grandstand","path","stairs","runway","case","pool table","pillow","screen door","stairway",
        "river","bridge","bookcase","blind","coffee table","toilet","flower","book","hill","bench",
        "countertop","stove","palm","kitchen island","computer","swivel chair","boat","bar","arcade machine","hovel",
        "bus","towel","light","truck","tower","chandelier","awning","streetlight","booth","television receiver",
        "airplane","dirt track","apparel","pole","land","bannister","escalator","ottoman","bottle","buffet",
        "poster","stage","van","ship","fountain","conveyer belt","canopy","washer","plaything","swimming pool",
        "stool","barrel","basket","waterfall","tent","bag","minibike","cradle","oven","ball",
        "food","step","tank","trade name","microwave","pot","animal","bicycle","lake","dishwasher",
        "screen","blanket","sculpture","hood","sconce","vase","traffic light","tray","ashcan","fan",
        "pier","crt screen","plate","monitor","bulletin board","shower","radiator","glass","clock","flag",
    ]

    def __init__(self, *, device: torch.device):
        self.device = device

        # Tunables (env-overridable)
        self.window_size = max(3, int(_env_int("DESRA_WINDOW_SIZE", 11)))
        if self.window_size % 2 == 0:
            self.window_size += 1
        self.sigma = float(_env_float("DESRA_SIGMA", 1.5))
        self.constant = float(_env_float("DESRA_CONSTANT", 0.03**2))
        self.crop = self.window_size // 2

        self.weights_dir = Path(_env_str("DESRA_WEIGHTS_DIR", "/opt/weights/desra")).resolve()

        self.ckpt_path = self._pick_ckpt_path()
        self.cfg_path = self._pick_config_path()

        self.semantic_interval_txt = Path(
            _env_str("DESRA_SEMANTIC_INTERVAL_TXT", str(self.weights_dir / "SSIM_MSE_GAN_threshold.txt"))
        )

        eprint(f"[desra] device={self.device}")
        eprint(f"[desra] cfg={self.cfg_path}")
        eprint(f"[desra] ckpt={self.ckpt_path}")
        eprint(
            f"[desra] frame_stride={DESRA_FRAME_STRIDE} max_frames={DESRA_MAX_FRAMES} "
            f"shape_policy={DESRA_SHAPE_POLICY} write_visual={int(DESRA_WRITE_VISUAL)} preset={DESRA_FFMPEG_PRESET}"
        )

        if self.semantic_interval_txt.exists():
            eprint(f"[desra] semantic_interval_txt={self.semantic_interval_txt}")
        else:
            eprint("[desra][warn] semantic_interval_txt not found -> semantic weights default to 1.0")

        from mmseg.apis import init_model  # type: ignore

        self.model = init_model(str(self.cfg_path), str(self.ckpt_path), device=str(self.device))
        self.model.eval()

        weights_by_class = self._load_semantic_weights(self.semantic_interval_txt)
        lut = torch.ones((len(self.CLASSES),), device=self.device, dtype=torch.float32)
        for i, name in enumerate(self.CLASSES):
            v = weights_by_class.get(name)
            if v is not None:
                lut[i] = float(v)
        self.semantic_lut = lut

        self.kernel_rgb = self._make_gaussian_kernel_rgb(self.window_size, self.sigma, device=self.device)

    def _pick_ckpt_path(self) -> Path:
        env_ckpt = _env_str("DESRA_CKPT_PATH", "")
        if env_ckpt:
            p = Path(env_ckpt).resolve()
            if not p.exists():
                raise FileNotFoundError(f"DESRA_CKPT_PATH does not exist: {p}")
            return p

        if self.weights_dir.exists():
            pths = sorted(self.weights_dir.rglob("*.pth"))
            if len(pths) == 1:
                return pths[0].resolve()
            if len(pths) > 1:
                for p in pths:
                    if "segformer" in p.name.lower():
                        return p.resolve()
                raise RuntimeError(
                    f"Multiple .pth found under {self.weights_dir}. "
                    f"Set DESRA_CKPT_PATH explicitly. Candidates: {[str(x) for x in pths[:5]]}"
                )

        raise RuntimeError(
            "DESRA checkpoint not found. Either:\n"
            f"  - put a single *.pth under {self.weights_dir}\n"
            "  - or set DESRA_CKPT_PATH=/abs/path/to/checkpoint.pth"
        )

    def _pick_config_path(self) -> Path:
        env_cfg = _env_str("DESRA_CONFIG_PATH", "")
        if env_cfg:
            p = Path(env_cfg).resolve()
            if not p.exists():
                raise FileNotFoundError(f"DESRA_CONFIG_PATH does not exist: {p}")
            return p

        cfg_name = _env_str(
            "DESRA_CONFIG_NAME",
            "segformer_mit-b5_8xb2-160k_ade20k-640x640.py",
        )

        import mmseg  # type: ignore
        mmseg_root = Path(mmseg.__file__).resolve().parent

        candidates = [
            mmseg_root / ".mim" / "configs" / "segformer" / cfg_name,
            mmseg_root / "configs" / "segformer" / cfg_name,
        ]
        for c in candidates:
            if c.exists():
                return c.resolve()

        raise RuntimeError(
            "Cannot locate mmseg config inside the container.\n"
            "Tried:\n"
            + "\n".join(f"  - {x}" for x in candidates)
            + "\nFix by setting DESRA_CONFIG_PATH explicitly or ensuring mmseg package contains configs."
        )

    def _load_semantic_weights(self, path: Path) -> Dict[str, float]:
        """
        Parse:
          <class_name>--<idx>
        => w = 20 / (20 - idx)
        """
        p = Path(path)
        if not p.exists():
            return {}
        out: Dict[str, float] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "--" not in s:
                continue
            name, idx_s = s.split("--", 1)
            name = name.strip()
            idx_s = idx_s.strip()
            if not name or not idx_s:
                continue
            try:
                idx = int(idx_s)
            except Exception:
                continue
            denom = (20 - idx)
            if denom <= 0:
                continue
            out[name] = float(20.0 / float(denom))
        return out

    def _make_gaussian_kernel_rgb(self, k: int, sigma: float, *, device: torch.device) -> torch.Tensor:
        ax = torch.arange(k, device=device, dtype=torch.float32) - float(k - 1) / 2.0
        g = torch.exp(-(ax * ax) / (2.0 * float(sigma) * float(sigma)))
        g = g / g.sum()
        k2 = (g[:, None] * g[None, :]).to(dtype=torch.float32)  # [k,k]
        w = k2.view(1, 1, k, k).repeat(3, 1, 1, 1).contiguous()  # [3,1,k,k]
        return w

    @torch.no_grad()
    def infer_seg(self, img_bgr_u8: np.ndarray) -> np.ndarray:
        from mmseg.apis import inference_model  # type: ignore

        res = inference_model(self.model, img_bgr_u8)
        if isinstance(res, list):
            res = res[0]

        pred = getattr(res, "pred_sem_seg", None)
        if pred is None:
            raise RuntimeError("mmseg inference result has no pred_sem_seg")

        t = getattr(pred, "data", pred)
        if not isinstance(t, torch.Tensor):
            raise RuntimeError(f"pred_sem_seg is not a torch.Tensor: {type(t).__name__}")

        if t.ndim == 3 and t.shape[0] == 1:
            t = t[0]
        elif t.ndim != 2:
            t = t.reshape(t.shape[-2], t.shape[-1])

        return t.detach().to("cpu").to(dtype=torch.int64).numpy()

    @torch.no_grad()
    def compute_map01(self, *, sr_bgr_u8: np.ndarray, gt_bgr_u8: np.ndarray) -> np.ndarray:
        H, W = sr_bgr_u8.shape[:2]
        if H <= self.window_size or W <= self.window_size:
            raise RuntimeError(f"image too small for window_size={self.window_size}: {H}x{W}")

        seg = self.infer_seg(sr_bgr_u8)  # [H,W]

        sr = torch.from_numpy(sr_bgr_u8).to(self.device).permute(2, 0, 1).contiguous().float() / 255.0
        gt = torch.from_numpy(gt_bgr_u8).to(self.device).permute(2, 0, 1).contiguous().float() / 255.0
        sr = sr.unsqueeze(0)  # [1,3,H,W]
        gt = gt.unsqueeze(0)

        mu_sr = F.conv2d(sr, self.kernel_rgb, padding=0, groups=3)
        mu_gt = F.conv2d(gt, self.kernel_rgb, padding=0, groups=3)

        sigma_sr_sq = F.conv2d(sr * sr, self.kernel_rgb, padding=0, groups=3) - mu_sr * mu_sr
        sigma_gt_sq = F.conv2d(gt * gt, self.kernel_rgb, padding=0, groups=3) - mu_gt * mu_gt

        sigma_sr_sq = torch.clamp(sigma_sr_sq, min=0.0)
        sigma_gt_sq = torch.clamp(sigma_gt_sq, min=0.0)

        num = 2.0 * torch.sqrt(sigma_sr_sq + 1e-12) * torch.sqrt(sigma_gt_sq + 1e-12) + float(self.constant)
        den = sigma_sr_sq + sigma_gt_sq + float(self.constant)
        artifact = num / (den + 1e-12)      # [1,3,H',W']
        artifact = artifact.mean(dim=1)     # [1,H',W']

        c = int(self.crop)
        seg_crop = seg[c:-c, c:-c] if c > 0 else seg
        if seg_crop.shape[0] != int(artifact.shape[-2]) or seg_crop.shape[1] != int(artifact.shape[-1]):
            raise RuntimeError(f"shape mismatch: seg_crop={seg_crop.shape}, artifact={tuple(artifact.shape)}")

        seg_t = torch.from_numpy(seg_crop).to(self.device, dtype=torch.long)
        seg_t = torch.clamp(seg_t, 0, int(self.semantic_lut.shape[0] - 1))

        weights = self.semantic_lut[seg_t].unsqueeze(0)  # [1,H',W']
        contrast_seg = torch.clamp(artifact * weights, 0.0, 1.0)
        out = torch.clamp(1.0 - contrast_seg, 0.0, 1.0)  # [1,H',W']

        # pad back to original H,W
        out = F.pad(out.unsqueeze(1), (c, c, c, c), mode="constant", value=0.0)  # [1,1,H,W]
        return out[0, 0].detach().to("cpu").numpy().astype(np.float32)


# ----------------------------
# Compute per item
# ----------------------------

METRIC_MODE = "badness"
HIST_RANGE = (0.0, 1.0)


def compute_one_image(
    *, metric: DESRA,
    input_hash: str, rel_path: str,
    sr_path: Path, gt_path: Path,
    out_metrics_json: Path,
) -> Dict[str, Any]:
    sr = read_bgr_u8(sr_path); gt = read_bgr_u8(gt_path)
    if DESRA_SHAPE_POLICY == "strict":
        if sr.shape[:2] != gt.shape[:2]:
            raise RuntimeError(f"shape mismatch (strict): sr={sr.shape} gt={gt.shape}")
    else:
        sr, gt = center_crop_to_min(sr, gt)

    H, W = sr.shape[:2]
    x0, y0, x1, y1 = v6_spatial_bbox(H, W)
    sr_c = sr[y0:y1, x0:x1, :]
    gt_c = gt[y0:y1, x0:x1, :]

    raw = metric.compute_map01(sr_bgr_u8=sr_c, gt_bgr_u8=gt_c).astype(np.float32)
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
        metric_name="desra", metric_mode=METRIC_MODE, input_type="image",
        input_hash=input_hash, rel_path=rel_path,
        sr_path=sr_path, gt_path=gt_path,
        crop=crop, acc=acc,
        extra={
            "shape_policy": str(DESRA_SHAPE_POLICY),
            "params": {"window_size": int(metric.window_size),
                       "sigma": float(metric.sigma),
                       "constant": float(metric.constant)},
            "hist_range": list(HIST_RANGE),
        },
    )
    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj

def compute_one_video(
    *, metric: DESRA,
    input_hash: str, rel_path: str,
    sr_path: Path, gt_path: Path,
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

            if (frame_idx % int(DESRA_FRAME_STRIDE)) != 0:
                frame_idx += 1
                continue

            sr = fr1
            gt = fr2

            if DESRA_SHAPE_POLICY == "strict":
                if sr.shape[:2] != gt.shape[:2]:
                    raise RuntimeError(f"shape mismatch (strict): sr={sr.shape} gt={gt.shape}")
                if shape_meta_first is None:
                    shape_meta_first = {
                        "policy": "strict",
                        "sr_shape": list(sr.shape),
                        "gt_shape": list(gt.shape),
                        "used_shape": list(sr.shape),
                    }
            else:
                sr_shape = list(sr.shape)
                gt_shape = list(gt.shape)
                sr, gt = center_crop_to_min(sr, gt)
                if shape_meta_first is None:
                    shape_meta_first = {
                        "policy": "center_crop_to_min",
                        "sr_shape": sr_shape,
                        "gt_shape": gt_shape,
                        "used_shape": list(sr.shape),
                    }

            if bbox is None:
                H, W = sr.shape[:2]
                bbox = (*v6_spatial_bbox(H, W), H, W)

            x0, y0, x1, y1, fH, fW = bbox
            sr_c = sr[y0:y1, x0:x1, :]
            gt_c = gt[y0:y1, x0:x1, :]

            raw = metric.compute_map01(sr_bgr_u8=sr_c, gt_bgr_u8=gt_c).astype(np.float32)
            m = apply_metric_mode(raw, METRIC_MODE)
            acc.add(m)

            frame_indices.append(int(frame_idx))
            compared += 1

            if DESRA_MAX_FRAMES and compared >= int(DESRA_MAX_FRAMES):
                break

            frame_idx += 1

    finally:
        cap_sr.release()
        cap_gt.release()

    if compared <= 0:
        raise RuntimeError("no frames compared")

    x0, y0, x1, y1, fH, fW = bbox
    compared_fps = float(fps_in) / float(DESRA_FRAME_STRIDE)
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
        "frame_stride": int(DESRA_FRAME_STRIDE),
        "max_frames": int(DESRA_MAX_FRAMES),
    }

    metrics_obj = build_scores_json(
        metric_name="desra",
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
            "shape_policy": str(DESRA_SHAPE_POLICY),
            "params": {
                "window_size": int(metric.window_size),
                "sigma": float(metric.sigma),
                "constant": float(metric.constant),
            },
            "hist_range": list(HIST_RANGE),
        },
    )
    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj

# ----------------------------
# CLI
# ----------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="batch", description="desra metric batch runner (orchestrator contract).")
    ap.add_argument("--manifest", required=True, type=str, help="Path to manifest JSONL inside container.")
    ap.add_argument("--status-out", required=True, type=str, help="Path to status JSONL inside container.")
    return ap

def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    status_out_path = Path(args.status_out)

    if not manifest_path.exists():
        eprint(f"[desra][error] manifest not found: {manifest_path}")
        return 2

    ensure_parent(status_out_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = DESRA(device=device)

    n_total = n_success = n_failed = n_skipped = 0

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
                write_status(stf, ih, "failed", error=f"line {line_no}: unknown input_type={itype!r}")
                n_failed += 1
                continue

            if not sr_path_s or not gt_path_s or not json_out_s or not vis_out_s:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing required path fields")
                n_failed += 1
                continue

            sr_path = Path(sr_path_s)
            gt_path = Path(gt_path_s)
            out_json = Path(json_out_s)
            out_vis = Path(vis_out_s)

            try:
                if itype == "image":
                    _m, has_vis = compute_one_image(
                        metric=metric,
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                        out_mask_png=out_vis,
                    )
                    write_status(stf, ih, "success", has_visual=has_vis)
                    n_success += 1
                else:
                    _m, has_vis = compute_one_video(
                        metric=metric,
                        input_hash=ih,
                        rel_path=rel,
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

    eprint(f"[desra] done: total={n_total} success={n_success} skipped={n_skipped} failed={n_failed}")
    # Не валим job целиком из-за отдельных ошибок.
    return 0

def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    status_out_path = Path(args.status_out)

    if not manifest_path.exists():
        eprint(f"[desra][error] manifest not found: {manifest_path}")
        return 2

    ensure_parent(status_out_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = DESRA(device=device)

    eprint(
        f"[desra] v6_spatial_frac={V6_SPATIAL_FRAC} "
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
                if itype == "image":
                    compute_one_image(
                        metric=metric,
                        input_hash=ih,
                        rel_path=rel,
                        sr_path=sr_path,
                        gt_path=gt_path,
                        out_metrics_json=out_json,
                    )
                else:
                    compute_one_video(
                        metric=metric,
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

    eprint(f"[desra] done: total={n_total} success={n_success} skipped={n_skipped} failed={n_failed}")
    return 0

def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))

if __name__ == "__main__":
    raise SystemExit(main())