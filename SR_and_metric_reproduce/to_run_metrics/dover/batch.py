#!/usr/bin/env python3
"""
DOVER temporal metric adapter for SR orchestrator.

Contract:
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record:
  - input_hash: str
  - input_type: "video"
  - rel_path: str
  - sr_output_path: str
  - metric_json_path: str
  - metric_visual_path: str   # ignored; visual output disabled
  - gt_path: str              # ignored if present; DOVER is no-reference

Semantics:
  - No-reference metric: uses sr_output_path only.
  - Video-only temporal metric.
  - Spatial window: center-crop 50% x 50%.
  - Temporal windows: consecutive cropped frames, default clip_len=32.
  - Main scalar direction: higher = worse:
        overall_badness = 1 - overall_quality
  - All output data is stored in one metrics.json.
  - No mask files, no frames.jsonl, no npy/pkl side files.

Important:
  This does NOT use official DOVER spatial_temporal_view_decomposition.
  It intentionally enforces the same spatial crop policy as the other metrics
  and computes temporal DOVER scores over sliding windows of cropped frames.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# -----------------------------------------------------------------------------
# Runtime cache defaults for arbitrary docker/enroot user.
# -----------------------------------------------------------------------------
os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("TORCH_HOME", "/opt/weights/torch")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

import cv2
import numpy as np
import torch
import yaml


# =============================================================================
# v6 spatial window: center-crop 50% x 50%
# =============================================================================

V6_SPATIAL_FRAC = 0.5
V6_TEMPORAL_SEC = 2.0


def v6_spatial_bbox(
    h: int,
    w: int,
    frac: float = V6_SPATIAL_FRAC,
) -> Tuple[int, int, int, int]:
    """
    Returns (x0, y0, x1, y1) for center-crop of size:
      round(frac*w) x round(frac*h)
    """
    h = int(h)
    w = int(w)

    ch = max(1, int(round(float(frac) * h)))
    cw = max(1, int(round(float(frac) * w)))

    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)

    return x0, y0, x0 + cw, y0 + ch


def crop_hw_np(
    arr: np.ndarray,
    *,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    return arr[int(y0):int(y1), int(x0):int(x1), ...]


# =============================================================================
# Score schema helpers
# =============================================================================

SCORE_SCHEMA_VERSION = "1.0"
HIST_BINS_DEFAULT = 256
BBOX_MIN_AREA = 10


def apply_metric_mode(raw: np.ndarray, mode: str) -> np.ndarray:
    """
    Direction normalization so that higher = worse.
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
    Same scalar summaries as in other metrics.

    For DOVER, m is typically a constant map over the crop because DOVER returns
    a scalar quality score for a temporal crop/window, not a pixel-level map.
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
        entropy = (
            -float((p_nz * np.log(p_nz)).sum()) / float(math.log(n))
            if p_nz.size > 0
            else 0.0
        )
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
                bx0 = int(stats[lidx, cv2.CC_STAT_LEFT])
                by0 = int(stats[lidx, cv2.CC_STAT_TOP])
                bw = int(stats[lidx, cv2.CC_STAT_WIDTH])
                bh = int(stats[lidx, cv2.CC_STAT_HEIGHT])

                bbox_valid = 1
                cx_rel = float(bx0 + bw / 2.0) / float(W)
                cy_rel = float(by0 + bh / 2.0) / float(H)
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

        self._frame_hist_counts: List[np.ndarray] = []
        self._frame_hist_under: List[int] = []
        self._frame_hist_over: List[int] = []
        self._frame_hist_npx: List[int] = []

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
    gt_path: Optional[Path],
    crop: Dict[str, Any],
    acc: FrameScoreAccumulator,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    gt_s = str(gt_path) if gt_path else ""

    obj: Dict[str, Any] = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "metric_name": str(metric_name),
        "metric_mode": str(metric_mode),
        "input_type": str(input_type),
        "input_hash": str(input_hash),
        "rel_path": str(rel_path),
        "sr_path": str(sr_path),
        "gt_path": gt_s,
        "sr_clip_mp4": str(Path(sr_path).name),
        "gt_clip_mp4": str(Path(gt_s).name) if gt_s else "",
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


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return bool(default)

    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False

    return bool(default)


METRIC_NAME = _env_str("METRIC_NAME", "dover")

DOVER_OPT_PATH = _env_str("DOVER_OPT_PATH", "/workspace/DOVER/dover.yml")
DOVER_CKPT_PATH = _env_str("DOVER_CKPT_PATH", "/opt/weights/dover/DOVER.pth")

DOVER_FRAME_SIZE = max(1, _env_int("DOVER_FRAME_SIZE", 224))
DOVER_CLIP_LEN = max(2, _env_int("DOVER_CLIP_LEN", 32))

# Temporal window stride in sampled frames.
# 1 means score every possible sliding window.
DOVER_WINDOW_STRIDE = max(1, _env_int("DOVER_WINDOW_STRIDE", 1))

DOVER_BATCH_SIZE = max(1, _env_int("DOVER_BATCH_SIZE", 2))

# Source frame sampling. 1 means use every video frame.
DOVER_FRAME_STRIDE = max(1, _env_int("DOVER_FRAME_STRIDE", 1))

# Cap number of source frames read/used. 0 means unlimited.
DOVER_MAX_FRAMES = _env_int("DOVER_MAX_FRAMES", 0)

# Cap number of scored temporal windows. 0 means unlimited.
DOVER_MAX_WINDOWS = _env_int("DOVER_MAX_WINDOWS", 0)

DOVER_OUTPUT_ORDER = _env_str("DOVER_OUTPUT_ORDER", "aesthetic_technical").strip().lower()
if DOVER_OUTPUT_ORDER not in ("aesthetic_technical", "technical_aesthetic"):
    DOVER_OUTPUT_ORDER = "aesthetic_technical"

DOVER_USE_AMP = _env_bool("DOVER_USE_AMP", True)

# Expand scalar window score to a constant map of crop size.
DOVER_CONSTANT_CROP_MAP = _env_bool("DOVER_CONSTANT_CROP_MAP", True)

METRIC_MODE = "badness"
HIST_RANGE = (0.0, 1.0)


# =============================================================================
# Logging / IO
# =============================================================================

def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


def ensure_parent(p: Path) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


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
                raise RuntimeError(
                    f"manifest line {i}: expected object, got {type(obj).__name__}"
                )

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

    if p.endswith((".mp4", ".mkv", ".mov", ".avi", ".webm", ".mpg", ".mpeg")):
        return "video"

    if p.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")):
        return "image"

    return ""


# =============================================================================
# DOVER scoring
# =============================================================================

_DOVER_KEYS = (
    "aesthetic_raw",
    "technical_raw",
    "aesthetic_quality",
    "technical_quality",
    "overall_quality",
    "overall_badness",
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def fuse_dover_scores(
    aesthetic_raw: np.ndarray,
    technical_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Official-ish DOVER score-level fusion from evaluate_a_set_of_videos.py.

    DOVER model output convention:
      results[0] = aesthetic raw
      results[1] = technical raw

    technical normalized:
      t = (technical_raw - 0.1107) / 0.07355

    aesthetic normalized:
      a = (aesthetic_raw + 0.08285) / 0.03774

    overall:
      x = t * 0.6104 + a * 0.3896

    Returned values are qualities in [0,1], where higher = better.
    """
    aesthetic_raw = np.asarray(aesthetic_raw, dtype=np.float64)
    technical_raw = np.asarray(technical_raw, dtype=np.float64)

    t = (technical_raw - 0.1107) / 0.07355
    a = (aesthetic_raw + 0.08285) / 0.03774

    overall_logit = t * 0.6104 + a * 0.3896

    aesthetic_quality = _sigmoid_np(a)
    technical_quality = _sigmoid_np(t)
    overall_quality = _sigmoid_np(overall_logit)

    return aesthetic_quality, technical_quality, overall_quality


def empty_dover_series() -> Dict[str, list]:
    return {k: [] for k in _DOVER_KEYS}


def append_dover_series(dst: Dict[str, list], score: Dict[str, float]) -> None:
    for k in _DOVER_KEYS:
        dst[k].append(float(score[k]))


def series_stats(xs: list) -> Dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)

    if arr.size == 0:
        return {
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "std": 0.0,
        }

    return {
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p50": float(np.percentile(arr, 50.0)),
        "p90": float(np.percentile(arr, 90.0)),
        "p99": float(np.percentile(arr, 99.0)),
        "std": float(arr.std(ddof=0)),
    }


def dover_quality_scalars(pf: Dict[str, list]) -> Dict[str, Dict[str, float]]:
    return {k: series_stats(v) for k, v in pf.items()}


def make_badness_map(value: float, *, crop_h: int, crop_w: int) -> np.ndarray:
    v = float(np.clip(value, 0.0, 1.0))

    if DOVER_CONSTANT_CROP_MAP:
        return np.full(
            (max(1, int(crop_h)), max(1, int(crop_w))),
            v,
            dtype=np.float32,
        )

    return np.asarray([[v]], dtype=np.float32)


class DOVERClipMetric:
    """
    Temporal DOVER scorer.

    Input to score_clips:
      list of torch tensors, each tensor shape [3,T,H,W], pixel scale 0..255.

    Model input:
      {
        "aesthetic": [B,3,T,H,W] normalized,
        "technical": [B,3,T,H,W] normalized
      }
    """

    def __init__(self, *, device: torch.device):
        self.device = device

        self.opt_path = Path(DOVER_OPT_PATH).resolve()
        self.ckpt_path = Path(DOVER_CKPT_PATH).resolve()

        if not self.opt_path.exists():
            raise FileNotFoundError(f"DOVER opt file not found: {self.opt_path}")

        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"DOVER checkpoint not found: {self.ckpt_path}")

        with self.opt_path.open("r", encoding="utf-8") as f:
            self.opt = yaml.safe_load(f)

        if not isinstance(self.opt, dict):
            raise RuntimeError(f"invalid DOVER YAML: {self.opt_path}")

        self.frame_size = int(DOVER_FRAME_SIZE)
        self.clip_len = int(DOVER_CLIP_LEN)
        self.batch_size = int(DOVER_BATCH_SIZE)
        self.output_order = str(DOVER_OUTPUT_ORDER)
        self.use_amp = bool(DOVER_USE_AMP)

        self.mean = torch.tensor(
            [123.675, 116.28, 103.53],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1, 1)

        self.std = torch.tensor(
            [58.395, 57.12, 57.375],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1, 1)

        self.model = self._load_model()
        self.model.eval()

    def _load_model(self):
        import dover.models as models

        model_cfg = self.opt.get("model", {})
        if not isinstance(model_cfg, dict):
            raise RuntimeError("DOVER opt['model'] must be an object")

        model_type = str(model_cfg.get("type", "DOVER"))
        model_args = model_cfg.get("args", {})
        if not isinstance(model_args, dict):
            model_args = {}

        if not hasattr(models, model_type):
            raise RuntimeError(f"dover.models has no model type: {model_type!r}")

        model_cls = getattr(models, model_type)
        model = model_cls(**model_args).to(self.device)

        state = torch.load(self.ckpt_path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        if not isinstance(state, dict):
            raise RuntimeError(f"unexpected DOVER checkpoint format: {type(state).__name__}")

        fixed_state = {}
        for k, v in state.items():
            kk = str(k)
            if kk.startswith("module."):
                kk = kk[len("module."):]
            fixed_state[kk] = v

        model.load_state_dict(fixed_state, strict=True)

        eprint(
            f"[{METRIC_NAME}] loaded DOVER model={model_type} "
            f"opt={self.opt_path} ckpt={self.ckpt_path}"
        )

        return model

    def preprocess_crop_to_frame_tensor(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """
        BGR uint8 crop -> RGB float tensor [3,H,W] in pixel scale 0..255.
        Kept on CPU; moved to GPU only when forming a batch.
        """
        if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
            raise ValueError(
                f"expected BGR HxWx3 crop, got "
                f"{None if crop_bgr is None else crop_bgr.shape}"
            )

        rgb = cv2.cvtColor(crop_bgr[:, :, :3], cv2.COLOR_BGR2RGB)

        if rgb.shape[0] != self.frame_size or rgb.shape[1] != self.frame_size:
            rgb = cv2.resize(
                rgb,
                (self.frame_size, self.frame_size),
                interpolation=cv2.INTER_AREA,
            )

        t = torch.from_numpy(rgb.copy()).to(dtype=torch.float32)
        t = t.permute(2, 0, 1).contiguous()  # [3,H,W], 0..255
        return t

    @staticmethod
    def _reduce_score_tensor(y: torch.Tensor, batch_size: int) -> torch.Tensor:
        if not isinstance(y, torch.Tensor):
            y = torch.as_tensor(y)

        y = y.to(dtype=torch.float32)

        if y.ndim == 0:
            if batch_size == 1:
                return y.reshape(1)
            raise RuntimeError(
                f"scalar model output cannot be mapped to batch_size={batch_size}"
            )

        if int(y.shape[0]) == int(batch_size):
            return y.reshape(batch_size, -1).mean(dim=1)

        if int(y.numel()) == int(batch_size):
            return y.reshape(batch_size)

        raise RuntimeError(
            f"cannot reduce DOVER output shape={tuple(y.shape)} "
            f"for batch_size={batch_size}"
        )

    @torch.no_grad()
    def score_clips(self, clips: List[torch.Tensor]) -> List[Dict[str, float]]:
        """
        Score a list of temporal clips.

        Each clip:
          torch.Tensor [3,T,H,W], CPU float, pixel scale 0..255.

        Returns:
          list of dicts with DOVER raw/quality/badness values.
        """
        if not clips:
            return []

        out: List[Dict[str, float]] = []

        for start in range(0, len(clips), self.batch_size):
            chunk = clips[start:start + self.batch_size]

            x = torch.stack(chunk, dim=0).to(self.device, non_blocking=True)
            # x: [B,3,T,H,W], pixel scale 0..255
            x = (x - self.mean) / self.std

            bsz = int(x.shape[0])

            video = {
                "aesthetic": x,
                "technical": x,
            }

            amp_enabled = bool(self.use_amp and self.device.type == "cuda")

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                try:
                    scores = self.model(video, reduce_scores=False)
                except TypeError:
                    scores = self.model(video)

            if not isinstance(scores, (list, tuple)) or len(scores) < 2:
                raise RuntimeError(
                    f"DOVER model must return at least 2 outputs, got {type(scores)}"
                )

            s0 = self._reduce_score_tensor(scores[0], bsz).detach().cpu().numpy()
            s1 = self._reduce_score_tensor(scores[1], bsz).detach().cpu().numpy()

            if self.output_order == "aesthetic_technical":
                aesthetic_raw = s0
                technical_raw = s1
            else:
                technical_raw = s0
                aesthetic_raw = s1

            aesthetic_quality, technical_quality, overall_quality = fuse_dover_scores(
                aesthetic_raw,
                technical_raw,
            )

            overall_badness = 1.0 - overall_quality
            overall_badness = np.clip(overall_badness, 0.0, 1.0)

            for i in range(bsz):
                out.append(
                    {
                        "aesthetic_raw": float(aesthetic_raw[i]),
                        "technical_raw": float(technical_raw[i]),
                        "aesthetic_quality": float(aesthetic_quality[i]),
                        "technical_quality": float(technical_quality[i]),
                        "overall_quality": float(overall_quality[i]),
                        "overall_badness": float(overall_badness[i]),
                    }
                )

        return out


# =============================================================================
# Compute video
# =============================================================================

def compute_one_video(
    *,
    metric: DOVERClipMetric,
    input_hash: str,
    rel_path: str,
    sr_path: Path,
    gt_path: Optional[Path],
    out_json: Path,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(sr_path))

    if not cap.isOpened():
        raise RuntimeError(f"failed to open SR video: {sr_path}")

    fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_in <= 0:
        fps_in = 25.0

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)
    pf_dover = empty_dover_series()

    bbox: Optional[Tuple[int, int, int, int, int, int]] = None

    ring_frames: deque[torch.Tensor] = deque(maxlen=int(metric.clip_len))
    ring_indices: deque[int] = deque(maxlen=int(metric.clip_len))

    pending_clips: List[torch.Tensor] = []
    pending_meta: List[Tuple[int, int, int]] = []

    source_frame_indices: List[int] = []
    window_start_frame_indices: List[int] = []
    window_center_frame_indices: List[int] = []
    window_end_frame_indices: List[int] = []

    frame_idx = 0
    compared_source_frames = 0
    windows_seen = 0
    windows_scheduled = 0

    def flush_pending() -> None:
        nonlocal pending_clips, pending_meta

        if not pending_clips:
            return

        scores = metric.score_clips(pending_clips)

        if len(scores) != len(pending_clips):
            raise RuntimeError(
                f"internal error: scores={len(scores)} clips={len(pending_clips)}"
            )

        assert bbox is not None
        x0, y0, x1, y1, fH, fW = bbox
        crop_w = int(x1 - x0)
        crop_h = int(y1 - y0)

        for score, meta in zip(scores, pending_meta):
            ws, wc, we = meta

            append_dover_series(pf_dover, score)

            raw_map = make_badness_map(
                score["overall_badness"],
                crop_h=crop_h,
                crop_w=crop_w,
            )
            m = apply_metric_mode(raw_map, METRIC_MODE)
            acc.add(m)

            window_start_frame_indices.append(int(ws))
            window_center_frame_indices.append(int(wc))
            window_end_frame_indices.append(int(we))

        pending_clips = []
        pending_meta = []

    def schedule_clip_from_ring() -> None:
        nonlocal windows_scheduled

        if len(ring_frames) != int(metric.clip_len):
            return

        frames = list(ring_frames)
        idxs = list(ring_indices)

        clip = torch.stack(frames, dim=1).contiguous()  # [3,T,H,W]

        ws = int(idxs[0])
        wc = int(idxs[len(idxs) // 2])
        we = int(idxs[-1])

        pending_clips.append(clip)
        pending_meta.append((ws, wc, we))

        windows_scheduled += 1

    try:
        while True:
            ok, frame = cap.read()

            if not ok or frame is None:
                break

            if (frame_idx % int(DOVER_FRAME_STRIDE)) != 0:
                frame_idx += 1
                continue

            H, W = int(frame.shape[0]), int(frame.shape[1])

            if bbox is None:
                x0, y0, x1, y1 = v6_spatial_bbox(H, W)
                bbox = (x0, y0, x1, y1, H, W)

            x0, y0, x1, y1, fH, fW = bbox

            crop = crop_hw_np(frame, x0=x0, y0=y0, x1=x1, y1=y1)
            ft = metric.preprocess_crop_to_frame_tensor(crop)

            ring_frames.append(ft)
            ring_indices.append(int(frame_idx))

            source_frame_indices.append(int(frame_idx))
            compared_source_frames += 1

            if len(ring_frames) == int(metric.clip_len):
                if (windows_seen % int(DOVER_WINDOW_STRIDE)) == 0:
                    schedule_clip_from_ring()

                    if len(pending_clips) >= int(metric.batch_size):
                        flush_pending()

                    if DOVER_MAX_WINDOWS and windows_scheduled >= int(DOVER_MAX_WINDOWS):
                        frame_idx += 1
                        break

                windows_seen += 1

            if DOVER_MAX_FRAMES and compared_source_frames >= int(DOVER_MAX_FRAMES):
                frame_idx += 1
                break

            frame_idx += 1

        # Short videos: if there are fewer than clip_len sampled frames,
        # pad the final clip by repeating the last real frame.
        if compared_source_frames < 2:
            raise RuntimeError(
                f"DOVER temporal metric needs at least 2 sampled frames; got {compared_source_frames}"
            )

        if windows_scheduled == 0:
            if len(ring_frames) < 2:
                raise RuntimeError("not enough frames to create temporal DOVER clip")

            frames = list(ring_frames)
            idxs = list(ring_indices)

            while len(frames) < int(metric.clip_len):
                frames.append(frames[-1])
                idxs.append(idxs[-1])

            clip = torch.stack(frames, dim=1).contiguous()

            ws = int(idxs[0])
            # center over original available frames, not padded tail
            real_n = int(compared_source_frames)
            wc = int(list(ring_indices)[max(0, min(len(ring_indices) - 1, real_n // 2))])
            we = int(list(ring_indices)[-1])

            pending_clips.append(clip)
            pending_meta.append((ws, wc, we))
            windows_scheduled += 1

        flush_pending()

    finally:
        cap.release()

    if bbox is None:
        raise RuntimeError("no frames compared")

    if acc.n_frames <= 0:
        raise RuntimeError("no DOVER temporal windows scored")

    x0, y0, x1, y1, fH, fW = bbox

    compared_fps = float(fps_in) / float(DOVER_FRAME_STRIDE)
    score_fps_approx = float(compared_fps) / float(DOVER_WINDOW_STRIDE)

    t_end = (
        float(source_frame_indices[-1] + 1) / float(fps_in)
        if source_frame_indices
        else 0.0
    )

    crop_meta = {
        "spatial_frac": float(V6_SPATIAL_FRAC),
        "temporal_sec": 0.0,
        "temporal_mode": "sliding_window",
        "temporal_unit": "window",
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
        "t_start_sec": 0.0,
        "t_end_sec": float(t_end),
        "crop_w": int(x1 - x0),
        "crop_h": int(y1 - y0),
        # For schema compatibility: n_frames means number of scored units.
        "n_frames": int(acc.n_frames),
        "n_windows": int(acc.n_frames),
        "n_source_frames": int(compared_source_frames),
        "fps": float(score_fps_approx),
        "orig_fps": float(fps_in),
        "compared_fps": float(compared_fps),
        "score_fps_approx": float(score_fps_approx),
        "full_w": int(fW),
        "full_h": int(fH),
        "frame_stride": int(DOVER_FRAME_STRIDE),
        "max_frames": int(DOVER_MAX_FRAMES),
        "clip_len": int(metric.clip_len),
        "window_stride": int(DOVER_WINDOW_STRIDE),
        "max_windows": int(DOVER_MAX_WINDOWS),
    }

    metrics_obj = build_scores_json(
        metric_name=METRIC_NAME,
        metric_mode=METRIC_MODE,
        input_type="video",
        input_hash=input_hash,
        rel_path=rel_path,
        sr_path=sr_path,
        gt_path=gt_path,
        crop=crop_meta,
        acc=acc,
        extra={
            "dover": {
                "score_direction": "quality_higher_better",
                "main_metric": "overall_badness = 1 - overall_quality",
                "no_reference": True,
                "uses_gt": False,
                "opt_path": str(metric.opt_path),
                "ckpt_path": str(metric.ckpt_path),
                "frame_size": int(metric.frame_size),
                "clip_len": int(metric.clip_len),
                "window_stride": int(DOVER_WINDOW_STRIDE),
                "batch_size": int(metric.batch_size),
                "frame_stride": int(DOVER_FRAME_STRIDE),
                "max_frames": int(DOVER_MAX_FRAMES),
                "max_windows": int(DOVER_MAX_WINDOWS),
                "output_order": str(metric.output_order),
                "temporal_windows_from_consecutive_frames": True,
                "static_pseudo_clip": False,
                "constant_crop_map": bool(DOVER_CONSTANT_CROP_MAP),
            },
            "source_frame_indices": [int(x) for x in source_frame_indices],
            "window_start_frame_indices": [int(x) for x in window_start_frame_indices],
            "window_center_frame_indices": [int(x) for x in window_center_frame_indices],
            "window_end_frame_indices": [int(x) for x in window_end_frame_indices],
            "per_window_dover": pf_dover,
            "quality_scalars": dover_quality_scalars(pf_dover),
            "hist_range": list(HIST_RANGE),
        },
    )

    atomic_write_json(out_json, metrics_obj)
    return metrics_obj


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="batch",
        description="DOVER temporal metric batch runner for SR orchestrator.",
    )
    ap.add_argument(
        "--manifest",
        required=True,
        type=str,
        help="Path to manifest JSONL inside container.",
    )
    ap.add_argument(
        "--status-out",
        required=True,
        type=str,
        help="Path to status JSONL inside container.",
    )
    return ap


def cmd_batch(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    status_out_path = Path(args.status_out)

    if not manifest_path.exists():
        eprint(f"[{METRIC_NAME}][error] manifest not found: {manifest_path}")
        return 2

    ensure_parent(status_out_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    eprint(
        f"[{METRIC_NAME}] start "
        f"device={device} "
        f"opt={DOVER_OPT_PATH} "
        f"ckpt={DOVER_CKPT_PATH} "
        f"frame_size={DOVER_FRAME_SIZE} "
        f"clip_len={DOVER_CLIP_LEN} "
        f"window_stride={DOVER_WINDOW_STRIDE} "
        f"batch_size={DOVER_BATCH_SIZE} "
        f"frame_stride={DOVER_FRAME_STRIDE} "
        f"max_frames={DOVER_MAX_FRAMES} "
        f"max_windows={DOVER_MAX_WINDOWS} "
        f"spatial_frac={V6_SPATIAL_FRAC} "
        f"output_order={DOVER_OUTPUT_ORDER} "
        f"use_amp={int(DOVER_USE_AMP)} "
        f"constant_crop_map={int(DOVER_CONSTANT_CROP_MAP)} "
        f"visual_output=disabled"
    )

    metric = DOVERClipMetric(device=device)

    n_total = 0
    n_success = 0
    n_failed = 0

    def write_status(
        stf,
        ih: str,
        status: str,
        *,
        error: str = "",
    ) -> None:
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
            json_out_s = _get_str(rec, "metric_json_path")
            gt_path_s = _get_str(rec, "gt_path")

            # metric_visual_path intentionally ignored.
            # DOVER writes only metrics.json + status JSONL.

            if not ih:
                write_status(
                    stf,
                    ih,
                    "failed",
                    error=f"line {line_no}: missing input_hash",
                )
                n_failed += 1
                continue

            if itype != "video":
                write_status(
                    stf,
                    ih,
                    "failed",
                    error=(
                        f"line {line_no}: DOVER temporal metric supports only video; "
                        f"got input_type={itype!r}"
                    ),
                )
                n_failed += 1
                continue

            if not sr_path_s or not json_out_s:
                write_status(
                    stf,
                    ih,
                    "failed",
                    error=(
                        f"line {line_no}: missing required path fields "
                        f"(sr_output_path/metric_json_path)"
                    ),
                )
                n_failed += 1
                continue

            sr_path = Path(sr_path_s)
            out_json = Path(json_out_s)
            gt_path = Path(gt_path_s) if gt_path_s else None

            try:
                if not sr_path.exists():
                    raise FileNotFoundError(f"SR output missing: {sr_path}")

                ensure_parent(out_json)

                compute_one_video(
                    metric=metric,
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

    eprint(
        f"[{METRIC_NAME}] done: "
        f"total={n_total} success={n_success} failed={n_failed}"
    )

    # Не валим весь Slurm job из-за отдельных input failures.
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))


if __name__ == "__main__":
    raise SystemExit(main())