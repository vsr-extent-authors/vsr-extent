#!/usr/bin/env python3
"""
TLP / tLP100 metric adapter for SR orchestrator.

Contract:
  batch --manifest <JSONL> --status-out <JSONL>

Manifest record contains at least:
  - input_hash: str
  - input_type: "video"
  - rel_path: str
  - sr_output_path: str
  - gt_path: str
  - metric_json_path: str

This metric is temporal and video-only.

Definition, based on TecoGAN metrics.py tLP100:

  tLP100_t =
      abs( LPIPS(GT_{t-1}, GT_t) - LPIPS(SR_{t-1}, SR_t) ) * TLP_SCALE

Default:
  TLP_SCALE = 100.0

Important:
  - Spatial crop is v6-compatible: center 50% x 50%.
  - Temporal 2s crop is NOT applied, matching the current behavior of the other
    7 metric adapters shown in the repo.
  - FRAME_STRIDE defaults to 1.
  - MAX_FRAMES defaults to 0, meaning unlimited.
  - Since tLP is transition-based, for N compared frames it produces N-1 metric maps.

Two map modes:
  1. TLP_SPATIAL=0, default:
       Computes scalar tLP100 per transition and stores it as a constant HxW map.
       This is closest to the original TecoGAN metrics.py scalar tLP100.

  2. TLP_SPATIAL=1:
       Computes a spatial LPIPS map for GT temporal transition and SR temporal
       transition, then takes abs difference * TLP_SCALE. This gives a real
       heatmap-like 2D map, more similar to the other adapters.

Outputs:
  - metrics.json
  - status JSONL with has_visual=false

Visual mask output is intentionally disabled, matching the final active
cmd_batch style in the current metric adapters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

# Runtime cache defaults for arbitrary docker --user <uid>:<gid>.
# Must be set before importing lpips / torchvision paths.
os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("TORCH_HOME", "/opt/weights/torch")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

try:
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
except Exception:
    os.environ["XDG_CACHE_HOME"] = "/tmp/.cache"
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import lpips


# =============================================================================
# v6 window: center-crop 50% x 50% spatial
# =============================================================================

V6_SPATIAL_FRAC = 0.5
V6_TEMPORAL_SEC = 2.0


def v6_spatial_bbox(h: int, w: int, frac: float = V6_SPATIAL_FRAC) -> Tuple[int, int, int, int]:
    """
    Returns (x0, y0, x1, y1) for center crop of size:
      round(frac * w) x round(frac * h)
    """
    h = int(h)
    w = int(w)
    ch = max(1, int(round(float(frac) * h)))
    cw = max(1, int(round(float(frac) * w)))
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return x0, y0, x0 + cw, y0 + ch


def crop_hw_np(arr: np.ndarray, *, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return arr[int(y0):int(y1), int(x0):int(x1), ...]


# =============================================================================
# Scores over metric maps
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
# Env helpers / config
# =============================================================================

def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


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


METRIC_NAME = _env_str("METRIC_NAME", "tlp").strip() or "tlp"

TLP_NET = _env_str("TLP_NET", "alex").strip().lower()
if TLP_NET not in ("alex", "vgg", "squeeze"):
    TLP_NET = "alex"

# 0 = scalar tLP100, original-like. 1 = spatial heatmap tLP100.
TLP_SPATIAL = _env_bool("TLP_SPATIAL", False)

# Original TecoGAN code uses * 100.0.
TLP_SCALE = float(_env_float("TLP_SCALE", 100.0))

# If you want old metrics.py behavior closer, set TLP_CUT_FRAMES=2.
# For consistency with the other adapters, default is 0.
TLP_CUT_FRAMES = max(0, _env_int("TLP_CUT_FRAMES", 0))

TLP_FRAME_STRIDE = max(1, _env_int("TLP_FRAME_STRIDE", 1))
TLP_MAX_FRAMES = _env_int("TLP_MAX_FRAMES", 0)
if TLP_MAX_FRAMES < 0:
    TLP_MAX_FRAMES = 0

TLP_SHAPE_POLICY = _env_str("TLP_SHAPE_POLICY", "strict").strip().lower()
if TLP_SHAPE_POLICY not in ("strict", "center_crop"):
    TLP_SHAPE_POLICY = "strict"

# Histogram/range for tLP100 values.
TLP_RANGE_MIN = float(_env_float("TLP_RANGE_MIN", 0.0))
TLP_RANGE_MAX = float(_env_float("TLP_RANGE_MAX", 100.0))
if not (TLP_RANGE_MAX > TLP_RANGE_MIN):
    TLP_RANGE_MIN, TLP_RANGE_MAX = 0.0, 100.0

# Optional external LPIPS linear weights path.
# Usually not needed: lpips pip package already contains v0.1 weights.
TLP_MODEL_PATH = _env_str("TLP_MODEL_PATH", "").strip()

METRIC_MODE = "badness"
HIST_RANGE = (float(TLP_RANGE_MIN), float(TLP_RANGE_MAX))


# =============================================================================
# JSONL / FS helpers
# =============================================================================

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
# Shape / tensor helpers
# =============================================================================

def _center_crop_np(x: np.ndarray, h: int, w: int) -> np.ndarray:
    H, W = int(x.shape[0]), int(x.shape[1])
    h2 = min(int(h), H)
    w2 = min(int(w), W)
    if h2 <= 0 or w2 <= 0:
        raise ValueError("empty crop")
    y0 = max(0, (H - h2) // 2)
    x0 = max(0, (W - w2) // 2)
    return x[y0:y0 + h2, x0:x0 + w2, ...]


def match_pair_np(sr: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    sr/gt: HxWx3 BGR uint8 frames.
    """
    if sr is None or gt is None:
        raise ValueError("sr/gt frame is None")
    if sr.ndim != 3 or gt.ndim != 3 or sr.shape[2] != 3 or gt.shape[2] != 3:
        raise ValueError(f"expected HxWx3 frames, got sr={sr.shape} gt={gt.shape}")

    if TLP_SHAPE_POLICY == "strict":
        if tuple(sr.shape) != tuple(gt.shape):
            raise RuntimeError(f"shape mismatch (strict): sr={sr.shape} gt={gt.shape}")
        meta = {
            "policy": "strict",
            "sr_shape": list(map(int, sr.shape)),
            "gt_shape": list(map(int, gt.shape)),
            "used_shape": list(map(int, sr.shape)),
        }
        return sr, gt, meta

    h = min(int(sr.shape[0]), int(gt.shape[0]))
    w = min(int(sr.shape[1]), int(gt.shape[1]))
    sr2 = _center_crop_np(sr, h, w)
    gt2 = _center_crop_np(gt, h, w)
    meta2 = {
        "policy": "center_crop_to_min",
        "sr_shape": list(map(int, sr.shape)),
        "gt_shape": list(map(int, gt.shape)),
        "used_shape": list(map(int, sr2.shape)),
    }
    return sr2, gt2, meta2


def bgr_u8_to_torch_minus1_1(frame_bgr: np.ndarray, *, device: torch.device) -> torch.Tensor:
    """
    BGR uint8 HxWx3 -> RGB torch [1,3,H,W] float in [-1,1].
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("expected BGR HxWx3")
    rgb = frame_bgr[:, :, ::-1].copy()
    arr = rgb.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).to(device=device)
    t = t.permute(2, 0, 1).contiguous().unsqueeze(0)
    return t * 2.0 - 1.0


# =============================================================================
# LPIPS feature caching implementation
# =============================================================================

def _normalize_tensor(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True))
    return x / (norm + float(eps))


class TLPFeatureMetric:
    """
    Computes LPIPS-style features per frame and distances between cached features.

    This avoids recomputing features of frame t twice:
      transition t-1->t and transition t->t+1.
    """

    def __init__(self, *, device: torch.device, net: str, spatial: bool, model_path: str = ""):
        self.device = device
        self.net_name = str(net)
        self.spatial = bool(spatial)

        kwargs: Dict[str, Any] = {
            "net": self.net_name,
            "spatial": self.spatial,
        }
        if model_path:
            kwargs["model_path"] = str(model_path)

        try:
            self.lp = lpips.LPIPS(**kwargs)
        except TypeError:
            # Older lpips versions may not accept model_path.
            if model_path:
                eprint(f"[tlp][warn] installed lpips does not accept model_path={model_path!r}; using package defaults")
            self.lp = lpips.LPIPS(net=self.net_name, spatial=self.spatial)

        self.lp = self.lp.to(device)
        self.lp.eval()

        for p in self.lp.parameters():
            p.requires_grad_(False)

        if not hasattr(self.lp, "net"):
            raise RuntimeError("lpips.LPIPS object has no .net")
        if not hasattr(self.lp, "lins"):
            raise RuntimeError("lpips.LPIPS object has no .lins")

        self.lins = list(self.lp.lins)
        self.L = len(self.lins)
        if self.L <= 0:
            raise RuntimeError("lpips model has no linear layers")

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        x: [1,3,H,W] in [-1,1]
        returns normalized LPIPS feature maps.
        """
        if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 3:
            raise ValueError(f"expected [1,3,H,W], got {tuple(x.shape)}")

        z = x

        # lpips v0.1 applies scaling before backbone.
        version = str(getattr(self.lp, "version", "0.1"))
        if version == "0.1" and hasattr(self.lp, "scaling_layer"):
            z = self.lp.scaling_layer(z)

        outs = self.lp.net.forward(z)
        feats = [_normalize_tensor(o).detach() for o in outs]
        return feats

    @torch.no_grad()
    def distance_from_features(
        self,
        fa: list[torch.Tensor],
        fb: list[torch.Tensor],
        *,
        out_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Returns:
          spatial=False: [1,1,1,1]
          spatial=True : [1,1,H,W]
        """
        if len(fa) != len(fb):
            raise RuntimeError(f"feature list length mismatch: {len(fa)} vs {len(fb)}")

        H, W = int(out_hw[0]), int(out_hw[1])
        if H <= 0 or W <= 0:
            raise ValueError(f"bad out_hw={out_hw}")

        n = min(len(fa), len(fb), self.L)
        vals: list[torch.Tensor] = []

        for k in range(n):
            diff = (fa[k] - fb[k]) ** 2
            v = self.lins[k](diff)

            if self.spatial:
                v = F.interpolate(v, size=(H, W), mode="bilinear", align_corners=False)
            else:
                v = v.mean(dim=(2, 3), keepdim=True)

            vals.append(v)

        if not vals:
            raise RuntimeError("no LPIPS feature distances computed")

        out = vals[0]
        for v in vals[1:]:
            out = out + v

        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out


# =============================================================================
# Compute video
# =============================================================================

def _positive_frame_count(*caps: cv2.VideoCapture) -> int:
    vals = []
    for cap in caps:
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        except Exception:
            n = 0
        if n > 0:
            vals.append(n)
    return min(vals) if vals else 0


def compute_one_video(
    *,
    metric: TLPFeatureMetric,
    device: torch.device,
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

    n_total_known = _positive_frame_count(cap_sr, cap_gt)

    acc = FrameScoreAccumulator(hist_range=HIST_RANGE)

    shape_meta_first = None
    bbox = None

    frame_idx = 0

    prev_sr_feats: Optional[list[torch.Tensor]] = None
    prev_gt_feats: Optional[list[torch.Tensor]] = None
    prev_feature_frame_idx: Optional[int] = None

    feature_frame_indices: list[int] = []
    metric_frame_indices: list[int] = []
    transition_pairs: list[list[int]] = []

    try:
        while True:
            ok1, fr_sr = cap_sr.read()
            ok2, fr_gt = cap_gt.read()

            if not ok1 or fr_sr is None or not ok2 or fr_gt is None:
                break

            # Optional legacy-compatible frame cutting.
            if TLP_CUT_FRAMES > 0:
                if frame_idx < int(TLP_CUT_FRAMES):
                    frame_idx += 1
                    continue
                if n_total_known > 0 and frame_idx >= int(n_total_known - TLP_CUT_FRAMES):
                    frame_idx += 1
                    continue

            # Same stride semantics as other metrics:
            # process every N-th source frame.
            if (frame_idx % int(TLP_FRAME_STRIDE)) != 0:
                frame_idx += 1
                continue

            sr2, gt2, shape_meta = match_pair_np(fr_sr, fr_gt)

            if shape_meta_first is None:
                shape_meta_first = dict(shape_meta)
                H0, W0 = int(sr2.shape[0]), int(sr2.shape[1])
                x0, y0, x1, y1 = v6_spatial_bbox(H0, W0)
                bbox = (x0, y0, x1, y1, H0, W0)

            if bbox is None:
                raise RuntimeError("internal error: bbox is None")

            x0, y0, x1, y1, full_h, full_w = bbox

            sr_c = crop_hw_np(sr2, x0=x0, y0=y0, x1=x1, y1=y1)
            gt_c = crop_hw_np(gt2, x0=x0, y0=y0, x1=x1, y1=y1)

            crop_h, crop_w = int(sr_c.shape[0]), int(sr_c.shape[1])
            if crop_h <= 0 or crop_w <= 0:
                raise RuntimeError(f"empty crop at frame_idx={frame_idx}")

            sr_t = bgr_u8_to_torch_minus1_1(sr_c, device=device)
            gt_t = bgr_u8_to_torch_minus1_1(gt_c, device=device)

            cur_sr_feats = metric.features(sr_t)
            cur_gt_feats = metric.features(gt_t)

            feature_frame_indices.append(int(frame_idx))

            if prev_sr_feats is not None and prev_gt_feats is not None and prev_feature_frame_idx is not None:
                d_gt = metric.distance_from_features(
                    prev_gt_feats,
                    cur_gt_feats,
                    out_hw=(crop_h, crop_w),
                )
                d_sr = metric.distance_from_features(
                    prev_sr_feats,
                    cur_sr_feats,
                    out_hw=(crop_h, crop_w),
                )

                tlp_t = torch.abs(d_gt - d_sr) * float(TLP_SCALE)
                tlp_t = torch.nan_to_num(tlp_t, nan=0.0, posinf=0.0, neginf=0.0)

                if metric.spatial:
                    # [1,1,H,W] -> HxW
                    raw = tlp_t[0, 0].detach().cpu().numpy().astype(np.float32)
                else:
                    # Scalar transition score -> constant HxW map.
                    scalar = float(tlp_t.reshape(-1)[0].detach().cpu().item())
                    raw = np.full((crop_h, crop_w), scalar, dtype=np.float32)

                m = apply_metric_mode(raw, METRIC_MODE)
                acc.add(m)

                metric_frame_indices.append(int(frame_idx))
                transition_pairs.append([int(prev_feature_frame_idx), int(frame_idx)])

                # TLP_MAX_FRAMES limits number of produced transition maps.
                if TLP_MAX_FRAMES and acc.n_frames >= int(TLP_MAX_FRAMES):
                    break

            prev_sr_feats = cur_sr_feats
            prev_gt_feats = cur_gt_feats
            prev_feature_frame_idx = int(frame_idx)

            frame_idx += 1

    finally:
        cap_sr.release()
        cap_gt.release()

    if acc.n_frames <= 0:
        raise RuntimeError(
            "no TLP transitions computed; need at least two compared frames "
            "after cut/stride filtering"
        )

    if bbox is None:
        raise RuntimeError("internal error: bbox missing after processing")

    x0, y0, x1, y1, full_h, full_w = bbox

    compared_fps = float(fps_in) / float(TLP_FRAME_STRIDE)

    first_pair_start = int(transition_pairs[0][0]) if transition_pairs else 0
    last_pair_end = int(transition_pairs[-1][1]) + 1 if transition_pairs else 0

    crop = {
        "spatial_frac": float(V6_SPATIAL_FRAC),
        "temporal_sec": 0.0,
        "temporal_mode": "full_video_transitions",
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
        "t_start_sec": float(first_pair_start) / float(fps_in) if fps_in > 0 else 0.0,
        "t_end_sec": float(last_pair_end) / float(fps_in) if fps_in > 0 else 0.0,
        "crop_w": int(x1 - x0),
        "crop_h": int(y1 - y0),
        # Number of TLP transition maps, not number of raw video frames.
        "n_frames": int(acc.n_frames),
        "fps": float(compared_fps),
        "full_w": int(full_w),
        "full_h": int(full_h),
        "orig_fps": float(fps_in),
        "compared_fps": float(compared_fps),
        "frame_stride": int(TLP_FRAME_STRIDE),
        "max_frames": int(TLP_MAX_FRAMES),
    }

    map_kind = "spatial_tlp100_map" if metric.spatial else "constant_scalar_tlp100_map"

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
            "feature_frame_indices": [int(x) for x in feature_frame_indices],
            "frame_indices": [int(x) for x in metric_frame_indices],
            "transition_pairs": [[int(a), int(b)] for a, b in transition_pairs],
            "tlp": {
                "name": "tLP100",
                "formula": "abs(LPIPS(GT_prev,GT_cur)-LPIPS(SR_prev,SR_cur))*scale",
                "scale": float(TLP_SCALE),
                "lpips_net": str(TLP_NET),
                "spatial": bool(metric.spatial),
                "map_kind": str(map_kind),
                "features_cached_per_frame": True,
                "cut_frames": int(TLP_CUT_FRAMES),
            },
            "hist_range": list(HIST_RANGE),
            "raw_range": [float(TLP_RANGE_MIN), float(TLP_RANGE_MAX)],
        },
    )

    atomic_write_json(out_metrics_json, metrics_obj)
    return metrics_obj


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="batch", description="TLP/tLP100 metric batch runner.")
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
        f"net={TLP_NET} spatial={int(TLP_SPATIAL)} scale={TLP_SCALE} "
        f"shape_policy={TLP_SHAPE_POLICY} "
        f"frame_stride={TLP_FRAME_STRIDE} max_frames={TLP_MAX_FRAMES} "
        f"cut_frames={TLP_CUT_FRAMES} "
        f"v6_spatial_frac={V6_SPATIAL_FRAC} v6_temporal_sec={V6_TEMPORAL_SEC} "
        f"range=[{TLP_RANGE_MIN},{TLP_RANGE_MAX}] "
        f"visual_output=disabled "
        f"HOME={os.environ.get('HOME','')} "
        f"TORCH_HOME={os.environ.get('TORCH_HOME','')}"
    )

    metric = TLPFeatureMetric(
        device=device,
        net=TLP_NET,
        spatial=bool(TLP_SPATIAL),
        model_path=TLP_MODEL_PATH,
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

            # metric_visual_path intentionally ignored, like in current active adapters.

            if not ih:
                write_status(stf, ih, "failed", error=f"line {line_no}: missing input_hash")
                n_failed += 1
                continue

            if itype != "video":
                write_status(stf, ih, "skipped", error="tlp is a video-only temporal metric")
                n_skipped += 1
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

                compute_one_video(
                    metric=metric,
                    device=device,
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
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(cmd_batch(args))


if __name__ == "__main__":
    raise SystemExit(main())