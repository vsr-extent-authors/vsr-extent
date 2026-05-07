#!/usr/bin/env python3
"""
make_paper_metric_report.py (parquet edition, metrics parquet)

Produces ONE Markdown file with only the metric numbers that actually appear
in the VSR-Extent paper.

Layout expected:
    <data-dir>/assignments.parquet
    <data-dir>/items.parquet
    <data-dir>/experts.parquet
    <metrics-parquet>   one row per metrics.json, columns:
        dataset, metric, cand, method, run, input_hash,
        frame_mean, frame_top1pct, frame_top5pct, frame_top10pct,
        frame_support_area_frac, frame_bbox_valid,
        frame_bbox_cx_rel, frame_bbox_cy_rel,
        rest_json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


# =============================================================================
# Constants
# =============================================================================

SCRIPT_VERSION = "paper-metric-report-2026-05-parquet-metrics"

HEX64_RE = re.compile(r"(?i)[0-9a-f]{64}")

EXTENT_LABELS = [
    "no_artifact",
    "persistent_small",
    "persistent_large",
    "momentary_small",
    "momentary_large",
]
EXTENT_SET = set(EXTENT_LABELS)
ANY_ARTIFACT = {
    "persistent_small", "persistent_large",
    "momentary_small", "momentary_large",
}

PAPER_METRICS = [
    "desra", "bd_jup", "ssm_jup", "ldl", "dists", "lpips", "ssim",
    "tof", "tlp", "vmaf", "dover",
]
METRIC_DISPLAY = {
    "desra": "DeSRA", "bd_jup": "BD-JUP", "ssm_jup": "SSM-JUP", "ldl": "LDL-style",
    "dists": "DISTS", "lpips": "LPIPS", "ssim": "SSIM", "tof": "tOF",
    "tlp": "tLP", "vmaf": "VMAF", "dover": "DOVER",
}

ENDPOINTS = [
    ("is_any_artifact", "Presence"),
    ("is_large", "Large"),
    ("is_persistent", "Persistent"),
]

ALL_METHODS = [
    "dove_vsr_x4", "RealBasicVSR", "RealViformer", "star_vsr", "upscale_a_video_v2",
]
LEGACY_REDS_METHODS = ["dove_vsr_x4", "star_vsr", "upscale_a_video_v2"]
V7_REDS_NEW_METHODS = ["RealBasicVSR", "RealViformer"]
V7_LDV_METHODS = ALL_METHODS

POOL_ORDER = ["v6", "v6.1", "v7", "v7.1"]
V6_V61_POOLS = ("v6", "v6.1")
V7_V71_POOLS = ("v7", "v7.1")
CONTROL_FAIL_THRESHOLD = 2

TRANSITION_METRICS = {"tof", "tlp"}
DOVER_METRICS = {"dover"}

FEATURES_FOR_METHOD_ADJUSTED = [
    "score_mean", "score_top1pct", "score_top5pct", "score_top10pct",
    "score_support_mean",
]

PAPER_PRIMARY_EXPECTED_N = 3175

PAPER_LOCATION_PAIRS: List[Tuple[str, str]] = [
    ("lpips", "ssm_jup"),
    ("ssm_jup", "desra"),
    ("dists", "ssm_jup"),
    ("ldl",   "desra"),
    ("dists", "desra"),
    ("ssim",  "bd_jup"),
]

N_TOP_REDUNDANCY = 10
N_TOP_METHOD_ADJUSTED = 10

# Per-frame columns stored in the metrics parquet.
PF_FLOAT_KEYS = [
    "frame_mean", "frame_top1pct", "frame_top5pct", "frame_top10pct",
    "frame_support_area_frac",
    "frame_bbox_cx_rel", "frame_bbox_cy_rel",
]
PF_INT_KEYS = ["frame_bbox_valid"]
_PF_ALL_KEYS = PF_FLOAT_KEYS + PF_INT_KEYS


# =============================================================================
# Small helpers
# =============================================================================

def clean(x: Any) -> str:
    return "" if x is None else str(x).strip()


def canon(x: Any) -> str:
    s = clean(x).lower().replace("-", "_").replace(" ", "_").replace("/", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def truthy(x: Any) -> bool:
    return canon(x) in {"1", "true", "yes", "y", "t"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_dataset(x: Any) -> str:
    s = clean(x).lower()
    if s == "reds":
        return "REDS"
    if s in {"ldv", "ldv3"}:
        return "LDV3"
    return clean(x)


def to_float(x: Any) -> Optional[float]:
    try:
        if x is None or (isinstance(x, str) and not x.strip()):
            return None
        f = float(x)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def to_int(x: Any) -> Optional[int]:
    try:
        if x is None or (isinstance(x, str) and not x.strip()):
            return None
        return int(float(x))
    except Exception:
        return None


def as_binary_or_none(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int) and x in {0, 1}:
        return int(x)
    s = canon(x)
    if s in {"0", "false", "no"}:
        return 0
    if s in {"1", "true", "yes"}:
        return 1
    return None


def fmean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def fstd(xs: Sequence[float]) -> Optional[float]:
    if not xs:
        return None
    if len(xs) == 1:
        return 0.0
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def fmedian(xs: Sequence[float]) -> Optional[float]:
    return statistics.median(xs) if xs else None


def percentile_sorted(sxs: Sequence[float], q: float) -> Optional[float]:
    if not sxs:
        return None
    if len(sxs) == 1:
        return sxs[0]
    q = min(1.0, max(0.0, q))
    pos = q * (len(sxs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sxs[lo]
    return sxs[lo] * (1.0 - (pos - lo)) + sxs[hi] * (pos - lo)


def floats_from_seq(x: Any) -> List[float]:
    if not isinstance(x, list):
        return []
    out = []
    for v in x:
        f = to_float(v)
        if f is not None:
            out.append(f)
    return out


def ints_from_seq(x: Any) -> List[int]:
    if not isinstance(x, list):
        return []
    out = []
    for v in x:
        iv = to_int(v)
        if iv is not None:
            out.append(iv)
    return out


def hex64_tokens(x: Any) -> List[str]:
    seen = set()
    out = []
    for h in HEX64_RE.findall(clean(x).lower()):
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def first_hex64(*xs: Any) -> str:
    for x in xs:
        hs = hex64_tokens(x)
        if hs:
            return hs[0]
    return ""


def stable_seed(base: int, *parts: Any) -> int:
    text = "::".join(clean(p) for p in parts)
    d = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(base) + int(d[:8], 16)


def loads_json(raw: Any) -> Any:
    if raw is None:
        return {}
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        if _orjson is not None:
            return _orjson.loads(bytes(raw))
        return json.loads(bytes(raw).decode("utf-8"))
    s = str(raw)
    if not s:
        return {}
    if _orjson is not None:
        return _orjson.loads(s.encode("utf-8"))
    return json.loads(s)


# =============================================================================
# Stats
# =============================================================================

def ranks(values: List[float]) -> List[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    sx = math.sqrt(sum(a * a for a in dx))
    sy = math.sqrt(sum(b * b for b in dy))
    if sx <= 0 or sy <= 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / (sx * sy)


def spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    return pearson(ranks(xs), ranks(ys))


def roc_auc(labels: List[int], scores: List[float]) -> Optional[float]:
    if len(labels) != len(scores) or len(labels) < 2:
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    rs = ranks(scores)
    sum_pos = sum(r for r, y in zip(rs, labels) if y == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_auc_ci(labels, scores, *, n_boot, seed):
    if n_boot <= 0 or len(labels) < 10 or len(labels) != len(scores):
        return None, None
    pairs = list(zip(labels, scores))
    n = len(pairs)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        ys = [p[0] for p in sample]
        ss = [p[1] for p in sample]
        a = roc_auc(ys, ss)
        if a is not None and math.isfinite(a):
            vals.append(a)
    if len(vals) < 10:
        return None, None
    vals.sort()
    lo = max(0, min(len(vals) - 1, int(0.025 * len(vals))))
    hi = max(0, min(len(vals) - 1, int(0.975 * len(vals)) - 1))
    return vals[lo], vals[hi]


# =============================================================================
# Metric timeline and feature extraction
# =============================================================================

def get_nested(obj: Any, path: List[str]) -> Any:
    cur = obj
    for p in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


def find_first_list(obj: Any, names: Iterable[str]) -> Optional[List[Any]]:
    names = list(names)
    if isinstance(obj, dict):
        for k in names:
            v = obj.get(k)
            if isinstance(v, list):
                return v
        for v in obj.values():
            f = find_first_list(v, names)
            if f is not None:
                return f
    elif isinstance(obj, list):
        if obj and isinstance(obj[0], dict):
            for v in obj:
                f = find_first_list(v, names)
                if f is not None:
                    return f
    return None


def find_list_by_paths_or_names(obj, paths, names):
    for p in paths:
        v = get_nested(obj, p)
        if isinstance(v, list):
            return v
    return find_first_list(obj, names)


def infer_n_units(pf: Dict[str, Any]) -> int:
    for k in (
        "frame_mean", "frame_peak", "frame_p90", "frame_p99",
        "frame_top1pct", "frame_top5pct", "frame_top10pct",
        "frame_entropy", "frame_support_area_frac", "frame_bbox_valid",
    ):
        v = pf.get(k)
        if isinstance(v, list):
            return len(v)
    for v in pf.values():
        if isinstance(v, list):
            return len(v)
    return 0


def normalize_pair_list(x):
    if not isinstance(x, list):
        return []
    out = []
    for v in x:
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            a = to_int(v[0])
            b = to_int(v[1])
            if a is not None and b is not None:
                out.append((a, b))
        elif isinstance(v, dict):
            a = to_int(v.get("prev"))
            b = to_int(v.get("cur"))
            if a is not None and b is not None:
                out.append((a, b))
    return out


def get_timeline(metric: str, obj, n_units: int):
    default = list(range(n_units))
    if n_units <= 0:
        return {"starts": [], "centers": [], "ends": [], "mode": "empty"}

    if metric in DOVER_METRICS:
        centers = find_list_by_paths_or_names(
            obj,
            [["extra", "window_center_frame_indices"], ["extra", "dover", "window_center_frame_indices"]],
            ["window_center_frame_indices"])
        starts = find_list_by_paths_or_names(
            obj,
            [["extra", "window_start_frame_indices"], ["extra", "dover", "window_start_frame_indices"]],
            ["window_start_frame_indices"])
        ends = find_list_by_paths_or_names(
            obj,
            [["extra", "window_end_frame_indices"], ["extra", "dover", "window_end_frame_indices"]],
            ["window_end_frame_indices"])
        c = ints_from_seq(centers) if (isinstance(centers, list) and len(centers) == n_units) else default
        s = ints_from_seq(starts) if (isinstance(starts, list) and len(starts) == n_units) else list(c)
        e = ints_from_seq(ends) if (isinstance(ends, list) and len(ends) == n_units) else list(c)
        return {"starts": s, "centers": c, "ends": e, "mode": "dover"}

    if metric in TRANSITION_METRICS:
        pairs_raw = find_list_by_paths_or_names(
            obj,
            [["extra", "transition_frame_indices"], ["extra", "transition_pairs"],
             ["extra", metric, "transition_frame_indices"], ["extra", metric, "transition_pairs"]],
            ["transition_frame_indices", "transition_pairs"])
        pairs = normalize_pair_list(pairs_raw)
        if len(pairs) == n_units:
            s = [p[0] for p in pairs]
            e = [p[1] for p in pairs]
            c = [int(round((a + b) / 2.0)) for a, b in pairs]
            return {"starts": s, "centers": c, "ends": e, "mode": "transition"}
        kept = ints_from_seq(find_list_by_paths_or_names(
            obj,
            [["extra", "kept_source_frame_indices"], ["extra", "feature_frame_indices"]],
            ["kept_source_frame_indices", "feature_frame_indices"]))
        if len(kept) == n_units + 1:
            s = kept[:-1]; e = kept[1:]
            c = [int(round((a + b) / 2.0)) for a, b in zip(s, e)]
            return {"starts": s, "centers": c, "ends": e, "mode": "transition"}
        cur = ints_from_seq(find_list_by_paths_or_names(
            obj, [["extra", "frame_indices"], ["extra", metric, "frame_indices"]], ["frame_indices"]))
        if len(cur) == n_units:
            s = [max(0, c - 1) for c in cur]; e = list(cur)
            c = [int(round((a + b) / 2.0)) for a, b in zip(s, e)]
            return {"starts": s, "centers": c, "ends": e, "mode": "transition"}
        s = list(default); e = [i + 1 for i in default]
        c = [int(round((a + b) / 2.0)) for a, b in zip(s, e)]
        return {"starts": s, "centers": c, "ends": e, "mode": "transition"}

    if metric == "vmaf":
        frames = ints_from_seq(find_list_by_paths_or_names(
            obj,
            [["extra", "vmaf_per_frame", "source_frame_indices"],
             ["extra", "vmaf_per_frame", "vmaf_frame_nums"],
             ["vmaf_per_frame", "source_frame_indices"],
             ["vmaf_per_frame", "vmaf_frame_nums"]],
            ["source_frame_indices", "vmaf_frame_nums"]))
        if len(frames) == n_units:
            return {"starts": frames, "centers": frames, "ends": frames, "mode": "frame"}
        return {"starts": default, "centers": default, "ends": default, "mode": "frame"}

    frames = ints_from_seq(find_list_by_paths_or_names(
        obj, [["extra", "frame_indices"], ["extra", metric, "frame_indices"]], ["frame_indices"]))
    if len(frames) == n_units:
        return {"starts": frames, "centers": frames, "ends": frames, "mode": "frame"}
    return {"starts": default, "centers": default, "ends": default, "mode": "frame"}


def select_units(tl, metric, start, end):
    n = len(tl["centers"])
    if n == 0:
        return []
    s = tl["starts"]; c = tl["centers"]; e = tl["ends"]
    out = []
    if metric in TRANSITION_METRICS:
        for i in range(n):
            if i < len(s) and i < len(e) and s[i] >= start and e[i] <= end:
                out.append(i)
    else:
        for i in range(n):
            if i < len(c) and start <= c[i] <= end:
                out.append(i)
    return out


def selected(arr, idx):
    n = len(arr)
    return [arr[i] for i in idx if 0 <= i < n]


def extract_features(obj, metric, start, end):
    pf = obj.get("per_frame") or {}
    n_units = infer_n_units(pf)
    tl = get_timeline(metric, obj, n_units)
    idx = select_units(tl, metric, start, end)

    means = selected(floats_from_seq(pf.get("frame_mean")), idx)
    if not means:
        raise RuntimeError("no frame_mean in window")

    top1 = selected(floats_from_seq(pf.get("frame_top1pct")), idx)
    top5 = selected(floats_from_seq(pf.get("frame_top5pct")), idx)
    top10 = selected(floats_from_seq(pf.get("frame_top10pct")), idx)
    support = selected(floats_from_seq(pf.get("frame_support_area_frac")), idx)

    bbox_valid = selected([int(v) for v in ints_from_seq(pf.get("frame_bbox_valid"))], idx)
    bbox_cx = selected(floats_from_seq(pf.get("frame_bbox_cx_rel")), idx)
    bbox_cy = selected(floats_from_seq(pf.get("frame_bbox_cy_rel")), idx)

    valid_cx = []
    valid_cy = []
    if bbox_valid:
        for j, flag in enumerate(bbox_valid):
            if flag < 1:
                continue
            if j < len(bbox_cx) and bbox_cx[j] >= 0:
                valid_cx.append(bbox_cx[j])
            if j < len(bbox_cy) and bbox_cy[j] >= 0:
                valid_cy.append(bbox_cy[j])

    return {
        "score_mean": fmean(means),
        "score_top1pct": fmean(top1) if top1 else None,
        "score_top5pct": fmean(top5) if top5 else None,
        "score_top10pct": fmean(top10) if top10 else None,
        "score_support_mean": fmean(support) if support else None,
        "score_bbox_cx_mean": fmean(valid_cx) if valid_cx else None,
        "score_bbox_cy_mean": fmean(valid_cy) if valid_cy else None,
        "_win_n": len(idx),
    }


# =============================================================================
# Parquet loading + role logic
# =============================================================================

@dataclass
class LoadedInputs:
    raw_by_pool: Dict[str, List[Dict[str, Any]]]
    catalogs: Dict[str, Dict[str, Dict[str, Any]]]
    catalog_rows: Dict[str, List[Dict[str, Any]]]
    experts: Dict[str, Dict[str, Dict[str, Any]]]


def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    scrubbed = df.astype(object).where(df.notna(), None)
    return scrubbed.to_dict("records")


def _adapt_assignment(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "INPUT:video_a":            r.get("mp4"),
        "OUTPUT:result_q1":         r.get("q1"),
        "OUTPUT:result_q2a":        r.get("q2a"),
        "OUTPUT:result_q2b":        r.get("q2b"),
        "GOLDEN:result_q1":         r.get("gold_q1"),
        "GOLDEN:result_q2a":        r.get("gold_q2a"),
        "GOLDEN:result_q2b":        r.get("gold_q2b"),
        "ASSIGNMENT:status":        "APPROVED",
        "ASSIGNMENT:assignment_id": r.get("assignment_hash"),
        "ASSIGNMENT:task_suite_id": r.get("suite_hash"),
        "ASSIGNMENT:worker_id":     r.get("worker_hash"),
        "mp4":                      r.get("mp4"),
    }


def _adapt_item(r: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(r)
    out["new_mp4"] = r.get("mp4")
    return out


def _adapt_expert(r: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(r)
    out["item_id"] = r.get("mp4")
    return out


def load_inputs(data_dir: Path) -> LoadedInputs:
    for fn in ("assignments.parquet", "items.parquet", "experts.parquet"):
        if not (data_dir / fn).exists():
            raise FileNotFoundError(f"Missing: {data_dir / fn}")

    a_df = pd.read_parquet(data_dir / "assignments.parquet")
    i_df = pd.read_parquet(data_dir / "items.parquet")
    e_df = pd.read_parquet(data_dir / "experts.parquet")

    # Assignments: only the 4 pools this script actually uses.
    raw_by_pool: Dict[str, List[Dict[str, Any]]] = {p: [] for p in POOL_ORDER}
    if not a_df.empty:
        for pool, sub in a_df.groupby("pool_id", sort=False):
            if str(pool) in raw_by_pool:
                raw_by_pool[str(pool)] = [_adapt_assignment(r) for r in _df_to_records(sub)]

    # Items: v6 and v7 (covers v6.1, v6.2, v7.1 through family key fallback).
    catalogs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    catalog_rows: Dict[str, List[Dict[str, Any]]] = {}
    if not i_df.empty:
        for pool, sub in i_df.groupby("pool_id", sort=False):
            rows = [_adapt_item(r) for r in _df_to_records(sub)]
            catalog_rows[str(pool)] = rows
            by_mp4 = {}
            for r in rows:
                m = clean(r.get("mp4"))
                if m and m not in by_mp4:
                    by_mp4[m] = r
            catalogs[str(pool)] = by_mp4

    # Experts.
    experts: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if not e_df.empty:
        for pool, sub in e_df.groupby("pool_id", sort=False):
            rows = [_adapt_expert(r) for r in _df_to_records(sub)]
            by_mp4 = {}
            for r in rows:
                m = clean(r.get("mp4"))
                if m and m not in by_mp4:
                    by_mp4[m] = r
            experts[str(pool)] = by_mp4

    return LoadedInputs(raw_by_pool, catalogs, catalog_rows, experts)


def row_has_gold(row: Dict[str, Any]) -> bool:
    return any(k.startswith("GOLDEN:") and clean(v) for k, v in row.items())


def normalize_role(x: Any) -> str:
    r = canon(x)
    if r in {"main", "task", "regular", "pool"}:
        return "main"
    if r in {"control", "gold", "golden", "honeypot"}:
        return "control"
    if r in {"instruction", "train", "training", "tutorial"}:
        return "instruction"
    return ""


def role_from_row_like(row):
    if not row:
        return ""
    cat = canon(row.get("current_category"))
    if cat in {"control", "instruction", "main"}:
        return cat
    if cat in {"potential_control", "potential_instruction", "other", "skip"}:
        return "main"
    for k in ("assigned_role", "selected_v4_role", "v7_role", "page_role",
              "item_role", "role", "type", "category"):
        rr = normalize_role(row.get(k))
        if rr:
            return rr
    for k in ("is_control", "control", "gold", "is_gold"):
        if truthy(row.get(k)):
            return "control"
    for k in ("is_instruction", "instruction", "training", "is_training"):
        if truthy(row.get(k)):
            return "instruction"
    return ""


def role_from_expert(row):
    if not row:
        return ""
    cat = canon(row.get("current_category"))
    if cat in {"control", "instruction", "main"}:
        return cat
    if truthy(row.get("manual_role_confirmed")):
        rr = normalize_role(row.get("role"))
        if rr in {"control", "instruction", "main"}:
            return rr
    if cat in {"potential_control", "potential_instruction", "other", "skip"}:
        return "main"
    if "manual_role_confirmed" in row:
        return "main"
    return role_from_row_like(row)


def decide_role(exp, fallback=""):
    r = role_from_expert(exp)
    if r:
        return r
    f = normalize_role(fallback)
    return f or "main"


def role_for_item(pool_id, mp4, row, loaded: LoadedInputs) -> str:
    if row is not None and row_has_gold(row):
        return "control"
    fam = "v6" if pool_id.startswith("v6") else "v7" if pool_id.startswith("v7") else pool_id
    exp = loaded.experts.get(fam, {}).get(mp4)
    r = role_from_expert(exp)
    if r:
        return r
    cat = loaded.catalogs.get(fam, {}).get(mp4)
    r = role_from_row_like(cat)
    return r or "main"


def catalog_mp4(row: Dict[str, Any]) -> str:
    for k in ("new_mp4", "mp4_file_name", "mp4", "file_name", "filename",
              "video", "video_a", "public_url", "item_id", "INPUT:video_a"):
        v = clean(row.get(k))
        if v:
            return v
    return ""


# =============================================================================
# Vote aggregation
# =============================================================================

def derive_extent(q1, q2a, q2b):
    q1c, q2ac, q2bc = canon(q1), canon(q2a), canon(q2b)
    if q1c == "no":
        return "no_artifact"
    if q1c == "yes" and q2ac in {"persistent", "momentary"} and q2bc in {"small", "large"}:
        return f"{q2ac}_{q2bc}"
    return ""


def output_label(row):
    return derive_extent(row.get("OUTPUT:result_q1"),
                         row.get("OUTPUT:result_q2a"),
                         row.get("OUTPUT:result_q2b"))


def gold_label(row):
    return derive_extent(row.get("GOLDEN:result_q1"),
                         row.get("GOLDEN:result_q2a"),
                         row.get("GOLDEN:result_q2b"))


def approved_rows(rows):
    return [r for r in rows if clean(r.get("ASSIGNMENT:status")) == "APPROVED"]


def is_gold_wrong(row):
    g = gold_label(row)
    if not g:
        return False, False
    return True, g != output_label(row)


def assignment_key(pool_id, row, idx):
    aid = clean(row.get("ASSIGNMENT:assignment_id"))
    tid = clean(row.get("ASSIGNMENT:task_suite_id"))
    if aid:
        return f"{pool_id}::a::{aid}"
    if tid:
        return f"{pool_id}::s::{tid}"
    return f"{pool_id}::r::{idx}"


def filter_pool(pool_id, rows_raw):
    rows = approved_rows(rows_raw)
    assigns = {}
    for i, r in enumerate(rows):
        k = assignment_key(pool_id, r, i)
        rec = assigns.setdefault(k, {"n_wrong": 0, "n_controls": 0})
        has, wrong = is_gold_wrong(r)
        if has:
            rec["n_controls"] += 1
            if wrong:
                rec["n_wrong"] += 1
    failed = {k for k, rec in assigns.items() if rec["n_wrong"] >= CONTROL_FAIL_THRESHOLD}
    kept = []
    for i, r in enumerate(rows):
        if assignment_key(pool_id, r, i) in failed:
            continue
        kept.append(dict(r))
    return kept


def deterministic_plurality(valid):
    if not valid:
        return ""
    c = Counter(valid)
    top_n = max(c.values())
    tied = sorted([lab for lab, n in c.items() if n == top_n])
    for lab in EXTENT_LABELS:
        if lab in tied:
            return lab
    return tied[0]


def _row_mp4(row):
    return clean(row.get("mp4") or row.get("INPUT:video_a"))


def aggregate_votes(loaded: LoadedInputs, cleaned_by_pool, pools, role_pool_for_all):
    by_mp4 = defaultdict(lambda: {"votes": [], "valid": [], "has_gold": False})
    for pool_id in pools:
        for r in cleaned_by_pool.get(pool_id, []):
            mp4 = _row_mp4(r)
            if not mp4:
                continue
            role = role_for_item(role_pool_for_all, mp4, r, loaded)
            if role in {"control", "instruction"}:
                continue
            b = by_mp4[mp4]
            lab = output_label(r)
            b["votes"].append(lab)
            if lab in EXTENT_SET:
                b["valid"].append(lab)
            if row_has_gold(r):
                b["has_gold"] = True
    out = {}
    for mp4, b in by_mp4.items():
        v = b["valid"]
        out[mp4] = {
            "n_valid": len(v),
            "has_gold": b["has_gold"],
            "toloka_label": deterministic_plurality(v),
            "valid": v,
        }
    return out


def project_endpoint(valid, endpoint):
    if endpoint == "is_any_artifact":
        fn = lambda lab: int(lab in ANY_ARTIFACT)
    elif endpoint == "is_large":
        fn = lambda lab: int(lab.endswith("_large"))
    elif endpoint == "is_persistent":
        fn = lambda lab: int(lab.startswith("persistent_"))
    else:
        raise ValueError(endpoint)
    vals = [fn(v) for v in valid if v in EXTENT_SET]
    if not vals:
        return None
    n1 = sum(vals); n0 = len(vals) - n1
    if n1 == n0:
        return None
    return int(n1 > n0)


# =============================================================================
# Build final subjective records
# =============================================================================

@dataclass
class SubjRec:
    mp4: str
    dataset: str
    sr_method: str
    input_hash: str
    source_set: str
    catalog_row: Dict[str, Any]
    valid: List[str]
    n_valid: int
    toloka_label: str
    any_frac: Optional[float]
    large_frac: Optional[float]
    persistent_frac: Optional[float]
    is_any_artifact: Optional[int]
    is_large: Optional[int]
    is_persistent: Optional[int]


def records_from_catalog(catalog_rows, expert_by_mp4, vote_by_mp4, source_set,
                         min_votes, dataset_filter, method_filter):
    out = []
    for cat in catalog_rows:
        mp4 = catalog_mp4(cat)
        if not mp4:
            continue
        ds = normalize_dataset(cat.get("dataset"))
        method = clean(cat.get("sr_method"))
        if ds not in dataset_filter or method not in method_filter:
            continue
        exp = expert_by_mp4.get(mp4)
        role = decide_role(exp, fallback=role_from_row_like(cat))
        if role in {"control", "instruction"}:
            continue
        v = vote_by_mp4.get(mp4)
        if not v or v["has_gold"] or v["n_valid"] < min_votes:
            continue
        label = v["toloka_label"]
        if label not in EXTENT_SET:
            continue

        input_hash = clean(cat.get("input_hash")).lower()
        if not input_hash:
            input_hash = first_hex64(
                cat.get("group_key"), cat.get("group_key_norm"),
                cat.get("clip_uid"), cat.get("new_mp4"), cat.get("mp4_file_name"),
                cat.get("public_url"), mp4,
            )

        valid = v["valid"]
        n = len(valid)
        n_any = sum(1 for x in valid if x in ANY_ARTIFACT)
        n_large = sum(1 for x in valid if x.endswith("_large"))
        n_pers = sum(1 for x in valid if x.startswith("persistent_"))

        out.append(SubjRec(
            mp4=mp4, dataset=ds, sr_method=method, input_hash=input_hash,
            source_set=source_set, catalog_row=cat,
            valid=valid, n_valid=n, toloka_label=label,
            any_frac=(n_any / n) if n else None,
            large_frac=(n_large / n) if n else None,
            persistent_frac=(n_pers / n) if n else None,
            is_any_artifact=project_endpoint(valid, "is_any_artifact"),
            is_large=project_endpoint(valid, "is_large"),
            is_persistent=project_endpoint(valid, "is_persistent"),
        ))
    return out


def build_subjective(loaded: LoadedInputs, min_votes):
    cleaned = {pid: filter_pool(pid, loaded.raw_by_pool[pid]) for pid in POOL_ORDER}
    votes_6 = aggregate_votes(loaded, cleaned, V6_V61_POOLS, "v6")
    votes_7 = aggregate_votes(loaded, cleaned, V7_V71_POOLS, "v7")

    recs = []
    recs.extend(records_from_catalog(
        loaded.catalog_rows.get("v6", []), loaded.experts.get("v6", {}), votes_6,
        "{v6, v6.1}", min_votes, {"REDS"}, set(LEGACY_REDS_METHODS)))
    recs.extend(records_from_catalog(
        loaded.catalog_rows.get("v7", []), loaded.experts.get("v7", {}), votes_7,
        "{v7, v7.1}", min_votes, {"LDV3"}, set(V7_LDV_METHODS)))
    recs.extend(records_from_catalog(
        loaded.catalog_rows.get("v7", []), loaded.experts.get("v7", {}), votes_7,
        "{v7, v7.1}", min_votes, {"REDS"}, set(V7_REDS_NEW_METHODS)))
    return recs


# =============================================================================
# Temporal window
# =============================================================================

def temporal_window(cat):
    ds = normalize_dataset(cat.get("dataset"))
    s = to_int(cat.get("temporal_start_frame"))
    e = to_int(cat.get("temporal_end_frame"))
    if s is not None and e is not None and e >= s:
        return s, e

    ef = to_int(cat.get("expected_frames"))
    efp = to_float(cat.get("expected_fps"))
    pf = to_int(cat.get("prepared_frames"))

    if ef is not None and ef > 0:
        if pf is not None and pf > 0:
            target = pf
        elif efp is not None and efp > 0:
            target = max(1, int(round(efp * 2.0)))
        elif ds == "REDS":
            target = 50
        else:
            target = None
        if target is not None:
            target = max(1, min(ef, target))
            ss = max(0, (ef - target) // 2)
            return ss, ss + target - 1

    if ds == "REDS":
        return 25, 74

    raise RuntimeError(f"Missing temporal window for non-REDS item: {cat.get('new_mp4')}")


# =============================================================================
# Metrics parquet: loading and per-row processing
# =============================================================================

def load_metrics_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Metrics parquet not found: {path}")
    df = pd.read_parquet(path)
    for c in ("dataset", "metric", "cand", "method", "run", "input_hash"):
        if c in df.columns:
            df[c] = df[c].astype(str)
    if "metric" in df.columns:
        df["metric"] = df["metric"].str.lower()
    if "input_hash" in df.columns:
        df["input_hash"] = df["input_hash"].str.lower()
    if "dataset" in df.columns:
        df["dataset"] = df["dataset"].map(normalize_dataset)
    return df


def _coerce_list(v: Any) -> Optional[List[Any]]:
    if v is None:
        return None
    if isinstance(v, list):
        return v
    # numpy arrays, pandas-backed sequences
    try:
        return list(v)
    except TypeError:
        return None


def row_to_metric_obj(row: Dict[str, Any]) -> Dict[str, Any]:
    pf: Dict[str, Any] = {}
    for k in _PF_ALL_KEYS:
        v = _coerce_list(row.get(k))
        if v is not None:
            pf[k] = v
    rj = row.get("rest_json")
    try:
        rest = loads_json(rj) if rj is not None and rj != "" else {}
    except Exception:
        rest = {}
    if not isinstance(rest, dict):
        rest = {}
    rest["per_frame"] = pf
    return rest


def process_parquet_row(row: Dict[str, Any], subj_lookup: Dict[Tuple[str, str, str], SubjRec]):
    rec = subj_lookup.get((row["dataset"], row["method"], row["input_hash"]))
    if rec is None:
        return None
    metric = row["metric"]
    try:
        start, end = temporal_window(rec.catalog_row)
        obj = row_to_metric_obj(row)
        feats = extract_features(obj, metric, start, end)
    except Exception:
        return None
    out = {
        "item_key": f"{rec.dataset}::{rec.sr_method}::{rec.input_hash}",
        "dataset": rec.dataset, "sr_method": rec.sr_method,
        "input_hash": rec.input_hash, "metric_name": metric,
        "source_set": rec.source_set, "toloka_label": rec.toloka_label,
        "n_valid_votes": rec.n_valid,
        "any_frac": rec.any_frac, "large_frac": rec.large_frac,
        "persistent_frac": rec.persistent_frac,
        "is_any_artifact": rec.is_any_artifact,
        "is_large": rec.is_large, "is_persistent": rec.is_persistent,
    }
    out.update(feats)
    return out


# =============================================================================
# Analyses
# =============================================================================

def auc_stat(rows, endpoint, feature, n_boot, seed, seed_parts):
    ss, ll = [], []
    for r in rows:
        s = to_float(r.get(feature))
        y = as_binary_or_none(r.get(endpoint))
        if s is None or y is None:
            continue
        ss.append(s); ll.append(y)
    if len(ss) < 2 or sum(ll) == 0 or sum(ll) == len(ll):
        return None
    auc = roc_auc(ll, ss)
    if auc is None:
        return None
    lo, hi = bootstrap_auc_ci(ll, ss, n_boot=n_boot, seed=stable_seed(seed, *seed_parts))
    return {"auc": auc, "ci_lo": lo, "ci_hi": hi,
            "n": len(ss), "positives": sum(ll), "negatives": len(ll) - sum(ll)}


def compute_pooled_auc(joined, n_boot, seed):
    out = {}
    for metric in PAPER_METRICS:
        mrows = [r for r in joined if r["metric_name"] == metric]
        for endpoint, _ in ENDPOINTS:
            s = auc_stat(mrows, endpoint, "score_mean", n_boot, seed, ("pooled", metric, endpoint))
            out[(metric, endpoint)] = s or {}
    return out


def compute_stratum_auc(joined, n_boot, seed):
    by_dm = defaultdict(list)
    for r in joined:
        by_dm[(r["dataset"], r["sr_method"], r["metric_name"])].append(r)
    out = {}
    for ds in ("REDS", "LDV3"):
        for method in ALL_METHODS:
            for metric in PAPER_METRICS:
                rs = by_dm.get((ds, method, metric), [])
                for endpoint, _ in ENDPOINTS:
                    s = auc_stat(rs, endpoint, "score_mean", 0, seed,
                                 ("stratum", ds, method, metric, endpoint))
                    if s:
                        out[(metric, ds, method, endpoint)] = s
    return out


def avg_within_strata(stratum, dataset_filter=None):
    out = {}
    for metric in PAPER_METRICS:
        for endpoint, _ in ENDPOINTS:
            vals = []
            for (m, ds, _method, ep), st in stratum.items():
                if m != metric or ep != endpoint:
                    continue
                if dataset_filter is not None and ds != dataset_filter:
                    continue
                v = to_float(st.get("auc"))
                if v is not None:
                    vals.append(v)
            out[(metric, endpoint)] = fmean(vals)
    return out


def compute_location_pairs(joined):
    by_item = defaultdict(dict)
    for r in joined:
        if as_binary_or_none(r.get("is_any_artifact")) != 1:
            continue
        metric = r["metric_name"]
        cx = to_float(r.get("score_bbox_cx_mean"))
        cy = to_float(r.get("score_bbox_cy_mean"))
        if cx is None or cy is None or cx < 0 or cy < 0:
            continue
        by_item[r["item_key"]][metric] = (cx, cy)

    pair_summaries = []
    for a, b in PAPER_LOCATION_PAIRS:
        dists = []
        for cent in by_item.values():
            if a in cent and b in cent:
                ax, ay = cent[a]
                bx, by = cent[b]
                dists.append(math.sqrt((ax - bx) ** 2 + (ay - by) ** 2))
        if not dists:
            continue
        sd = sorted(dists)
        pair_summaries.append({
            "metric_a": a, "metric_b": b, "n": len(dists),
            "mean": fmean(dists), "median": fmedian(dists),
            "p90": percentile_sorted(sd, 0.90),
            "p95": percentile_sorted(sd, 0.95),
            "max": sd[-1],
        })
    return pair_summaries


def compute_redundancy(joined):
    by_item = defaultdict(dict)
    for r in joined:
        v = to_float(r.get("score_mean"))
        if v is None:
            continue
        by_item[r["item_key"]][r["metric_name"]] = v
    out = []
    for i, a in enumerate(PAPER_METRICS):
        for b in PAPER_METRICS[i + 1:]:
            xs, ys = [], []
            for _, vals in by_item.items():
                if a in vals and b in vals:
                    xs.append(vals[a]); ys.append(vals[b])
            if len(xs) < 10:
                continue
            out.append({"metric_a": a, "metric_b": b, "n": len(xs),
                        "spearman": spearman(xs, ys), "pearson": pearson(xs, ys)})
    out.sort(key=lambda r: -(abs(to_float(r.get("spearman")) or 0.0)))
    return out


def compute_method_adjusted(joined):
    out = []
    for metric in PAPER_METRICS:
        mrows = [r for r in joined if r["metric_name"] == metric]
        for feat in FEATURES_FOR_METHOD_ADJUSTED:
            by_stratum = defaultdict(list)
            for r in mrows:
                x = to_float(r.get(feat))
                y = to_float(r.get("any_frac"))
                if x is None or y is None:
                    continue
                by_stratum[(r["dataset"], r["sr_method"])].append((x, y))
            rx, ry = [], []
            for pairs in by_stratum.values():
                if len(pairs) < 20:
                    continue
                xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
                mx, my = fmean(xs), fmean(ys)
                sx, sy = fstd(xs), fstd(ys)
                if sx is None or sy is None or sx <= 0 or sy <= 0:
                    continue
                for x, y in pairs:
                    rx.append((x - mx) / sx); ry.append((y - my) / sy)
            if len(rx) < 30:
                continue
            out.append({"metric_name": metric, "feature": feat, "n": len(rx),
                        "spearman": spearman(rx, ry), "pearson": pearson(rx, ry)})
    out.sort(key=lambda r: -(to_float(r.get("spearman")) or -999))
    seen = set(); deduped = []
    for r in out:
        sp = to_float(r.get("spearman"))
        if sp is None:
            continue
        key = (r["metric_name"], round(sp, 4))
        if key in seen:
            continue
        seen.add(key); deduped.append(r)
    return deduped


# =============================================================================
# Markdown
# =============================================================================

def fmt_f(x, d=3):
    f = to_float(x)
    return "-" if f is None else f"{f:.{d}f}"


def fmt_ci(stat):
    if not stat or to_float(stat.get("auc")) is None:
        return "-"
    auc = fmt_f(stat["auc"], 3)
    lo = to_float(stat.get("ci_lo")); hi = to_float(stat.get("ci_hi"))
    if lo is None or hi is None:
        return auc
    return f"{auc} [{lo:.2f}, {hi:.2f}]"


def md_tbl(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def metric_display(m):
    return METRIC_DISPLAY.get(m, m)


def build_report_md(pooled, within_all, within_reds, within_ldv,
                    location_pairs, redundancy, method_adjusted, joined_n, subj_n):
    L = []
    L.append("# VSR-Extent paper metric tables")
    L.append("")
    L.append(f"Generated: `{now_iso()}`")
    L.append(f"Script: `{SCRIPT_VERSION}`")
    L.append(f"Final primary subjective rows: {subj_n}")
    L.append(f"Joined metric rows: {joined_n}")
    L.append("")

    L.append("## Table: Metric prediction of crowd binary labels (main paper, `tab:metrics-predict`)")
    L.append("")
    headers = ["Metric",
               "Pooled Presence", "Pooled Large", "Pooled Persistent",
               "Within-strata Presence", "Within-strata Large", "Within-strata Persistent"]
    rows = []
    for m in PAPER_METRICS:
        rows.append([metric_display(m),
                     fmt_ci(pooled.get((m, "is_any_artifact"))),
                     fmt_ci(pooled.get((m, "is_large"))),
                     fmt_ci(pooled.get((m, "is_persistent"))),
                     fmt_f(within_all.get((m, "is_any_artifact")), 3),
                     fmt_f(within_all.get((m, "is_large")), 3),
                     fmt_f(within_all.get((m, "is_persistent")), 3)])
    L.append(md_tbl(headers, rows))
    L.append("")

    L.append("## Table: Within corpus/method AUCs per corpus (supplement, `tab:supp-metrics-within`)")
    L.append("")
    headers = ["Metric",
               "REDS Presence", "REDS Large", "REDS Persistent",
               "LDV3 Presence", "LDV3 Large", "LDV3 Persistent"]
    rows = []
    for m in PAPER_METRICS:
        rows.append([metric_display(m),
                     fmt_f(within_reds.get((m, "is_any_artifact")), 3),
                     fmt_f(within_reds.get((m, "is_large")), 3),
                     fmt_f(within_reds.get((m, "is_persistent")), 3),
                     fmt_f(within_ldv.get((m, "is_any_artifact")), 3),
                     fmt_f(within_ldv.get((m, "is_large")), 3),
                     fmt_f(within_ldv.get((m, "is_persistent")), 3)])
    L.append(md_tbl(headers, rows))
    L.append("")

    L.append("## Table: Retrospective metric-location disagreement (supplement, `tab:supp-location-disagreement`)")
    L.append("")
    headers = ["Metric pair", "n", "Mean dist.", "Median", "P90", "P95", "Max"]
    rows = []
    for r in location_pairs:
        rows.append([f"{metric_display(r['metric_a'])} vs. {metric_display(r['metric_b'])}",
                     r["n"], fmt_f(r["mean"], 3), fmt_f(r["median"], 3),
                     fmt_f(r["p90"], 3), fmt_f(r["p95"], 3), fmt_f(r["max"], 3)])
    L.append(md_tbl(headers, rows))
    L.append("")

    L.append("## Table: Metric redundancy for mean score aggregates (supplement, `tab:supp-metric-redundancy`)")
    L.append("")
    headers = ["Metric A", "Metric B", "n", "Spearman ρ", "Pearson r"]
    rows = []
    for r in redundancy[:N_TOP_REDUNDANCY]:
        rows.append([metric_display(r["metric_a"]), metric_display(r["metric_b"]),
                     r["n"], fmt_f(r["spearman"], 3), fmt_f(r["pearson"], 3)])
    L.append(md_tbl(headers, rows))
    L.append("")

    L.append("## Table: Top method-adjusted correlations (supplement, `tab:supp-method-adjusted-correlations`)")
    L.append("")
    headers = ["Metric", "Feature", "n", "Spearman ρ", "Pearson r"]
    rows = []
    for r in method_adjusted[:N_TOP_METHOD_ADJUSTED]:
        rows.append([metric_display(r["metric_name"]), f"`{r['feature']}`",
                     r["n"], fmt_f(r["spearman"], 3), fmt_f(r["pearson"], 3)])
    L.append(md_tbl(headers, rows))
    L.append("")

    return "\n".join(L)


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data",
                    help="Directory with assignments.parquet, items.parquet, experts.parquet.")
    ap.add_argument("--metrics-parquet", default="data/metrics.parquet",
                    help="Parquet file with one row per metrics.json.")
    ap.add_argument("--out", default="paper_metrics_report.md")
    ap.add_argument("--min-valid-votes", type=int, default=2)
    ap.add_argument("--bootstrap-samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    metrics_pq = Path(args.metrics_parquet).resolve()
    out_path = Path(args.out).resolve()

    print(f"[paths] data:           {data_dir}")
    print(f"[paths] metrics parquet:{metrics_pq}")
    print(f"[paths] out:            {out_path}")
    print(f"[orjson]                {_orjson is not None}")

    print("\n[human] loading parquet")
    loaded = load_inputs(data_dir)
    print(f"  assignments per pool: { {p: len(rs) for p, rs in loaded.raw_by_pool.items()} }")
    print(f"  items per pool:       { {p: len(rs) for p, rs in loaded.catalog_rows.items()} }")
    print(f"  experts per pool:     { {p: len(rs) for p, rs in loaded.experts.items()} }")

    print("[human] building primary subjective records")
    subj = build_subjective(loaded, args.min_valid_votes)
    print(f"  final primary subjective rows: {len(subj)} (expected {PAPER_PRIMARY_EXPECTED_N})")

    subj_lookup: Dict[Tuple[str, str, str], SubjRec] = {}
    for rec in subj:
        subj_lookup[(rec.dataset, rec.sr_method, rec.input_hash)] = rec

    print("\n[metrics] loading metrics parquet")
    t0 = time.monotonic()
    mdf = load_metrics_parquet(metrics_pq)
    print(f"  rows loaded: {len(mdf)} in {time.monotonic()-t0:.1f}s")

    # Only the metrics the paper uses.
    if "metric" in mdf.columns:
        mdf = mdf[mdf["metric"].isin(PAPER_METRICS)]
    # Pre-filter rows whose (dataset, method, input_hash) is not in the subjective set.
    keys = set(subj_lookup.keys())
    if len(mdf):
        trio = list(zip(mdf["dataset"].tolist(),
                        mdf["method"].tolist(),
                        mdf["input_hash"].tolist()))
        mask = [t in keys for t in trio]
        mdf = mdf.loc[mask].reset_index(drop=True)
    print(f"  rows after paper+subject filter: {len(mdf)}")

    print("\n[metrics] extracting features")
    t1 = time.monotonic()
    joined: List[Dict[str, Any]] = []
    records = mdf.to_dict("records")
    total = len(records)
    for i, r in enumerate(records, 1):
        out = process_parquet_row(r, subj_lookup)
        if out is not None:
            joined.append(out)
        if i % 2000 == 0 or i == total:
            el = time.monotonic() - t1
            rate = i / el if el > 0 else 0.0
            print(f"  {i}/{total} ({100*i/max(total,1):.1f}%) {rate:.0f}/s joined={len(joined)}")

    if not joined:
        print("ERROR: no joined rows.")
        return 1

    print(f"\n[join] joined rows: {len(joined)}")
    print(f"[join] unique clips: {len({r['item_key'] for r in joined})}")
    print(f"[join] rows per metric: {dict(Counter(r['metric_name'] for r in joined))}")

    print("\n[auc] pooled (with bootstrap CI)")
    pooled = compute_pooled_auc(joined, args.bootstrap_samples, args.seed)
    print("[auc] per-stratum")
    stratum = compute_stratum_auc(joined, args.bootstrap_samples, args.seed)
    print("[auc] within-strata averages")
    within_all = avg_within_strata(stratum, None)
    within_reds = avg_within_strata(stratum, "REDS")
    within_ldv = avg_within_strata(stratum, "LDV3")
    print("[loc] location disagreement pairs")
    location = compute_location_pairs(joined)
    print("[red] metric redundancy")
    redundancy = compute_redundancy(joined)
    print("[adj] method-adjusted correlations")
    method_adjusted = compute_method_adjusted(joined)

    print("\n[write] markdown")
    md = build_report_md(pooled=pooled, within_all=within_all,
                         within_reds=within_reds, within_ldv=within_ldv,
                         location_pairs=location, redundancy=redundancy,
                         method_adjusted=method_adjusted,
                         joined_n=len(joined), subj_n=len(subj))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")

    print(f"\nDone in {time.monotonic() - t0:.1f}s")
    print(f"Report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())