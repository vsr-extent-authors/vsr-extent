#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-file Markdown reproducer for the article's human-annotation tables.

Reads from 3 anonymized parquet files produced by `convert_data.py`:
    <data-dir>/assignments.parquet
    <data-dir>/items.parquet
    <data-dir>/experts.parquet
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import zlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


# =============================================================================
# Constants
# =============================================================================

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

BBOX_LABELS = [
    "box_enough", "few_more_boxes", "distributed", "outside_box", "no_artifact",
]
BBOX_SET = set(BBOX_LABELS)
BBOX_Q1_YES = {"box_enough", "few_more_boxes", "distributed"}
BBOX_LOCALIZABLE = {"box_enough", "few_more_boxes"}
BBOX_ANY = {"box_enough", "few_more_boxes", "distributed", "outside_box"}

# (pool_id, kind) — filenames no longer needed, we read from parquet
POOL_SPECS = [
    ("v4",   "bbox"),
    ("v5",   "extent"),
    ("v5.1", "extent"),
    ("v6",   "extent"),
    ("v6.1", "extent"),
    ("v6.2", "extent"),
    ("v7",   "extent"),
    ("v7.1", "extent"),
]

POOL_LABEL = {
    "v4":   "Historical bbox pilot",
    "v5":   "Center-crop pilot screening",
    "v5.1": "Center-crop pilot top-up",
    "v6":   "Initial REDS screening",
    "v6.1": "Initial REDS top-up",
    "v6.2": "Clean-tier validation",
    "v7":   "Extension screening",
    "v7.1": "Extension top-up",
}

CONTROL_FAIL_THRESHOLD = {
    "v4": 1,
    "v5": 2, "v5.1": 2,
    "v6": 2, "v6.1": 2, "v6.2": 2,
    "v7": 2, "v7.1": 2,
}

LEGACY_REDS_METHODS = ["dove_vsr_x4", "star_vsr", "upscale_a_video_v2"]
NEW_REDS_METHODS = ["RealBasicVSR", "RealViformer"]
ALL_METHODS = [
    "RealBasicVSR", "RealViformer",
    "dove_vsr_x4", "star_vsr", "upscale_a_video_v2",
]

METHOD_PAPER_NAME = {
    "dove_vsr_x4":        "DOVE",
    "star_vsr":           "STAR",
    "upscale_a_video_v2": "Upscale-A-Video",
    "RealBasicVSR":       "RealBasicVSR",
    "RealViformer":       "RealViformer",
}

CORPUS_ORDER = {"REDS": 0, "LDV3": 1}

ENDPOINTS = ["any", "large", "persistent"]
CONSENSUS_THRESHOLDS = [0.50, 0.60, 2.0 / 3.0, 0.75, 0.80]
BONFERRONI_ALPHA = 0.005
FINAL_K = 15
FINAL_K_MIN = 15


# =============================================================================
# Small helpers
# =============================================================================

def clean(value: Any) -> str:
    return str(value or "").strip() if value is not None else ""


def canon(value: Any) -> str:
    s = clean(value).lower().replace("-", "_").replace(" ", "_").replace("/", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def truthy(value: Any) -> bool:
    return canon(value) in {"1", "true", "yes", "y", "t"}


def normalize_dataset(value: Any) -> str:
    s = clean(value).lower()
    if s == "reds":
        return "REDS"
    if s in {"ldv", "ldv3"}:
        return "LDV3"
    return clean(value)


def method_name(method_id: Any) -> str:
    return METHOD_PAPER_NAME.get(clean(method_id), clean(method_id))


def corpus_sort_key(dataset: Any) -> Tuple[int, str]:
    s = clean(dataset)
    return (CORPUS_ORDER.get(s, 999), s)


def try_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        f = float(value)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def as_binary(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in {0, 1}:
        return int(value)
    s = canon(value)
    if s in {"0", "false", "no"}:
        return 0
    if s in {"none", "nan", "tie", "missing"}:
        return None
    if s in {"1", "true", "yes"}:
        return 1
    f = try_float(value)
    return int(f) if f is not None and f in {0.0, 1.0} else None


def median_or_none(values: Sequence[Any]) -> Optional[float]:
    nums = [try_float(x) for x in values]
    nums = [x for x in nums if x is not None]
    return float(statistics.median(nums)) if nums else None


def quantile_or_none(values: Sequence[float], q: float) -> Optional[float]:
    v = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    q = max(0.0, min(1.0, float(q)))
    pos = (len(v) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return v[lo]
    w = pos - lo
    return v[lo] * (1 - w) + v[hi] * w


def min_median_max(values: Sequence[Any]) -> str:
    nums = [try_float(x) for x in values]
    nums = [x for x in nums if x is not None]
    if not nums:
        return "-"
    mn, mx = min(nums), max(nums)
    mn = int(mn) if float(mn).is_integer() else mn
    mx = int(mx) if float(mx).is_integer() else mx
    return f"{mn} / {fmt(statistics.median(nums), 1)} / {mx}"


def stable_seed(base_seed: int, key: str) -> int:
    return int(base_seed) + int(zlib.crc32(key.encode("utf-8")))


def assignment_duration_min(row: Dict[str, Any]) -> Optional[float]:
    """Reads the precomputed `duration_min` field from parquet adapter."""
    dm = row.get("duration_min")
    if dm is None:
        return None
    try:
        f = float(dm)
    except Exception:
        return None
    return f if math.isfinite(f) and f > 0 else None


# =============================================================================
# Formatting
# =============================================================================

def fmt(value: Any, n: int = 3) -> str:
    if value is None:
        return "-"
    try:
        f = float(value)
        return f"{f:.{n}f}" if math.isfinite(f) else "-"
    except Exception:
        return str(value) if value else "-"


def pct(k: int, n: int, d: int = 1) -> str:
    return f"{100.0 * k / n:.{d}f}%" if n > 0 else "-"


def pct_float(x: Optional[float], d: int = 1) -> str:
    if x is None:
        return "-"
    f = float(x)
    return f"{100.0 * f:.{d}f}%" if math.isfinite(f) else "-"


def fmt_ci(lo: Any, hi: Any, n: int = 2) -> str:
    if lo is None or hi is None:
        return "-"
    return f"[{fmt(lo, n)}, {fmt(hi, n)}]"


def fmt_percent_ci(lo: Any, hi: Any, n: int = 1) -> str:
    if lo is None or hi is None:
        return "-"
    return f"[{100.0 * float(lo):.{n}f}%, {100.0 * float(hi):.{n}f}%]"


def fmt_p_value(p: Optional[float]) -> str:
    if p is None:
        return "-"
    pp = float(p)
    if not math.isfinite(pp):
        return "-"
    if pp < 1e-4:
        return "<1e-4"
    if pp < 1e-3:
        return f"{pp:.1e}"
    return f"{pp:.4f}"


def md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = [
        "| " + " | ".join(md_escape(h) for h in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(c) for c in row) + " |")
    return "\n".join(lines)


# =============================================================================
# Parquet I/O
# =============================================================================

def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame with nullable dtypes into records with Python None."""
    if df.empty:
        return []
    scrubbed = df.astype(object).where(df.notna(), None)
    return scrubbed.to_dict("records")


def _adapt_assignment(r: Dict[str, Any]) -> Dict[str, Any]:
    """Map parquet assignment row to legacy-field dict used by analysis code."""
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
        # Keep raw parquet fields too, so helpers like assignment_duration_min
        # and catalog_mp4 find what they need without extra plumbing.
        "mp4":                      r.get("mp4"),
        "duration_min":             r.get("duration_min"),
    }


def _adapt_item(r: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(r)
    # Alias mp4 so the legacy catalog_mp4() fallback chain finds it.
    out["new_mp4"] = r.get("mp4")
    return out


def _adapt_expert(r: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(r)
    out["item_id"] = r.get("mp4")
    return out


def load_inputs(data_dir: Path) -> Dict[str, Any]:
    a_df = pd.read_parquet(data_dir / "assignments.parquet")
    i_df = pd.read_parquet(data_dir / "items.parquet")
    e_df = pd.read_parquet(data_dir / "experts.parquet")

    # --- Assignments: split by pool, adapt each row.
    raw_by_pool: Dict[str, List[Dict[str, Any]]] = {}
    if not a_df.empty:
        for pool, sub in a_df.groupby("pool_id", sort=False):
            raw_by_pool[str(pool)] = [_adapt_assignment(r) for r in _df_to_records(sub)]
    # Ensure every expected pool exists (maybe empty).
    for pool_id, _ in POOL_SPECS:
        raw_by_pool.setdefault(pool_id, [])

    # --- Items: split by pool; catalogs[pool] is mp4->row, catalog_rows[pool] is list.
    catalogs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    catalog_rows: Dict[str, List[Dict[str, Any]]] = {}
    if not i_df.empty:
        for pool, sub in i_df.groupby("pool_id", sort=False):
            rows = [_adapt_item(r) for r in _df_to_records(sub)]
            catalog_rows[str(pool)] = rows
            by_mp4: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                m = clean(r.get("mp4"))
                if m and m not in by_mp4:
                    by_mp4[m] = r
            catalogs[str(pool)] = by_mp4

    # --- Experts: pool -> mp4 -> row.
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

    # Pageplan data was merged into items.parquet; keep an empty dict so
    # resolve_role's (now vestigial) pageplan lookup is a no-op.
    pageplans: Dict[str, Dict[str, Dict[str, Any]]] = {"v4": {}}

    return {
        "raw_by_pool": raw_by_pool,
        "catalogs": catalogs,
        "catalog_rows": catalog_rows,
        "experts": experts,
        "pageplans": pageplans,
    }


# Used by analysis code to locate mp4 on item/expert rows. Works unchanged
# because _adapt_item aliases mp4 as new_mp4.
def catalog_mp4(row: Dict[str, Any]) -> str:
    for key in ("new_mp4", "mp4_file_name", "mp4", "file_name", "filename",
                "video", "video_a", "public_url", "item_id", "INPUT:video_a"):
        v = clean(row.get(key))
        if v:
            return v  # already a basename in parquet-sourced rows
    return ""


# =============================================================================
# Roles
# =============================================================================

def row_has_gold(row: Dict[str, Any]) -> bool:
    return any(k.startswith("GOLDEN:") and clean(v) for k, v in row.items())


def normalize_role(value: Any) -> str:
    r = canon(value)
    if r in {"main", "task", "regular", "pool"}:
        return "main"
    if r in {"control", "gold", "golden", "honeypot"}:
        return "control"
    if r in {"instruction", "train", "training", "tutorial"}:
        return "instruction"
    return ""


def role_from_row(row: Optional[Dict[str, Any]]) -> str:
    if not row:
        return ""
    cat = canon(row.get("current_category"))
    if cat in {"control", "instruction", "main"}:
        return cat
    if cat in {"potential_control", "potential_instruction", "other", "skip"}:
        return "main"
    for key in ("assigned_role", "selected_v4_role", "v7_role", "page_role",
                "item_role", "role", "type", "category"):
        r = normalize_role(row.get(key))
        if r:
            return r
    for key in ("is_control", "control", "gold", "is_gold"):
        if truthy(row.get(key)):
            return "control"
    for key in ("is_instruction", "instruction", "training", "is_training"):
        if truthy(row.get(key)):
            return "instruction"
    return ""


def role_from_expert(row: Optional[Dict[str, Any]]) -> str:
    if not row:
        return ""
    cat = canon(row.get("current_category"))
    if cat in {"control", "instruction", "main"}:
        return cat
    if truthy(row.get("manual_role_confirmed")):
        r = normalize_role(row.get("role"))
        if r in {"control", "instruction", "main"}:
            return r
    if cat in {"potential_control", "potential_instruction", "other", "skip"}:
        return "main"
    if "manual_role_confirmed" in row:
        return "main"
    return role_from_row(row)


def pool_family(pool_id: str) -> str:
    if pool_id == "v5.1":
        return "v5.1"
    if pool_id.startswith("v5"):
        return "v5"
    if pool_id.startswith("v6"):
        return "v6"
    if pool_id.startswith("v7"):
        return "v7"
    if pool_id.startswith("v4"):
        return "v4"
    return pool_id


def family_key(pool_id: str, mapping: Dict[str, Any]) -> str:
    if pool_id in mapping:
        return pool_id
    fam = pool_family(pool_id)
    return fam if fam in mapping else pool_id


def resolve_role(pool_id: str, mp4: str, row: Optional[Dict[str, Any]],
                 loaded: Dict[str, Any]) -> str:
    if row is not None and row_has_gold(row):
        return "control"
    experts = loaded["experts"]
    catalogs = loaded["catalogs"]
    pageplans = loaded["pageplans"]

    r = role_from_expert(experts.get(family_key(pool_id, experts), {}).get(mp4))
    if r:
        return r
    r = role_from_row(catalogs.get(family_key(pool_id, catalogs), {}).get(mp4))
    if r:
        return r
    r = role_from_row(pageplans.get(family_key(pool_id, pageplans), {}).get(mp4))
    return r or "main"


# =============================================================================
# Label derivation and endpoint projection
# =============================================================================

def derive_extent_label(q1: Any, q2a: Any, q2b: Any) -> str:
    q1c, q2ac, q2bc = canon(q1), canon(q2a), canon(q2b)
    if q1c == "no":
        return "no_artifact"
    if q1c == "yes" and q2ac in {"persistent", "momentary"} and q2bc in {"small", "large"}:
        return f"{q2ac}_{q2bc}"
    return ""


def derive_bbox_label(q1: Any, q2a: Any, q2b: Any) -> str:
    q1c, q2ac, q2bc = canon(q1), canon(q2a), canon(q2b)
    if q1c == "yes":
        return q2ac if q2ac in BBOX_Q1_YES else ""
    if q1c == "no":
        if q2bc in {"outside_yes", "outside_box", "artifact_outside"}:
            return "outside_box"
        if q2bc in {"outside_no", "no_artifact", "no_artifacts", "clean", "none"}:
            return "no_artifact"
    return ""


def row_output_label(row: Dict[str, Any], kind: str) -> str:
    deriver = derive_extent_label if kind == "extent" else derive_bbox_label
    return deriver(
        row.get("OUTPUT:result_q1", ""),
        row.get("OUTPUT:result_q2a", ""),
        row.get("OUTPUT:result_q2b", ""),
    )


def row_gold_label(row: Dict[str, Any], kind: str) -> str:
    deriver = derive_extent_label if kind == "extent" else derive_bbox_label
    return deriver(
        row.get("GOLDEN:result_q1", ""),
        row.get("GOLDEN:result_q2a", ""),
        row.get("GOLDEN:result_q2b", ""),
    )


def label_is_any(label: str) -> int:
    return int(clean(label) in ANY_ARTIFACT)


def label_is_large(label: str) -> int:
    return int(clean(label).endswith("_large"))


def label_is_persistent(label: str) -> int:
    return int(clean(label).startswith("persistent_"))


def endpoint_key_title(endpoint: str) -> Tuple[str, str]:
    e = canon(endpoint)
    if e in {"any", "artifact", "artifact_presence", "is_any_artifact"}:
        return "is_any_artifact", "artifact presence"
    if e in {"large", "large_vs_rest", "is_large"}:
        return "is_large", "large-vs-rest"
    if e in {"persistent", "persistent_vs_rest", "is_persistent"}:
        return "is_persistent", "persistent-vs-rest"
    raise ValueError(endpoint)


def endpoint_from_label(label: str, endpoint: str) -> int:
    key, _ = endpoint_key_title(endpoint)
    return {
        "is_any_artifact": label_is_any,
        "is_large": label_is_large,
        "is_persistent": label_is_persistent,
    }[key](label)


def projected_endpoint(votes: Sequence[str], endpoint: str) -> Tuple[Optional[int], str]:
    vals = [endpoint_from_label(v, endpoint) for v in votes if clean(v) in EXTENT_SET]
    if not vals:
        return None, "no_valid_votes"
    n1 = sum(vals)
    n0 = len(vals) - n1
    if n1 == n0:
        return None, "tie"
    return int(n1 > n0), "ok"


def deterministic_plurality(
    labels: Sequence[str], label_order: Optional[Sequence[str]] = None,
) -> Tuple[str, int, bool, List[str]]:
    vals = [clean(x) for x in labels if clean(x)]
    if not vals:
        return "", 0, False, []
    counts = Counter(vals)
    top = max(counts.values())
    tied = sorted([lab for lab, n in counts.items() if n == top])
    order = list(label_order) if label_order else sorted(counts.keys())
    for lab in order:
        if lab in tied:
            return lab, top, len(tied) > 1, tied
    return tied[0], top, len(tied) > 1, tied


def label_order_for(valid: Sequence[str]) -> List[str]:
    s = set(valid)
    if s and s.issubset(EXTENT_SET):
        return list(EXTENT_LABELS)
    if s and s.issubset(BBOX_SET):
        return list(BBOX_LABELS)
    return sorted(s)


def majority_label(labels: List[str]) -> str:
    if not labels:
        return ""
    lab, _, _, _ = deterministic_plurality(labels, label_order_for(labels))
    return lab


# =============================================================================
# Assignment-level hidden-control filter
# =============================================================================

def approved_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Parquet-sourced rows are already filtered to APPROVED; adapter marks
    # the field explicitly so this remains a safety no-op.
    return [r for r in rows if clean(r.get("ASSIGNMENT:status")) == "APPROVED"]


def assignment_key(pool_id: str, row: Dict[str, Any], row_idx: int) -> str:
    assignment_id = clean(row.get("ASSIGNMENT:assignment_id"))
    task_suite_id = clean(row.get("ASSIGNMENT:task_suite_id"))
    if assignment_id:
        return f"{pool_id}::a::{assignment_id}"
    if task_suite_id:
        return f"{pool_id}::s::{task_suite_id}"
    return f"{pool_id}::r::{row_idx}"


def filter_pool(
    pool_id: str, rows: List[Dict[str, Any]], kind: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    approved = approved_rows(rows)
    assignments: Dict[str, Dict[str, int]] = {}
    for row_idx, row in enumerate(approved):
        k = assignment_key(pool_id, row, row_idx)
        assignments.setdefault(k, {"wrong": 0})
        gold = row_gold_label(row, kind)
        if gold and gold != row_output_label(row, kind):
            assignments[k]["wrong"] += 1

    threshold = CONTROL_FAIL_THRESHOLD[pool_id]
    failed = {k for k, v in assignments.items() if v["wrong"] >= threshold}

    retained = []
    removed = 0
    for row_idx, row in enumerate(approved):
        if assignment_key(pool_id, row, row_idx) in failed:
            removed += 1
            continue
        retained.append(dict(row))

    meta = {
        "pool": pool_id,
        "approved_rows": len(approved),
        "approved_assignments": len(assignments),
        "fail_threshold": threshold,
        "failed_assignments": len(failed),
        "rows_removed": removed,
        "rows_after": len(retained),
    }
    return retained, meta


def filter_all_pools(
    raw_by_pool: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any], Dict[str, int]]:
    cleaned: Dict[str, List[Dict[str, Any]]] = {}
    meta_by_pool: Dict[str, Any] = {}
    totals = {
        "approved_rows": 0, "approved_assignments": 0,
        "failed_assignments": 0, "rows_removed": 0, "rows_after": 0,
    }
    for pool_id, kind in POOL_SPECS:
        cl, meta = filter_pool(pool_id, raw_by_pool[pool_id], kind)
        cleaned[pool_id] = cl
        meta_by_pool[pool_id] = meta
        for key in totals:
            totals[key] += meta[key]
    return cleaned, meta_by_pool, totals


# =============================================================================
# Vote aggregation
# =============================================================================

def empty_bucket() -> Dict[str, Any]:
    return {
        "votes": [], "valid": [], "workers": [],
        "has_gold": False, "gold_label": "",
    }


def add_row(bucket: Dict[str, Any], row: Dict[str, Any], kind: str) -> None:
    label = row_output_label(row, kind)
    bucket["votes"].append(label)
    bucket["workers"].append(clean(row.get("ASSIGNMENT:worker_id")))
    valid_set = EXTENT_SET if kind == "extent" else BBOX_SET
    if label in valid_set:
        bucket["valid"].append(label)
    if row_has_gold(row):
        bucket["has_gold"] = True
        gold = row_gold_label(row, kind)
        if gold:
            bucket["gold_label"] = gold


def finalize_bucket(bucket: Dict[str, Any]) -> None:
    valid = bucket.get("valid", [])
    bucket["n_total"] = len(bucket.get("votes", []))
    bucket["n_valid"] = len(valid)
    if valid:
        order = label_order_for(valid)
        top_label, top_n, tied, tie_labels = deterministic_plurality(valid, order)
        bucket["label_counts"] = dict(Counter(valid))
        bucket["toloka_label"] = top_label
        bucket["top_votes"] = top_n
        bucket["consensus"] = top_n / len(valid)
        bucket["tied"] = bool(tied)
        bucket["tie_labels"] = list(tie_labels)
    else:
        bucket["label_counts"] = {}
        bucket["toloka_label"] = ""
        bucket["top_votes"] = 0
        bucket["consensus"] = 0.0
        bucket["tied"] = False
        bucket["tie_labels"] = []
    if all(x in EXTENT_SET for x in valid):
        bucket["n_any"] = sum(1 for x in valid if x in ANY_ARTIFACT)
        bucket["n_no"] = sum(1 for x in valid if x == "no_artifact")
        bucket["n_large"] = sum(1 for x in valid if x.endswith("_large"))
        bucket["n_persistent"] = sum(1 for x in valid if x.startswith("persistent_"))


def merge_buckets(*buckets: Dict[str, Any]) -> Dict[str, Any]:
    merged = empty_bucket()
    for b in buckets:
        merged["votes"].extend(b.get("votes", []))
        merged["valid"].extend(b.get("valid", []))
        merged["workers"].extend(b.get("workers", []))
        merged["has_gold"] = merged["has_gold"] or b.get("has_gold", False)
        if b.get("gold_label"):
            merged["gold_label"] = b["gold_label"]
    finalize_bucket(merged)
    return merged


def _row_mp4(row: Dict[str, Any]) -> str:
    """Return the mp4 identifier for an assignment row (adapter-aware)."""
    return clean(row.get("mp4") or row.get("INPUT:video_a"))


def aggregate_by_mp4(
    cleaned: Dict[str, List[Dict[str, Any]]],
    pools: Sequence[str],
    kind: str,
    loaded: Dict[str, Any],
    role_pool: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    by_mp4: Dict[str, Dict[str, Any]] = defaultdict(empty_bucket)
    for pool_id in pools:
        for row in cleaned.get(pool_id, []):
            mp4 = _row_mp4(row)
            if not mp4:
                continue
            pool_for_role = role_pool or pool_id
            if resolve_role(pool_for_role, mp4, row, loaded) in {"control", "instruction"}:
                continue
            add_row(by_mp4[mp4], row, kind)
    result = {}
    for mp4, bucket in by_mp4.items():
        finalize_bucket(bucket)
        result[mp4] = bucket
    return result


def aggregate_by_pool_mp4(
    cleaned: Dict[str, List[Dict[str, Any]]],
    pools: Sequence[str],
    kind: str,
    loaded: Dict[str, Any],
    role_pool: Optional[str] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(empty_bucket)
    for pool_id in pools:
        for row in cleaned.get(pool_id, []):
            mp4 = _row_mp4(row)
            if not mp4:
                continue
            pool_for_role = role_pool or pool_id
            if resolve_role(pool_for_role, mp4, row, loaded) in {"control", "instruction"}:
                continue
            add_row(by_key[(pool_id, mp4)], row, kind)
    result = {}
    for key, bucket in by_key.items():
        finalize_bucket(bucket)
        result[key] = bucket
    return result


# =============================================================================
# Reliability statistics
# =============================================================================

def pairwise_agreement(items_votes: List[List[str]]) -> Optional[float]:
    agreements = []
    for votes in items_votes:
        n = len(votes)
        if n < 2:
            continue
        counts = Counter(votes)
        same = sum(k * (k - 1) // 2 for k in counts.values())
        denom = n * (n - 1) // 2
        if denom > 0:
            agreements.append(same / denom)
    return sum(agreements) / len(agreements) if agreements else None


def krippendorff_alpha(items_votes, labels):
    if not labels:
        return None, 0
    idx = {lab: i for i, lab in enumerate(labels)}
    L = len(labels)
    observed = [[0.0] * L for _ in range(L)]
    n_used = 0
    for votes in items_votes:
        m = len(votes)
        if m < 2:
            continue
        n_used += 1
        counts = Counter(votes)
        for c1, n1 in counts.items():
            if c1 not in idx:
                continue
            for c2, n2 in counts.items():
                if c2 not in idx:
                    continue
                if c1 == c2:
                    observed[idx[c1]][idx[c2]] += n1 * (n1 - 1) / (m - 1)
                else:
                    observed[idx[c1]][idx[c2]] += n1 * n2 / (m - 1)
    n_c = [sum(observed[i]) for i in range(L)]
    n_total = sum(n_c)
    if n_total < 2:
        return None, n_used
    Do = sum(observed[i][j] for i in range(L) for j in range(L) if i != j)
    De = sum(n_c[i] * n_c[j] for i in range(L) for j in range(L) if i != j) / (n_total - 1)
    return (1 - Do / De, n_used) if De > 0 else (None, n_used)


def gwet_ac1(items_votes, labels):
    if not labels or len(labels) < 2:
        return None, 0
    q = len(labels)
    per_item_agreement = []
    total_by_cat: Counter = Counter()
    total = 0
    for votes in items_votes:
        m = len(votes)
        if m < 2:
            continue
        counts = Counter(votes)
        same_ordered = sum(n * (n - 1) for n in counts.values())
        per_item_agreement.append(same_ordered / (m * (m - 1)))
        for v in votes:
            total_by_cat[v] += 1
            total += 1
    if not per_item_agreement or total == 0:
        return None, 0
    Pa = sum(per_item_agreement) / len(per_item_agreement)
    pi = {lab: total_by_cat[lab] / total for lab in labels}
    Pe = sum(pi[lab] * (1 - pi[lab]) for lab in labels) / (q - 1)
    return ((Pa - Pe) / (1 - Pe), len(per_item_agreement)) if Pe < 1 else (None, len(per_item_agreement))


def bootstrap_alpha_ci(items_votes, labels, n_boot, seed):
    n = len(items_votes)
    if n < 10 or n_boot <= 0:
        return None, None
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sample = [items_votes[rng.randrange(n)] for _ in range(n)]
        a, _ = krippendorff_alpha(sample, labels)
        if a is not None and math.isfinite(a):
            values.append(a)
    if len(values) < 10:
        return None, None
    values.sort()
    lo_idx = max(0, min(len(values) - 1, int(0.025 * len(values))))
    hi_idx = max(0, min(len(values) - 1, int(0.975 * len(values)) - 1))
    return values[lo_idx], values[hi_idx]


EXTENT_VIEWS = [
    ("Five-way label", lambda x: x),
    ("Artifact presence", lambda x: "any" if x in ANY_ARTIFACT else "none"),
    ("Large-vs-rest", lambda x: "large" if x.endswith("_large") else "other"),
    ("Persistent-vs-rest", lambda x: "persistent" if x.startswith("persistent_") else "other"),
]

BBOX_VIEWS = [
    ("Five-way bbox label", lambda x: x),
    ("Artifact presence, task-native", lambda x: "any" if x in BBOX_ANY else "none"),
    ("Bbox-positive / Q1 yes", lambda x: "bbox_positive" if x in BBOX_Q1_YES else "not_bbox_positive"),
    ("Metric-bbox localizable-vs-rest", lambda x: "localizable" if x in BBOX_LOCALIZABLE else "other"),
]


def compute_reliability(set_label, buckets, views, n_boot, seed):
    results = []
    for view_name, projection in views:
        item_votes = []
        for bucket in buckets.values():
            projected = [projection(x) for x in bucket.get("valid", [])]
            projected = [x for x in projected if x is not None and x != ""]
            if len(projected) >= 2:
                item_votes.append(projected)
        labels = sorted({x for v in item_votes for x in v})
        alpha, _ = krippendorff_alpha(item_votes, labels)
        ac1, _ = gwet_ac1(item_votes, labels)
        ci_lo, ci_hi = bootstrap_alpha_ci(
            item_votes, labels, n_boot, stable_seed(seed, f"{set_label}/{view_name}"),
        )
        ks = [len(v) for v in item_votes]
        results.append({
            "set": set_label,
            "view": view_name,
            "n_items": len(item_votes),
            "median_k": median_or_none(ks),
            "pairwise": pairwise_agreement(item_votes),
            "alpha": alpha,
            "alpha_ci": (ci_lo, ci_hi),
            "ac1": ac1,
        })
    return results


# =============================================================================
# Core statistics
# =============================================================================

def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(n01: int, n10: int):
    n = n01 + n10
    if n == 0:
        return None
    k = min(n01, n10)
    p_one = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2 * p_one)


def cohen_kappa(n00, n01, n10, n11):
    n = n00 + n01 + n10 + n11
    if n <= 0:
        return None
    po = (n00 + n11) / n
    p_a = (n10 + n11) / n
    p_b = (n01 + n11) / n
    pe = p_a * p_b + (1 - p_a) * (1 - p_b)
    return (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else None


def average_ranks(values):
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = ((i + 1) + (j + 1)) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def pearson_corr(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def spearman_rho(xs, ys):
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    return pearson_corr(average_ranks(xs), average_ranks(ys))


# =============================================================================
# Final primary row construction
# =============================================================================

def normalize_group_key(cat_row: Dict[str, Any]) -> str:
    gk = clean(cat_row.get("group_key")).replace("\\", "/")
    input_hash = clean(cat_row.get("input_hash")).lower()
    dataset = normalize_dataset(cat_row.get("dataset"))
    if gk:
        if "::" in gk:
            a, b = gk.split("::", 1)
            return f"{a.strip().lower()}::{b.strip().lower()}"
        return gk.lower()
    if input_hash:
        if dataset == "REDS":
            return f"reds::{input_hash}"
        if dataset == "LDV3":
            return f"ldv3::{input_hash}"
    return ""


def row_from_bucket(mp4, bucket, cat_row, expert_row, source_set):
    dataset = normalize_dataset(cat_row.get("dataset"))
    sr_method = clean(cat_row.get("sr_method"))
    label = clean(bucket.get("toloka_label"))

    any_val, any_status = projected_endpoint(bucket.get("valid", []), "any")
    large_val, large_status = projected_endpoint(bucket.get("valid", []), "large")
    pers_val, pers_status = projected_endpoint(bucket.get("valid", []), "persistent")

    role = role_from_expert(expert_row) or role_from_row(cat_row) or "main"

    return {
        "source_set": source_set,
        "new_mp4": mp4,
        "role": role,
        "dataset": dataset,
        "sr_method": sr_method,
        "method_name": method_name(sr_method),
        "group_key_norm": normalize_group_key(cat_row),
        "toloka_label": label,
        "plurality_tied": int(bool(bucket.get("tied"))),
        "n_valid_votes": int(bucket.get("n_valid", 0) or 0),
        "consensus": bucket.get("consensus", 0.0),
        "is_any_artifact": any_val,
        "is_any_artifact_status": any_status,
        "is_large": large_val,
        "is_large_status": large_status,
        "is_persistent": pers_val,
        "is_persistent_status": pers_status,
        "label_derived_is_any_artifact": label_is_any(label),
        "label_derived_is_large": label_is_large(label),
        "label_derived_is_persistent": label_is_persistent(label),
    }


def build_rows(catalog, expert_by_mp4, votes, source_set, min_votes,
               dataset_filter=None, method_filter=None):
    rows = []
    for cat in catalog:
        mp4 = catalog_mp4(cat)
        if not mp4:
            continue
        dataset = normalize_dataset(cat.get("dataset"))
        sr_method = clean(cat.get("sr_method"))
        if dataset_filter and dataset not in dataset_filter:
            continue
        if method_filter and sr_method not in method_filter:
            continue
        expert = expert_by_mp4.get(mp4)
        role = role_from_expert(expert) or role_from_row(cat) or "main"
        if role in {"control", "instruction"}:
            continue
        bucket = votes.get(mp4)
        if not bucket or bucket.get("has_gold"):
            continue
        if int(bucket.get("n_valid", 0) or 0) < min_votes:
            continue
        label = clean(bucket.get("toloka_label"))
        if label not in EXTENT_SET:
            continue
        rows.append(row_from_bucket(mp4, bucket, cat, expert, source_set))
    rows.sort(key=lambda r: (
        corpus_sort_key(r["dataset"]), method_name(r["sr_method"]),
        r["group_key_norm"], r["new_mp4"],
    ))
    return rows


def build_final_primary(loaded, cleaned, min_votes):
    votes_v6 = aggregate_by_mp4(cleaned, ("v6", "v6.1"), "extent", loaded, role_pool="v6")
    votes_v7 = aggregate_by_mp4(cleaned, ("v7", "v7.1"), "extent", loaded, role_pool="v7")

    legacy = build_rows(
        loaded["catalog_rows"].get("v6", []), loaded["experts"].get("v6", {}), votes_v6,
        "{v6, v6.1}", min_votes,
        dataset_filter={"REDS"}, method_filter=set(LEGACY_REDS_METHODS),
    )
    ldv = build_rows(
        loaded["catalog_rows"].get("v7", []), loaded["experts"].get("v7", {}), votes_v7,
        "{v7, v7.1}", min_votes,
        dataset_filter={"LDV3"}, method_filter=set(ALL_METHODS),
    )
    reds_new = build_rows(
        loaded["catalog_rows"].get("v7", []), loaded["experts"].get("v7", {}), votes_v7,
        "{v7, v7.1}", min_votes,
        dataset_filter={"REDS"}, method_filter=set(NEW_REDS_METHODS),
    )

    final = legacy + ldv + reds_new
    final.sort(key=lambda r: (
        corpus_sort_key(r["dataset"]), r["group_key_norm"], method_name(r["sr_method"]),
    ))
    return final, votes_v6, votes_v7


# =============================================================================
# Endpoint helpers
# =============================================================================

def endpoint_rate(rows, endpoint_key):
    values = [as_binary(r.get(endpoint_key)) for r in rows]
    values = [int(v) for v in values if v is not None]
    denom = len(values)
    ties = len(rows) - denom
    return (sum(values) / denom if denom else None, denom, ties)


def method_rate(rows, dataset, method, endpoint_key):
    vals = [
        as_binary(r.get(endpoint_key)) for r in rows
        if normalize_dataset(r.get("dataset")) == dataset
        and clean(r.get("sr_method")) == method
    ]
    vals = [int(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def conditional_rate_among_any(rows, endpoint_key):
    denom = 0
    positive = 0
    for r in rows:
        if as_binary(r.get("is_any_artifact")) != 1:
            continue
        ev = as_binary(r.get(endpoint_key))
        if ev is None:
            continue
        denom += 1
        positive += int(ev)
    return (positive / denom if denom else None, positive, denom)


def matched_groups(rows, dataset, methods):
    grouped = defaultdict(dict)
    for r in rows:
        if normalize_dataset(r.get("dataset")) != dataset:
            continue
        method = clean(r.get("sr_method"))
        if method not in methods:
            continue
        gk = clean(r.get("group_key_norm"))
        if not gk:
            continue
        grouped[gk][method] = r
    return {gk: d for gk, d in grouped.items() if all(m in d for m in methods)}


# =============================================================================
# Comparisons, stability, sensitivity
# =============================================================================

def compare_label_stability(before, after, keys):
    keys_list = list(keys)
    rows = []
    n, flips = 0, 0
    for k in keys_list:
        b, a = before.get(k), after.get(k)
        if not b or not a:
            continue
        bl, al = clean(b.get("toloka_label")), clean(a.get("toloka_label"))
        if bl not in EXTENT_SET or al not in EXTENT_SET:
            continue
        n += 1
        flips += int(bl != al)
    rows.append({
        "endpoint": "Five-way label", "n": n, "excluded": len(keys_list) - n,
        "flips": flips, "direction": "-",
    })
    for endpoint in ENDPOINTS:
        _, title = endpoint_key_title(endpoint)
        n, excluded, flips, zero_to_one, one_to_zero = 0, 0, 0, 0, 0
        for k in keys_list:
            b, a = before.get(k), after.get(k)
            if not b or not a:
                excluded += 1
                continue
            bv, _ = projected_endpoint(b.get("valid", []), endpoint)
            av, _ = projected_endpoint(a.get("valid", []), endpoint)
            if bv is None or av is None:
                excluded += 1
                continue
            n += 1
            if bv != av:
                flips += 1
                if bv == 0 and av == 1:
                    zero_to_one += 1
                else:
                    one_to_zero += 1
        rows.append({
            "endpoint": title, "n": n, "excluded": excluded, "flips": flips,
            "direction": f"{zero_to_one} / {one_to_zero}",
        })
    return rows


def paired_comparisons(final_rows):
    dataset_specs = [
        ("REDS-hard", "REDS", ALL_METHODS),
        ("LDV3", "LDV3", ALL_METHODS),
    ]
    summary = []
    detail = []
    for ds_label, ds_key, methods in dataset_specs:
        matched = matched_groups(final_rows, ds_key, methods)
        matched_n = len(matched)
        for endpoint in ENDPOINTS:
            ep_key, ep_title = endpoint_key_title(endpoint)
            significant = 0
            total_pairs = 0
            pair_sizes = []
            nonsig_labels = []
            for i, method_a in enumerate(methods):
                for method_b in methods[i + 1:]:
                    total_pairs += 1
                    n00 = n01 = n10 = n11 = 0
                    pair_n = 0
                    for group in matched.values():
                        a = as_binary(group[method_a].get(ep_key))
                        b = as_binary(group[method_b].get(ep_key))
                        if a is None or b is None:
                            continue
                        pair_n += 1
                        if a == 0 and b == 0: n00 += 1
                        elif a == 0 and b == 1: n01 += 1
                        elif a == 1 and b == 0: n10 += 1
                        else: n11 += 1
                    pair_sizes.append(pair_n)
                    rate_a = (n10 + n11) / pair_n if pair_n else None
                    rate_b = (n01 + n11) / pair_n if pair_n else None
                    p_value = mcnemar_exact_p(n01, n10)
                    is_sig = p_value is not None and p_value < BONFERRONI_ALPHA
                    if is_sig:
                        significant += 1
                    else:
                        nonsig_labels.append(
                            f"{method_name(method_a)} vs {method_name(method_b)} "
                            f"({pct_float(rate_a)} vs {pct_float(rate_b)}, "
                            f"pair n={pair_n}, p={fmt_p_value(p_value)})"
                        )
                    detail.append({
                        "dataset": ds_label, "endpoint": ep_title,
                        "method_a": method_a, "method_b": method_b,
                        "method_a_name": method_name(method_a),
                        "method_b_name": method_name(method_b),
                        "matched_n": matched_n, "pair_n": pair_n,
                        "rate_a": rate_a, "rate_b": rate_b,
                        "only_a": n10, "only_b": n01,
                        "p_value": p_value, "significant": int(is_sig),
                    })
            summary.append({
                "dataset": ds_label, "endpoint": ep_title, "matched_n": matched_n,
                "pair_n_min": min(pair_sizes) if pair_sizes else None,
                "pair_n_median": median_or_none(pair_sizes),
                "pair_n_max": max(pair_sizes) if pair_sizes else None,
                "significant": significant, "total": total_pairs,
                "non_significant": "; ".join(nonsig_labels) if nonsig_labels else "none",
            })
    return summary, detail


def endpoint_pair_concordance(final_rows):
    scopes = [
        ("all", final_rows),
        ("REDS-hard", [r for r in final_rows if normalize_dataset(r.get("dataset")) == "REDS"]),
        ("LDV3", [r for r in final_rows if normalize_dataset(r.get("dataset")) == "LDV3"]),
    ]
    pairs = [("any", "large"), ("any", "persistent"), ("large", "persistent")]
    results = []
    for scope_name, rows in scopes:
        for ea, eb in pairs:
            ka, ta = endpoint_key_title(ea)
            kb, tb = endpoint_key_title(eb)
            n00 = n01 = n10 = n11 = 0
            missing = 0
            for r in rows:
                a, b = as_binary(r.get(ka)), as_binary(r.get(kb))
                if a is None or b is None:
                    missing += 1
                    continue
                if a == 0 and b == 0: n00 += 1
                elif a == 0 and b == 1: n01 += 1
                elif a == 1 and b == 0: n10 += 1
                else: n11 += 1
            n = n00 + n01 + n10 + n11
            results.append({
                "scope": scope_name, "pair": f"{ta} vs {tb}",
                "n": n, "missing": missing,
                "rate_a": (n10 + n11) / n if n else None,
                "rate_b": (n01 + n11) / n if n else None,
                "n00": n00, "n01": n01, "n10": n10, "n11": n11,
                "kappa": cohen_kappa(n00, n01, n10, n11),
            })
    return results


def per_method_endpoint_profile(final_rows):
    by_method = defaultdict(list)
    for r in final_rows:
        by_method[(normalize_dataset(r.get("dataset")), clean(r.get("sr_method")))].append(r)
    results = []
    for (ds, m), sub in sorted(
        by_method.items(),
        key=lambda x: (corpus_sort_key(x[0][0]), method_name(x[0][1])),
    ):
        any_rate, _, _ = endpoint_rate(sub, "is_any_artifact")
        large_rate, _, _ = endpoint_rate(sub, "is_large")
        pers_rate, _, _ = endpoint_rate(sub, "is_persistent")
        large_cond, large_pos, large_denom = conditional_rate_among_any(sub, "is_large")
        pers_cond, pers_pos, pers_denom = conditional_rate_among_any(sub, "is_persistent")
        results.append({
            "dataset": ds, "method": m, "method_name": method_name(m),
            "n": len(sub),
            "any_rate": any_rate, "large_rate": large_rate, "persistent_rate": pers_rate,
            "large_given_any": large_cond,
            "large_given_any_ci": wilson_ci(large_pos, large_denom),
            "persistent_given_any": pers_cond,
            "persistent_given_any_ci": wilson_ci(pers_pos, pers_denom),
        })
    return results


def consensus_threshold_sensitivity(final_rows, thresholds):
    base_rates = {}
    for ds in ["REDS", "LDV3"]:
        for endpoint in ENDPOINTS:
            key, _ = endpoint_key_title(endpoint)
            for method in ALL_METHODS:
                base_rates[(ds, endpoint, method)] = method_rate(final_rows, ds, method, key)
    results = []
    total = len(final_rows)
    for threshold in thresholds:
        sub = [
            r for r in final_rows
            if try_float(r.get("consensus")) is not None
            and float(r.get("consensus")) >= float(threshold)
        ]
        row = {
            "threshold": float(threshold),
            "retained_n": len(sub),
            "retained_share": len(sub) / total if total else None,
        }
        for endpoint in ENDPOINTS:
            key, _ = endpoint_key_title(endpoint)
            rate, denom, _ = endpoint_rate(sub, key)
            row[f"{endpoint}_rate"] = rate
            row[f"{endpoint}_denom"] = denom
        for ds in ["REDS", "LDV3"]:
            for endpoint in ENDPOINTS:
                key, _ = endpoint_key_title(endpoint)
                threshold_rates = {m: method_rate(sub, ds, m, key) for m in ALL_METHODS}
                xs, ys = [], []
                for m in ALL_METHODS:
                    b = base_rates.get((ds, endpoint, m))
                    t = threshold_rates.get(m)
                    if b is not None and t is not None:
                        xs.append(b)
                        ys.append(t)
                row[f"{ds}_{endpoint}_rho"] = spearman_rho(xs, ys)
        results.append(row)
    return results


def endpoint_construction_sensitivity(final_rows):
    results = []
    for endpoint in ENDPOINTS:
        key, title = endpoint_key_title(endpoint)
        label_key = f"label_derived_{key}"
        items = len(final_rows)
        ties = comparable = projected_pos = label_pos_comparable = disagreements = 0
        for r in final_rows:
            pv = as_binary(r.get(key))
            if pv is None:
                ties += 1
                continue
            comparable += 1
            projected_pos += int(pv)
            lv = as_binary(r.get(label_key))
            if lv is not None:
                label_pos_comparable += int(lv)
                disagreements += int(int(pv) != int(lv))
        results.append({
            "endpoint": title, "items": items, "ties": ties,
            "comparable": comparable,
            "projected_positive": projected_pos,
            "label_positive_comparable": label_pos_comparable,
            "disagreements": disagreements,
            "projected_rate": projected_pos / comparable if comparable else None,
            "label_rate_comparable": label_pos_comparable / comparable if comparable else None,
            "disagreement_rate": disagreements / comparable if comparable else None,
        })
    return results


def k15_stability(final_rows, votes_v6, votes_v7, k, min_full_n, n_boot, seed):
    entries = []
    for r in final_rows:
        mp4 = clean(r.get("new_mp4"))
        source_set = clean(r.get("source_set"))
        if source_set == "{v6, v6.1}":
            bucket = votes_v6.get(mp4)
        elif source_set == "{v7, v7.1}":
            bucket = votes_v7.get(mp4)
        else:
            bucket = None
        if not bucket:
            continue
        valid = [v for v in bucket.get("valid", []) if v in EXTENT_SET]
        if len(valid) < min_full_n or len(valid) < k:
            continue
        entries.append((source_set, mp4, valid))

    views = [
        ("Artifact presence", "endpoint", "any"),
        ("Large-vs-rest", "endpoint", "large"),
        ("Persistent-vs-rest", "endpoint", "persistent"),
        ("Five-way label", "fiveway", ""),
    ]
    results = []
    for view_name, kind, endpoint in views:
        scores = []
        exact = 0
        nontrivial = 0
        skipped = 0
        for source_set, mp4, valid in entries:
            if kind == "endpoint":
                ref, status = projected_endpoint(valid, endpoint)
                if ref is None:
                    skipped += 1
                    continue
            else:
                ref, _, _, _ = deterministic_plurality(valid, EXTENT_LABELS)
                if ref not in EXTENT_SET:
                    skipped += 1
                    continue
            if len(valid) == k:
                exact += 1
                reps = 1
            else:
                nontrivial += 1
                reps = max(1, n_boot)
            rng = random.Random(stable_seed(seed, f"k15/{view_name}/{source_set}/{mp4}"))
            hits = 0.0
            for _ in range(reps):
                sample = list(valid) if len(valid) == k else rng.sample(valid, k)
                if kind == "endpoint":
                    sv, _ = projected_endpoint(sample, endpoint)
                    hits += 1.0 if sv == ref else 0.0
                else:
                    sl, _, _, _ = deterministic_plurality(sample, EXTENT_LABELS)
                    hits += 1.0 if sl == ref else 0.0
            scores.append(hits / reps)
        results.append({
            "view": view_name,
            "reference_items": len(scores),
            "exact": exact,
            "nontrivial": nontrivial,
            "skipped_ties": skipped,
            "avg_match": sum(scores) / len(scores) if scores else None,
        })
    return results


# =============================================================================
# Pilots
# =============================================================================

def v5_v51_pilot(loaded, cleaned):
    v5 = aggregate_by_mp4(cleaned, ("v5",), "extent", loaded, role_pool="v5.1")
    v51 = aggregate_by_mp4(cleaned, ("v5.1",), "extent", loaded, role_pool="v5.1")
    pooled = {}
    for mp4 in sorted(set(v5) | set(v51)):
        parts = [b for b in [v5.get(mp4), v51.get(mp4)] if b]
        if parts:
            pooled[mp4] = merge_buckets(*parts)
        else:
            b = empty_bucket()
            finalize_bucket(b)
            pooled[mp4] = b
    overlap = sorted(set(v5) & set(v51))
    changes = compare_label_stability(v5, pooled, overlap)
    return changes, pooled


def v5_v51_vote_depth_calibration(pooled, min_n, n_boot, seed,
                                   candidate_ks=(3, 5, 7, 9, 11, 13, 15)):
    max_k = max(candidate_ks)
    required = max(min_n, max_k + 1)
    views = [
        ("Artifact presence", "Primary screening evidence",
         lambda x: "any" if x in ANY_ARTIFACT else "none"),
        ("Large-vs-rest", "Primary screening evidence",
         lambda x: "large" if x.endswith("_large") else "other"),
        ("Five-way label", "Descriptive", lambda x: x),
    ]
    results = []
    for view_name, note, projection in views:
        data = []
        for _, bucket in sorted(pooled.items()):
            projected = [projection(x) for x in bucket.get("valid", [])]
            projected = [x for x in projected if x is not None and x != ""]
            if len(projected) >= required:
                ref = majority_label(projected)
                if ref:
                    data.append((projected, ref))
        best_k = None
        k5_avg = None
        for K in candidate_ks:
            per_item = []
            rng = random.Random(stable_seed(seed, f"ncal/{view_name}/K={K}"))
            for projected, ref in data:
                if len(projected) <= K:
                    continue
                hits = 0.0
                reps = max(1, n_boot)
                for _ in range(reps):
                    sample = rng.sample(projected, K)
                    counts = Counter(sample)
                    top = max(counts.values())
                    tied = [lab for lab, cnt in counts.items() if cnt == top]
                    if ref in tied:
                        hits += 1.0 / len(tied)
                per_item.append(hits / reps)
            avg = sum(per_item) / len(per_item) if per_item else None
            if K == 5:
                k5_avg = avg
            if avg is not None and best_k is None and avg >= 0.95:
                best_k = K
        results.append({
            "view": view_name, "note": note,
            "items": len(data), "k5_match": k5_avg,
            "min_k_for_95": best_k if best_k is not None else "-",
        })
    return results


def v6_v61_migration(loaded, cleaned, min_v6):
    by_pool = aggregate_by_pool_mp4(cleaned, ("v6", "v6.1"), "extent", loaded, role_pool="v6")
    before, after = {}, {}
    ks_v6, ks_v61, ks_pooled = [], [], []
    candidate_keys = []

    for cat in loaded["catalog_rows"].get("v6", []):
        mp4 = catalog_mp4(cat)
        if not mp4:
            continue
        if normalize_dataset(cat.get("dataset")) != "REDS":
            continue
        if clean(cat.get("sr_method")) not in LEGACY_REDS_METHODS:
            continue
        expert = loaded["experts"].get("v6", {}).get(mp4)
        role = role_from_expert(expert) or role_from_row(cat) or "main"
        if role in {"control", "instruction"}:
            continue
        b6 = by_pool.get(("v6", mp4))
        b61 = by_pool.get(("v6.1", mp4))
        if not b6 or not b61:
            continue
        if int(b6.get("n_valid", 0) or 0) < min_v6:
            continue
        if int(b61.get("n_valid", 0) or 0) <= 0:
            continue
        pooled = merge_buckets(b6, b61)
        if clean(b6.get("toloka_label")) not in EXTENT_SET:
            continue
        if clean(pooled.get("toloka_label")) not in EXTENT_SET:
            continue
        before[mp4] = b6
        after[mp4] = pooled
        candidate_keys.append(mp4)
        ks_v6.append(int(b6.get("n_valid", 0) or 0))
        ks_v61.append(int(b61.get("n_valid", 0) or 0))
        ks_pooled.append(int(pooled.get("n_valid", 0) or 0))

    migration = compare_label_stability(before, after, candidate_keys)
    inventory = {
        "items": len(candidate_keys),
        "k_v6": (min(ks_v6) if ks_v6 else None, median_or_none(ks_v6), max(ks_v6) if ks_v6 else None),
        "k_v61": (min(ks_v61) if ks_v61 else None, median_or_none(ks_v61), max(ks_v61) if ks_v61 else None),
        "k_pooled": (min(ks_pooled) if ks_pooled else None, median_or_none(ks_pooled),
                     max(ks_pooled) if ks_pooled else None),
    }
    return inventory, migration


def clean_tier_validation(loaded, cleaned):
    by_pool = aggregate_by_pool_mp4(
        cleaned, ("v6", "v6.1", "v6.2"), "extent", loaded, role_pool="v6",
    )
    v6_catalog = loaded["catalogs"].get("v6", {})
    validation_mp4s = sorted({
        mp4 for (pool, mp4), v in by_pool.items()
        if pool == "v6.2" and int(v.get("n_valid", 0) or 0) > 0
    })

    item_rows = []
    for mp4 in validation_mp4s:
        cat = v6_catalog.get(mp4, {})
        if normalize_dataset(cat.get("dataset")) != "REDS":
            continue
        if clean(cat.get("sr_method")) not in LEGACY_REDS_METHODS:
            continue
        expert = loaded["experts"].get("v6", {}).get(mp4)
        role = role_from_expert(expert) or role_from_row(cat) or "main"
        if role in {"control", "instruction"}:
            continue
        b6 = by_pool.get(("v6", mp4))
        b61 = by_pool.get(("v6.1", mp4))
        b62 = by_pool.get(("v6.2", mp4))
        if not b62:
            continue
        parts = [b for b in [b6, b61] if b]
        if parts:
            before = merge_buckets(*parts)
        else:
            before = empty_bucket()
            finalize_bucket(before)
        after = merge_buckets(before, b62)

        ba, _ = projected_endpoint(before.get("valid", []), "any")
        aa, _ = projected_endpoint(after.get("valid", []), "any")
        bl, _ = projected_endpoint(before.get("valid", []), "large")
        al, _ = projected_endpoint(after.get("valid", []), "large")
        bp, _ = projected_endpoint(before.get("valid", []), "persistent")
        ap, _ = projected_endpoint(after.get("valid", []), "persistent")
        bl_label = clean(before.get("toloka_label"))
        al_label = clean(after.get("toloka_label"))

        item_rows.append({
            "mp4": mp4, "sr_method": clean(cat.get("sr_method")),
            "before_n": int(before.get("n_valid", 0) or 0),
            "v62_n": int(b62.get("n_valid", 0) or 0),
            "after_n": int(after.get("n_valid", 0) or 0),
            "five_flip": int(
                bl_label in EXTENT_SET and al_label in EXTENT_SET and bl_label != al_label
            ),
            "any_comparable": int(ba is not None and aa is not None),
            "any_flip": int(ba is not None and aa is not None and ba == 0 and aa == 1),
            "large_comparable": int(bl is not None and al is not None),
            "large_flip": int(bl is not None and al is not None and bl == 0 and al == 1),
            "persistent_comparable": int(bp is not None and ap is not None),
            "persistent_flip": int(bp is not None and ap is not None and bp == 0 and ap == 1),
        })

    n = len(item_rows)

    def aggregate(flip_key, cmp_key):
        denom = sum(r[cmp_key] for r in item_rows)
        flips = sum(r[flip_key] for r in item_rows)
        return denom, flips, wilson_ci(flips, denom)

    any_denom, any_flips, any_ci = aggregate("any_flip", "any_comparable")
    large_denom, large_flips, large_ci = aggregate("large_flip", "large_comparable")
    pers_denom, pers_flips, pers_ci = aggregate("persistent_flip", "persistent_comparable")
    five_flips = sum(r["five_flip"] for r in item_rows)

    return {
        "n": n,
        "any_denom": any_denom, "any_flips": any_flips, "any_ci": any_ci,
        "large_denom": large_denom, "large_flips": large_flips, "large_ci": large_ci,
        "persistent_denom": pers_denom, "persistent_flips": pers_flips, "persistent_ci": pers_ci,
        "five_flips": five_flips,
        "by_method": dict(Counter(r["sr_method"] for r in item_rows)),
        "before_k": min_median_max([r["before_n"] for r in item_rows]),
        "v62_k": min_median_max([r["v62_n"] for r in item_rows]),
        "after_k": min_median_max([r["after_n"] for r in item_rows]),
    }


def v4_bbox_operational(v4_buckets):
    labels, ks, consensuses = [], [], []
    for bucket in v4_buckets.values():
        label = clean(bucket.get("toloka_label"))
        if label not in BBOX_SET:
            continue
        labels.append(label)
        ks.append(int(bucket.get("n_valid", 0) or 0))
        consensuses.append(float(bucket.get("consensus", 0) or 0))
    n = len(labels)
    counts = Counter(labels)
    return {
        "n": n,
        "median_k": median_or_none(ks),
        "median_consensus": median_or_none(consensuses),
        "counts": dict(counts),
        "any": sum(counts.get(lab, 0) for lab in BBOX_ANY),
        "positive": sum(counts.get(lab, 0) for lab in BBOX_Q1_YES),
        "localizable": sum(counts.get(lab, 0) for lab in BBOX_LOCALIZABLE),
    }


# =============================================================================
# Crowd effort
# =============================================================================

def crowd_effort(raw_by_pool, pools, winsor_q=0.95):
    records_by_key = {}
    for pool in pools:
        for idx, row in enumerate(raw_by_pool.get(pool, [])):
            # Parquet data is pre-filtered to APPROVED; keep legacy check.
            if clean(row.get("ASSIGNMENT:status", "APPROVED")) != "APPROVED":
                continue
            aid = clean(row.get("ASSIGNMENT:assignment_id"))
            tsid = clean(row.get("ASSIGNMENT:task_suite_id"))
            if aid:
                key = f"{pool}::{aid}"
            elif tsid:
                key = f"{pool}::s::{tsid}"
            else:
                key = f"{pool}::r::{idx}"
            record = records_by_key.get(key)
            if record is None:
                record = {
                    "pool": pool,
                    "worker": clean(row.get("ASSIGNMENT:worker_id")),
                    "duration_min": assignment_duration_min(row),
                }
                records_by_key[key] = record
            else:
                if not record["worker"]:
                    record["worker"] = clean(row.get("ASSIGNMENT:worker_id"))
                if record["duration_min"] is None:
                    record["duration_min"] = assignment_duration_min(row)

    records = list(records_by_key.values())
    durations = [r["duration_min"] for r in records if r["duration_min"] and r["duration_min"] > 0]
    workers = {r["worker"] for r in records if r["worker"]}

    dur_by_pool = defaultdict(list)
    for r in records:
        if r["duration_min"] and r["duration_min"] > 0:
            dur_by_pool[r["pool"]].append(float(r["duration_min"]))
    total_min = 0.0
    has_duration = False
    for _, durs in dur_by_pool.items():
        cap = quantile_or_none(durs, winsor_q)
        if cap is None:
            continue
        has_duration = True
        total_min += sum(min(float(d), cap) for d in durs)
    hours = total_min / 60.0 if has_duration else None

    return {
        "pages": len(records),
        "workers": len(workers),
        "pages_with_time": len(durations),
        "median_min": median_or_none(durations),
        "p25_min": quantile_or_none(durations, 0.25),
        "p75_min": quantile_or_none(durations, 0.75),
        "winsorized_hours": hours,
    }


def control_accuracy_by_pool(cleaned, pools, kind):
    results = []
    for pool in pools:
        q1_n = q1_ok = q2a_n = q2a_ok = q2b_n = q2b_ok = full_n = full_ok = 0
        for row in cleaned.get(pool, []):
            if not clean(row.get("GOLDEN:result_q1")):
                continue
            g1 = canon(row.get("GOLDEN:result_q1"))
            g2a = canon(row.get("GOLDEN:result_q2a"))
            g2b = canon(row.get("GOLDEN:result_q2b"))
            o1 = canon(row.get("OUTPUT:result_q1"))
            o2a = canon(row.get("OUTPUT:result_q2a"))
            o2b = canon(row.get("OUTPUT:result_q2b"))
            q1_n += 1
            if g1 == o1:
                q1_ok += 1
            if g2a:
                q2a_n += 1
                q2a_ok += int(g2a == o2a)
            if g2b:
                q2b_n += 1
                q2b_ok += int(g2b == o2b)
            gold = row_gold_label(row, kind)
            out = row_output_label(row, kind)
            if gold:
                full_n += 1
                full_ok += int(gold == out)
        results.append({
            "pool": pool,
            "gold_responses": q1_n,
            "q1_correct": q1_ok, "q1_acc": q1_ok / q1_n if q1_n else None,
            "q2a_n": q2a_n, "q2a_correct": q2a_ok, "q2a_acc": q2a_ok / q2a_n if q2a_n else None,
            "q2b_n": q2b_n, "q2b_correct": q2b_ok, "q2b_acc": q2b_ok / q2b_n if q2b_n else None,
            "full_n": full_n, "full_correct": full_ok, "full_acc": full_ok / full_n if full_n else None,
        })
    return results


# =============================================================================
# Table renderers  (identical to the original script)
# =============================================================================

def tab_composition(final_rows):
    by_dataset = defaultdict(list)
    for r in final_rows:
        by_dataset[normalize_dataset(r.get("dataset"))].append(r)
    all_methods = set()
    total_sources = total_clips = 0
    rows = []
    for ds in sorted(by_dataset.keys(), key=corpus_sort_key):
        items = by_dataset[ds]
        ds_name = "REDS-hard" if ds == "REDS" else ds
        sources = len({r["group_key_norm"] for r in items if r.get("group_key_norm")})
        methods = {r["sr_method"] for r in items}
        all_methods.update(methods)
        rows.append([ds_name, sources, len(methods), len(items)])
        total_sources += sources
        total_clips += len(items)
    rows.append(["**Total**", total_sources, len(all_methods), total_clips])
    return md_table(["Corpus", "Source clips", "Methods", "Annotated SR clips"], rows)


def tab_primary_composition(final_rows):
    counts = Counter((r["source_set"], r["dataset"]) for r in final_rows)
    rows = [
        ["REDS-hard: DOVE, STAR, Upscale-A-Video", "Initial REDS round",
         counts.get(("{v6, v6.1}", "REDS"), 0)],
        ["REDS-hard: RealBasicVSR, RealViformer", "Extension round",
         counts.get(("{v7, v7.1}", "REDS"), 0)],
        ["LDV3: all five methods", "Extension round",
         counts.get(("{v7, v7.1}", "LDV3"), 0)],
        ["**Primary release**", "**Union**", f"**{len(final_rows)}**"],
    ]
    return md_table(["Corpus / method group", "Source of primary labels", "Items"], rows)


def tab_filter_pages(meta_by_pool, totals):
    rows = []
    for pool in ["v4", "v5", "v5.1", "v6", "v6.1", "v6.2", "v7", "v7.1"]:
        m = meta_by_pool[pool]
        rows.append([
            POOL_LABEL[pool], m["fail_threshold"],
            m["approved_assignments"], m["failed_assignments"],
            m["approved_rows"], m["rows_removed"], m["rows_after"],
        ])
    rows.append([
        "**Total**", "---",
        totals["approved_assignments"], totals["failed_assignments"],
        totals["approved_rows"], totals["rows_removed"], totals["rows_after"],
    ])
    return md_table(
        ["Assignment source", "Wrong controls to fail page", "Approved pages",
         "Failed pages", "Approved rows", "Rows removed", "Rows retained"],
        rows,
    )


def tab_crowd(raw_by_pool):
    scopes = [
        ("{v6, v6.1, v7, v7.1}", "primary release annotation pools",
         ("v6", "v6.1", "v7", "v7.1")),
        ("{v6, v6.1, v6.2, v7, v7.1}", "production including clean-tier validation",
         ("v6", "v6.1", "v6.2", "v7", "v7.1")),
    ]
    rows = []
    for scope, purpose, pools in scopes:
        r = crowd_effort(raw_by_pool, pools)
        med_iqr = (f"{fmt(r['median_min'], 1)} [{fmt(r['p25_min'], 1)}, {fmt(r['p75_min'], 1)}]"
                   if r["median_min"] is not None else "-")
        rows.append([
            purpose, scope, ", ".join("{" + p + "}" for p in pools),
            r["pages"], r["workers"], r["pages_with_time"],
            med_iqr, fmt(r["winsorized_hours"], 1),
        ])
    return md_table(
        ["Purpose", "Scope", "Pools", "Approved pages", "Approved workers",
         "Pages with valid time", "Median page time [IQR], min",
         "Winsorized worker-hours"],
        rows,
    )


def tab_control_accuracy(cleaned):
    pool_labels = [
        ("v5", "Center-crop pilot screening"),
        ("v5.1", "Center-crop pilot top-up"),
        ("v6", "Initial REDS screening"),
        ("v6.1", "Initial REDS top-up"),
        ("v6.2", "Clean-tier validation"),
        ("v7", "Extension screening"),
        ("v7.1", "Extension top-up"),
    ]
    accuracies = {
        r["pool"]: r for r in
        control_accuracy_by_pool(cleaned, [p for p, _ in pool_labels], "extent")
    }
    rows = []

    def cell(correct, total, acc):
        return f"{correct}/{total} ({pct_float(acc)})" if total else "-"

    for pool, label in pool_labels:
        r = accuracies[pool]
        rows.append([
            label, r["gold_responses"],
            pct_float(r["q1_acc"]) if r["gold_responses"] else "-",
            cell(r["q2a_correct"], r["q2a_n"], r["q2a_acc"]),
            cell(r["q2b_correct"], r["q2b_n"], r["q2b_acc"]),
            cell(r["full_correct"], r["full_n"], r["full_acc"]),
        ])
    return md_table(
        ["Assignment source", "Gold responses", "Q1 acc.", "Q2a acc.",
         "Q2b acc.", "Full 5-way acc."],
        rows,
    )


def tab_fiveway_ties(final_rows):
    rows = []
    for source_set, round_name in [
        ("{v6, v6.1}", "Initial REDS round"),
        ("{v7, v7.1}", "Extension round"),
    ]:
        sub = [r for r in final_rows if r["source_set"] == source_set]
        n = len(sub)
        ties = sum(int(r.get("plurality_tied", 0) or 0) for r in sub)
        rows.append([round_name, n, ties, pct(ties, n)])
    n = len(final_rows)
    ties = sum(int(r.get("plurality_tied", 0) or 0) for r in final_rows)
    rows.append(["Primary release", n, ties, pct(ties, n)])
    return md_table(["Source", "Rows", "Five-way most-voted ties", "Share"], rows)


def tab_overall_endpoints(final_rows):
    rows = []
    titles = {
        "artifact presence": "Artifact presence",
        "large-vs-rest": "Large-vs-rest",
        "persistent-vs-rest": "Persistent-vs-rest",
    }
    for endpoint in ENDPOINTS:
        key, title = endpoint_key_title(endpoint)
        rate, denom, ties = endpoint_rate(final_rows, key)
        rows.append([titles[title], denom, ties, pct_float(rate)])
    return md_table(
        ["Label", "Non-tie denominator", "Ties / missing", "Positive rate"], rows,
    )


def tab_fiveway_distribution(final_rows):
    by_method = defaultdict(list)
    for r in final_rows:
        by_method[(r["dataset"], r["sr_method"])].append(r)
    rows = []
    label_order = [
        "no_artifact", "persistent_small", "persistent_large",
        "momentary_small", "momentary_large",
    ]
    for (ds, m), sub in sorted(
        by_method.items(),
        key=lambda x: (corpus_sort_key(x[0][0]), method_name(x[0][1])),
    ):
        n = len(sub)
        counts = Counter(clean(r.get("toloka_label")) for r in sub)
        ds_name = "REDS-hard" if ds == "REDS" else ds
        cells = [f"{100.0 * counts.get(lab, 0) / n:.1f}" if n else "-" for lab in label_order]
        rows.append([ds_name, method_name(m), n] + cells)
    return md_table(["Corpus", "Method", "n", "NA", "PS", "PL", "MS", "ML"], rows)


def tab_endpoint_sensitivity(construction_rows):
    rows = []
    for r in construction_rows:
        rows.append([
            r["endpoint"], r["ties"], r["comparable"],
            pct_float(r["projected_rate"]),
            pct_float(r["label_rate_comparable"]),
            f"{r['disagreements']}/{r['comparable']} ({pct_float(r['disagreement_rate'])})",
        ])
    return md_table(
        ["Label", "Binary ties", "Non-tie rows", "Binary positive rate",
         "Five-way-derived positive rate", "Disagreements"],
        rows,
    )


def tab_bbox_operational(op):
    rows = [
        ["v4 main items with valid majority label", op["n"]],
        ["Median K", fmt(op["median_k"], 1)],
        ["Median majority consensus", pct_float(op["median_consensus"])],
        ["Any artifact majority", f"{op['any']} / {op['n']} ({pct(op['any'], op['n'])})"],
        ["Bbox-positive majority", f"{op['positive']} / {op['n']} ({pct(op['positive'], op['n'])})"],
        ["Metric-bbox localizable majority",
         f"{op['localizable']} / {op['n']} ({pct(op['localizable'], op['n'])})"],
        ["Localizable among artifact-majority",
         f"{op['localizable']} / {op['any']} ({pct(op['localizable'], op['any'])})"],
    ]
    return md_table(["Quantity", "Value"], rows)


def tab_bbox_labels(op):
    rows = []
    for label in BBOX_LABELS:
        k = op["counts"].get(label, 0)
        rows.append([label, k, pct(k, op["n"])])
    rows.append(["**Localizable**", op["localizable"], pct(op["localizable"], op["n"])])
    return md_table(["Majority label", "Count", "Share"], rows)


def tab_reliability_main(v6_buckets, v7_buckets, n_boot, seed):
    r1 = compute_reliability("Initial REDS", v6_buckets, EXTENT_VIEWS, n_boot, seed)
    r2 = compute_reliability("Extension", v7_buckets, EXTENT_VIEWS, n_boot, seed)
    rows = []
    for r in r1 + r2:
        rows.append([
            r["set"], r["view"], fmt(r["median_k"], 1), fmt(r["pairwise"], 3),
            f"{fmt(r['alpha'], 3)} {fmt_ci(r['alpha_ci'][0], r['alpha_ci'][1])}",
            fmt(r["ac1"], 3),
        ])
    return md_table(
        ["Round", "View", "Median K", "Pairwise", "Krippendorff α", "Gwet AC1"],
        rows,
    )


def tab_reliability_simple(set_label, buckets, views, n_boot, seed):
    results = compute_reliability(set_label, buckets, views, n_boot, seed)
    rows = []
    for r in results:
        rows.append([
            r["view"], r["n_items"], fmt(r["median_k"], 1), fmt(r["pairwise"], 3),
            f"{fmt(r['alpha'], 3)} {fmt_ci(r['alpha_ci'][0], r['alpha_ci'][1])}",
            fmt(r["ac1"], 3),
        ])
    return md_table(
        ["View", "Items", "Median K", "Pairwise", "Krippendorff α", "Gwet AC1"],
        rows,
    )


def tab_permethod_endpoints(profile):
    rows = []
    for r in profile:
        ds_name = "REDS-hard" if r["dataset"] == "REDS" else r["dataset"]
        la_lo, la_hi = r["large_given_any_ci"]
        pa_lo, pa_hi = r["persistent_given_any_ci"]
        rows.append([
            ds_name, r["method_name"], r["n"],
            pct_float(r["any_rate"]), pct_float(r["large_rate"]), pct_float(r["persistent_rate"]),
            f"{pct_float(r['large_given_any'])} {fmt_percent_ci(la_lo, la_hi)}",
            f"{pct_float(r['persistent_given_any'])} {fmt_percent_ci(pa_lo, pa_hi)}",
        ])
    return md_table(
        ["Corpus", "Method", "n", "Any", "Large", "Persistent",
         "Large | any (CI)", "Persistent | any (CI)"],
        rows,
    )


def tab_paired_summary(summary):
    rows = []
    for r in summary:
        rows.append([
            r["dataset"], r["endpoint"], r["matched_n"],
            f"{r['pair_n_min']} / {fmt(r['pair_n_median'], 1)} / {r['pair_n_max']}",
            f"{r['significant']} / {r['total']}", r["non_significant"],
        ])
    return md_table(
        ["Corpus", "Label", "Matched source groups", "Pair n min/median/max",
         "Significant pairs", "Non-significant / closest"],
        rows,
    )


def tab_paired_near_threshold(detail):
    near = [
        r for r in detail
        if r["p_value"] is not None
        and (not r["significant"] or r["p_value"] >= 5e-4)
    ]
    near.sort(key=lambda r: (r["dataset"], r["endpoint"], r["p_value"]))
    rows = []
    for r in near:
        rows.append([
            r["dataset"], r["endpoint"],
            f"{r['method_a_name']} vs {r['method_b_name']}",
            r["pair_n"], pct_float(r["rate_a"]), pct_float(r["rate_b"]),
            f"{r['only_a']} / {r['only_b']}", fmt_p_value(r["p_value"]),
        ])
    return md_table(
        ["Corpus", "Label", "Pair", "Pair n", "Rate A", "Rate B",
         "Only A / Only B", "p"],
        rows,
    )


def tab_pilot_topup(changes):
    rows = [
        [r["endpoint"], r["n"], r["excluded"], r["flips"], pct(r["flips"], r["n"])]
        for r in changes
    ]
    return md_table(
        ["Label", "Comparable n", "Ties / excluded", "Flips", "Flip rate"], rows,
    )


def tab_vote_calibration(results):
    rows = []
    for r in results:
        rows.append([
            r["view"], r["note"], r["items"],
            pct_float(r["k5_match"]),
            r["min_k_for_95"] if r["min_k_for_95"] != "" else "-",
        ])
    return md_table(
        ["View", "Status", "Reference items", "K=5 avg match",
         "Min K for ≥95% avg match"],
        rows,
    )


def tab_v6_migration(inventory, migration):
    mn, med, mx = inventory["k_v6"]
    mn61, med61, mx61 = inventory["k_v61"]
    mnp, medp, mxp = inventory["k_pooled"]
    table1 = md_table(
        ["Quantity", "Value"],
        [
            ["Items with retained top-up votes", inventory["items"]],
            ["Screening K min / median / max", f"{mn} / {fmt(med, 1)} / {mx}"],
            ["Additional top-up K min / median / max", f"{mn61} / {fmt(med61, 1)} / {mx61}"],
            ["Pooled K min / median / max", f"{mnp} / {fmt(medp, 1)} / {mxp}"],
        ],
    )
    mig_rows = []
    for r in migration:
        detail = (f"{r['flips']} / {r['n']} ({pct(r['flips'], r['n'])})"
                  + (f", ties/excluded = {r['excluded']}" if r["endpoint"] != "Five-way label" else ""))
        mig_rows.append([r["endpoint"], r["n"], r["excluded"], r["flips"], detail])
    table2 = md_table(
        ["Label", "Comparable n", "Ties / excluded", "Flips", "Flip rate"],
        mig_rows,
    )
    return table1 + "\n\n" + table2


def tab_k15(results):
    rows = []
    for r in results:
        rows.append([
            r["view"], r["reference_items"], r["exact"], r["nontrivial"],
            r["skipped_ties"], pct_float(r["avg_match"]),
        ])
    return md_table(
        ["View", "Reference items", "Exact K items", "Nontrivial K>15",
         "Reference ties skipped", "Avg match"],
        rows,
    )


def tab_clean_validation(h):
    rows = [
        ["Validation retained main items", h["n"]],
        ["Pre-validation K min / median / max", h["before_k"]],
        ["Additional validation K min / median / max", h["v62_k"]],
        ["Post-validation K min / median / max", h["after_k"]],
        ["Five-way label flips", f"{h['five_flips']} / {h['n']} ({pct(h['five_flips'], h['n'])})"],
        ["Any-artifact flips",
         f"{h['any_flips']} / {h['any_denom']} ({pct(h['any_flips'], h['any_denom'])}); "
         f"Wilson 95% CI {fmt_percent_ci(h['any_ci'][0], h['any_ci'][1])}"],
        ["Large-artifact flips",
         f"{h['large_flips']} / {h['large_denom']} ({pct(h['large_flips'], h['large_denom'])}); "
         f"Wilson 95% CI {fmt_percent_ci(h['large_ci'][0], h['large_ci'][1])}"],
        ["Persistent-artifact flips",
         f"{h['persistent_flips']} / {h['persistent_denom']} "
         f"({pct(h['persistent_flips'], h['persistent_denom'])}); "
         f"Wilson 95% CI {fmt_percent_ci(h['persistent_ci'][0], h['persistent_ci'][1])}"],
    ]
    by_method = [[method_name(m), h["by_method"].get(m, 0)] for m in LEGACY_REDS_METHODS]
    return (md_table(["Quantity", "Value"], rows)
            + "\n\n"
            + md_table(["Method", "Validation items"], by_method))


def tab_component_reliability(loaded, cleaned, final_rows, n_boot, seed):
    legacy_mp4s = {r["new_mp4"] for r in final_rows if r["source_set"] == "{v6, v6.1}"}
    v7_mp4s = {r["new_mp4"] for r in final_rows if r["source_set"] == "{v7, v7.1}"}
    specs = [
        ("Initial REDS", "Screening-only", "{v6}", ("v6",), "v6", legacy_mp4s),
        ("Initial REDS", "Top-up-only", "{v6.1}", ("v6.1",), "v6", legacy_mp4s),
        ("Extension", "Screening-only", "{v7}", ("v7",), "v7", v7_mp4s),
        ("Extension", "Top-up-only", "{v7.1}", ("v7.1",), "v7", v7_mp4s),
    ]
    rows = []
    for round_name, component, set_label, pools, role_pool, mp4s in specs:
        buckets_all = aggregate_by_mp4(cleaned, pools, "extent", loaded, role_pool=role_pool)
        buckets = {
            mp4: buckets_all[mp4] for mp4 in sorted(mp4s)
            if mp4 in buckets_all and int(buckets_all[mp4].get("n_valid", 0) or 0) > 0
        }
        results = compute_reliability(
            set_label, buckets, EXTENT_VIEWS, 0, stable_seed(seed, f"comp/{set_label}"),
        )
        for r in results:
            rows.append([
                round_name, component, r["view"], r["n_items"], fmt(r["median_k"], 1),
                fmt(r["pairwise"], 3), fmt(r["alpha"], 3), fmt(r["ac1"], 3),
            ])
    return md_table(
        ["Round", "Component", "View", "Items", "Median K", "Pairwise", "α", "AC1"],
        rows,
    )


def tab_endpoint_concordance(results):
    rows = []
    for r in results:
        rows.append([
            r["scope"], r["pair"], r["n"], r["missing"],
            pct_float(r["rate_a"]), pct_float(r["rate_b"]),
            r["n11"], r["n10"], r["n01"], r["n10"] + r["n01"],
            fmt(r["kappa"], 3),
        ])
    return md_table(
        ["Scope", "Label pair", "Non-tie n", "Ties",
         "Rate A", "Rate B", "Both +", "A only", "B only",
         "Discordant", "κ"],
        rows,
    )


def tab_consensus_sensitivity(results):
    rows = []
    for r in results:
        threshold_str = ("0.667" if abs(r["threshold"] - 2.0 / 3.0) < 1e-9
                         else f"{r['threshold']:.2f}")
        reds_rho = (f"{fmt(r['REDS_any_rho'], 2)} / {fmt(r['REDS_large_rho'], 2)} / "
                    f"{fmt(r['REDS_persistent_rho'], 2)}")
        ldv_rho = (f"{fmt(r['LDV3_any_rho'], 2)} / {fmt(r['LDV3_large_rho'], 2)} / "
                   f"{fmt(r['LDV3_persistent_rho'], 2)}")
        rows.append([
            f"≥{threshold_str}", r["retained_n"], pct_float(r["retained_share"]),
            f"{pct_float(r['any_rate'])} (n={r['any_denom']})",
            f"{pct_float(r['large_rate'])} (n={r['large_denom']})",
            f"{pct_float(r['persistent_rate'])} (n={r['persistent_denom']})",
            reds_rho, ldv_rho,
        ])
    return md_table(
        ["Consensus threshold", "Retained rows", "Retained share",
         "Artifact presence", "Large-vs-rest", "Persistent-vs-rest",
         "REDS-hard ρ any/large/persistent", "LDV3 ρ any/large/persistent"],
        rows,
    )


def tab_ranking_stability(final_rows):
    rows = []
    for endpoint in ENDPOINTS:
        key, title = endpoint_key_title(endpoint)
        label_key = f"label_derived_{key}"
        for ds in ["REDS", "LDV3"]:
            ds_name = "REDS-hard" if ds == "REDS" else ds
            xs, ys = [], []
            for method in ALL_METHODS:
                b = method_rate(final_rows, ds, method, key)
                f = method_rate(final_rows, ds, method, label_key)
                if b is not None and f is not None:
                    xs.append(b)
                    ys.append(f)
            rows.append([
                f"Binary vs 5-way-derived, {title}", ds_name, len(xs),
                fmt(spearman_rho(xs, ys), 2),
            ])
    for endpoint in ENDPOINTS:
        key, title = endpoint_key_title(endpoint)
        xs, ys = [], []
        for method in ALL_METHODS:
            r_rate = method_rate(final_rows, "REDS", method, key)
            l_rate = method_rate(final_rows, "LDV3", method, key)
            if r_rate is not None and l_rate is not None:
                xs.append(r_rate)
                ys.append(l_rate)
        rows.append([
            f"Cross-corpus REDS-hard vs LDV3, {title}", "---", len(xs),
            fmt(spearman_rho(xs, ys), 2),
        ])
    return md_table(["Comparison", "Corpus", "Methods", "Spearman ρ"], rows)


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate one Markdown file with the article's data-driven tables "
                    "from 3 anonymized parquet files.",
    )
    parser.add_argument("--data-dir", default="data",
                        help="Directory with assignments.parquet, items.parquet, experts.parquet.")
    parser.add_argument("--out", default="paper_report.md")
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--calibration-min-n", type=int, default=13)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    out_path = Path(args.out).expanduser().resolve()

    loaded = load_inputs(data_dir)
    cleaned, meta_by_pool, filter_totals = filter_all_pools(loaded["raw_by_pool"])

    final_rows, votes_v6, votes_v7 = build_final_primary(loaded, cleaned, args.min_votes)

    v4_buckets = aggregate_by_mp4(cleaned, ("v4",), "bbox", loaded)
    v4_op = v4_bbox_operational(v4_buckets)

    v5_changes, v5_pooled = v5_v51_pilot(loaded, cleaned)
    v5_calibration = v5_v51_vote_depth_calibration(
        v5_pooled, args.calibration_min_n, args.bootstrap_samples, args.seed,
    )

    v6_inventory, v6_migration = v6_v61_migration(loaded, cleaned, args.min_votes)

    k15 = k15_stability(
        final_rows, votes_v6, votes_v7,
        FINAL_K, FINAL_K_MIN, args.bootstrap_samples, args.seed,
    )

    clean_val = clean_tier_validation(loaded, cleaned)

    concordance = endpoint_pair_concordance(final_rows)
    profile = per_method_endpoint_profile(final_rows)
    construction = endpoint_construction_sensitivity(final_rows)
    consensus_sens = consensus_threshold_sensitivity(final_rows, CONSENSUS_THRESHOLDS)

    paired_summary_rows, paired_detail_rows = paired_comparisons(final_rows)

    legacy_mp4s = {r["new_mp4"] for r in final_rows if r["source_set"] == "{v6, v6.1}"}
    v7_mp4s = {r["new_mp4"] for r in final_rows if r["source_set"] == "{v7, v7.1}"}
    v6_final_buckets = {m: votes_v6[m] for m in sorted(legacy_mp4s) if m in votes_v6}
    v7_final_buckets = {m: votes_v7[m] for m in sorted(v7_mp4s) if m in votes_v7}

    sections = []

    def add(title, label, body):
        sections.append(f"## {label}: {title}\n\n{body}\n")

    add("Dataset composition", "Table 2 (tab:composition)", tab_composition(final_rows))
    add("Inter-annotator agreement", "Table 4 (tab:reliability)",
        tab_reliability_main(v6_final_buckets, v7_final_buckets,
                             args.bootstrap_samples, args.seed))
    add("Per-method binary label rates", "Table 5 (tab:permethod-endpoints)",
        tab_permethod_endpoints(profile))
    add("Paired exact McNemar tests", "Table 6 (tab:paired)",
        tab_paired_summary(paired_summary_rows))

    add("Primary release composition", "Table tab:supp-primary-composition",
        tab_primary_composition(final_rows))
    add("Assignment-level hidden-control filtering", "Table tab:supp-filter-pages",
        tab_filter_pages(meta_by_pool, filter_totals))
    add("Crowd accounting (effort and timing)", "Crowd accounting",
        tab_crowd(loaded["raw_by_pool"]))
    add("Control accuracy after filter", "Table tab:supp-control-accuracy",
        tab_control_accuracy(cleaned))
    add("Five-way most-voted ties", "Table tab:supp-fiveway-ties",
        tab_fiveway_ties(final_rows))
    add("Overall binary labels in primary release", "Table tab:supp-overall-endpoints",
        tab_overall_endpoints(final_rows))
    add("Per-method five-way distribution (percent)", "Table tab:supp-fiveway-distribution",
        tab_fiveway_distribution(final_rows))
    add("Aggregation rule comparison", "Table tab:supp-endpoint-sensitivity",
        tab_endpoint_sensitivity(construction))
    add("Historical bbox pilot: operational summary", "Table tab:supp-bbox-operational",
        tab_bbox_operational(v4_op))
    add("Historical bbox pilot: majority label distribution", "Table tab:supp-bbox-labels",
        tab_bbox_labels(v4_op))
    add("Historical bbox pilot reliability", "Table tab:supp-bbox-reliability",
        tab_reliability_simple("{v4}", v4_buckets, BBOX_VIEWS,
                               args.bootstrap_samples, args.seed))
    add("Center-crop pilot reliability", "Table tab:supp-cc-agreement",
        tab_reliability_simple("{v5, v5.1}", v5_pooled, EXTENT_VIEWS,
                               args.bootstrap_samples, args.seed))
    add("Center-crop pilot: label changes after additional votes", "Table tab:supp-pilot-topup",
        tab_pilot_topup(v5_changes))
    add("Pilot vote-depth calibration", "Table tab:supp-vote-calibration",
        tab_vote_calibration(v5_calibration))
    add("Initial REDS top-up: vote depth and label migration",
        "Table tab:supp-topup-migration",
        tab_v6_migration(v6_inventory, v6_migration))
    add("K=15 stability calibration on primary release",
        "Table tab:supp-k15-stability", tab_k15(k15))
    add("Clean-tier validation summary", "Table tab:supp-clean-validation",
        tab_clean_validation(clean_val))
    add("Component reliability decomposition", "Table tab:supp-component-reliability",
        tab_component_reliability(loaded, cleaned, final_rows,
                                  args.bootstrap_samples, args.seed))
    add("Pairwise label concordance", "Table tab:supp-endpoint-concordance",
        tab_endpoint_concordance(concordance))
    add("Consensus-threshold sensitivity", "Table tab:supp-consensus-rates",
        tab_consensus_sensitivity(consensus_sens))
    add("Ranking stability across analytical choices", "Ranking stability",
        tab_ranking_stability(final_rows))
    add("Non-significant and near-threshold paired comparisons",
        "Table tab:supp-paired-near-threshold",
        tab_paired_near_threshold(paired_detail_rows))

    markdown = "\n\n".join(sections).strip() + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Primary rows: {len(final_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())