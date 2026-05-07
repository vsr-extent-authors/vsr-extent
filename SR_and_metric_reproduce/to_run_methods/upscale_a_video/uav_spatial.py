#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import List, Tuple, Union

import torch


def _half(n: int) -> int:
    n = int(n)
    return max(1, (n + 1) // 2)


def _positions_for_half(total: int) -> List[int]:
    """
    For a "half-size" crop generate 3 positions:
      - start
      - center
      - end
    Deterministic order: start, center, end; with dedup.
    """
    total = int(total)
    half = _half(total)

    if total <= half:
        return [0]

    start = 0
    end = total - half
    center = (total - half) // 2

    pos = [start, center, end]

    out: List[int] = []
    seen = set()
    for p in pos:
        p = int(max(0, min(p, end)))
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def boxes_mode2(*, h: int, w: int) -> List[Tuple[int, int, int, int]]:
    """
    Split by the longest side into half-size patches.
    3 passes along the longest dimension: left/center/right or top/center/bottom.
    Returns (x0,y0,x1,y1) in low-res coordinates.
    """
    h = int(h)
    w = int(w)
    if h <= 0 or w <= 0:
        return []

    if w >= h:
        half_w = _half(w)
        xs = _positions_for_half(w)
        return [(x0, 0, x0 + half_w, h) for x0 in xs]
    else:
        half_h = _half(h)
        ys = _positions_for_half(h)
        return [(0, y0, w, y0 + half_h) for y0 in ys]


def boxes_mode3(*, h: int, w: int) -> List[Tuple[int, int, int, int]]:
    """
    Split both sides into half-size patches.
    3 positions in x and 3 in y => 9 passes total.
    Returns (x0,y0,x1,y1) in low-res coordinates.
    """
    h = int(h)
    w = int(w)
    if h <= 0 or w <= 0:
        return []

    half_h = _half(h)
    half_w = _half(w)

    xs = _positions_for_half(w)
    ys = _positions_for_half(h)

    out: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            out.append((x0, y0, x0 + half_w, y0 + half_h))
    return out


def feather_weight_2d(
    *,
    height: int,
    width: int,
    fade: int,
    touch_left: bool,
    touch_right: bool,
    touch_top: bool,
    touch_bottom: bool,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """
    2D feather weight map for overlap stitching.

    fade: feather size in pixels (HR pixels in our usage).
    touch_*: if patch touches full-image border => do NOT feather that side.
    """
    h = int(height)
    w = int(width)
    if h <= 0 or w <= 0:
        return torch.zeros((0, 0), dtype=torch.float32, device=device)

    f = int(fade)
    if f <= 0:
        return torch.ones((h, w), dtype=torch.float32, device=device)

    f = min(f, w // 2, h // 2)
    if f <= 0:
        return torch.ones((h, w), dtype=torch.float32, device=device)

    wx = torch.ones((w,), dtype=torch.float32, device=device)
    wy = torch.ones((h,), dtype=torch.float32, device=device)

    if not touch_left:
        wx[:f] = torch.linspace(0.0, 1.0, steps=f, device=device, dtype=torch.float32)
    if not touch_right:
        wx[-f:] = torch.linspace(1.0, 0.0, steps=f, device=device, dtype=torch.float32)

    if not touch_top:
        wy[:f] = torch.linspace(0.0, 1.0, steps=f, device=device, dtype=torch.float32)
    if not touch_bottom:
        wy[-f:] = torch.linspace(1.0, 0.0, steps=f, device=device, dtype=torch.float32)

    w2d = wy[:, None] * wx[None, :]
    return w2d.clamp_min_(0.0)