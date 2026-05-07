#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Spatial fallback helpers shared by the DOVE wrapper."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch


def _half(n: int) -> int:
    # Round up so half-size crops still cover odd image sizes.
    n = int(n)
    return max(1, (n + 1) // 2)


def _positions_for_half(total: int) -> List[int]:
    """Return start, center, end positions for a half-size crop."""
    total = int(total)
    half = _half(total)
    if total <= half:
        return [0]

    start = 0
    end = total - half
    center = (total - half) // 2

    out: List[int] = []
    seen = set()
    for pos in (start, center, end):
        pos = int(max(0, min(pos, end)))
        if pos in seen:
            continue
        seen.add(pos)
        out.append(pos)
    return out


def boxes_mode2(*, h: int, w: int) -> List[Tuple[int, int, int, int]]:
    """Mode 2: 3 passes along the longest side."""
    h = int(h)
    w = int(w)
    if h <= 0 or w <= 0:
        return []

    if w >= h:
        half_w = _half(w)
        xs = _positions_for_half(w)
        return [(x0, 0, x0 + half_w, h) for x0 in xs]

    half_h = _half(h)
    ys = _positions_for_half(h)
    return [(0, y0, w, y0 + half_h) for y0 in ys]


def boxes_mode3(*, h: int, w: int) -> List[Tuple[int, int, int, int]]:
    """Mode 3: 3 x positions and 3 y positions, 9 crops total."""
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
    """Build a 2D feather map for overlap stitching."""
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

    return (wy[:, None] * wx[None, :]).clamp_min_(0.0)
