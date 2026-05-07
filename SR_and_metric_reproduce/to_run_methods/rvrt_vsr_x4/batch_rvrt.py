#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# RVRT wrapper for SR orchestrator (manifest/status contract).
#
# Contract:
#   batch --manifest <PATH> --status-out <PATH>
# Environment fallbacks:
#   SR_MANIFEST, SR_STATUS_OUT
#
# Manifest JSONL (one per input):
#   {
#     "input_hash": "...",
#     "input_type": "video" | "image",
#     "rel_path": "...",
#     "input_path": "/mnt/in_root/...",
#     "output_path": "/mnt/out_root/<method>/<short>/by_hash/<hash>/out.mp4"
#   }
#
# Status JSONL (one per input):
#   {"input_hash":"...", "status":"success"|"skipped"|"failed", "error":"...optional..."}
#
# Notes:
#   - This wrapper is designed for cluster execution (Slurm/enroot).
#   - NO runtime downloads of weights/datasets are allowed.
#   - Streams output to ffmpeg (no PNG frame dumps).
#   - Uses temporal chunking + spatial tiling.
#
# Default task:
#   001_RVRT_videosr_bi_REDS_30frames (x4)
#
# Default tiling params match upstream RVRT examples:
#   --tile 100 128 128
#   --tile_overlap 2 20 20
#
# Tunable via environment variables (inside container):
#   RVRT_TASK                  (default: 001_RVRT_videosr_bi_REDS_30frames)
#   RVRT_WEIGHTS_PATH          (default: /workspace/rvrt/model_zoo/rvrt/<task>.pth)
#   RVRT_SCALE                 (default: 4)    [for task 001]
#
#   RVRT_TEMPORAL_FRAMES       (default: 100)
#   RVRT_TEMPORAL_OVERLAP      (default: 2)
#
#   RVRT_TILE_SIZE             (default: 128)  [LQ patch size]
#   RVRT_TILE_OVERLAP          (default: 20)
#
#   RVRT_USE_AMP               (default: 0)    [1 enables autocast fp16]
#   RVRT_EMPTY_CACHE           (default: 1)
#
#   RVRT_CPU_ACCUM_BUDGET_GB   (default: 16)
#       CPU RAM budget used for auto-cap (only when RVRT_TEMPORAL_FRAMES is NOT explicitly set).
#
#   RVRT_MAX_SINGLE_TENSOR_GB  (default: 4)
#       Hard safety cap (applied even when RVRT_TEMPORAL_FRAMES is explicit) to avoid
#       creating huge single CPU tensors (E/W/out_clip) that can cross ~4GiB and crash
#       with SIGBUS on some systems.
#
#   RVRT_DISABLE_TENSOR_LIMIT  (default: 0)
#       Set to 1 to disable the tensor-size cap (NOT recommended; for debugging only).
#
#   FFMPEG_BIN                 (default: ffmpeg)
#       ffmpeg executable to use. Recommended in this image: /usr/bin/ffmpeg
#       (conda ffmpeg under /opt/conda/bin often lacks libx264).
#
#   RVRT_FFMPEG_CRF            (default: 18)
#   RVRT_FFMPEG_PRESET         (default: slow)
#   RVRT_FPS_FALLBACK          (default: 25)
#
# Auto safety (important for large videos):
#   - If RVRT_TEMPORAL_FRAMES is NOT explicitly set, we auto-cap it per input video based on
#     RVRT_CPU_ACCUM_BUDGET_GB (helps avoid CPU RAM OOM).
#   - Independently of that, we also cap temporal_frames by RVRT_MAX_SINGLE_TENSOR_GB to avoid
#     huge single CPU tensors that may crash with SIGBUS (even if RAM seems sufficient).
#
# Expected code location in image:
#   /workspace/rvrt/  (WORKDIR in Dockerfile)
# and we also install this script as /usr/local/bin/batch.

from __future__ import annotations

# Best-effort: print Python tracebacks even on some fatal signals.
# (Not guaranteed for all SIGBUS/segfault cases, but often helps.)
import faulthandler

try:
    faulthandler.enable(all_threads=True)
except Exception:
    pass

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# allocator knob (best-effort; must be set before torch CUDA allocations)
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

import cv2
import numpy as np
import torch


# ----------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------


def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


def iprint(*a: object) -> None:
    print(*a, file=sys.stdout, flush=True)


def _is_oom_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return ("out of memory" in msg) or isinstance(e, torch.cuda.OutOfMemoryError)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return int(default)
    try:
        return int(str(v).strip())
    except Exception:
        return int(default)


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    if v is None:
        return str(default)
    s = str(v).strip()
    return s if s else str(default)


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return bool(default)
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "on")


def _ffmpeg_bin() -> str:
    """
    Which ffmpeg binary to use.

    Important: pytorch/pytorch images often have /opt/conda/bin/ffmpeg without libx264.
    We allow overriding via env FFMPEG_BIN (recommended: /usr/bin/ffmpeg).
    """
    return _env_str("FFMPEG_BIN", "ffmpeg")


def _ensure_parent(p: Path) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                items.append(obj)
    return items


# ----------------------------------------------------------------------
# RVRT config + model creation (task 001 only for now)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RVRTParams:
    task: str
    weights_path: Path
    scale: int
    window_size: Tuple[int, int, int]  # (t, h, w) in "window" units
    nonblind_denoising: bool

    temporal_frames: int
    temporal_overlap: int
    tile_size: int
    tile_overlap: int

    # If RVRT_TEMPORAL_FRAMES is explicitly set in env, this becomes True.
    temporal_frames_explicit: bool

    # Budget for CPU accumulators/output per clip, used for auto-cap when not explicit.
    cpu_accum_budget_gb: int

    # Hard safety cap for single CPU tensor sizes (E/W/out_clip).
    max_single_tensor_gb: int
    disable_tensor_limit: bool

    use_amp: bool
    empty_cache: bool

    ffmpeg_crf: int
    ffmpeg_preset: str
    fps_fallback: int

    @staticmethod
    def from_env() -> "RVRTParams":
        task = _env_str("RVRT_TASK", "001_RVRT_videosr_bi_REDS_30frames")

        # We intentionally default to the "known location" inside this method image.
        default_weights = f"/workspace/rvrt/model_zoo/rvrt/{task}.pth"
        weights_path = Path(_env_str("RVRT_WEIGHTS_PATH", default_weights))

        # Task 001 is x4 SR
        scale = _env_int("RVRT_SCALE", 4)
        window_size = (2, 8, 8)
        nonblind = False

        # Detect whether temporal_frames was explicitly specified.
        tf_raw = os.environ.get("RVRT_TEMPORAL_FRAMES")
        temporal_frames_explicit = tf_raw is not None and str(tf_raw).strip() != ""

        temporal_frames = _env_int("RVRT_TEMPORAL_FRAMES", 100)
        temporal_overlap = _env_int("RVRT_TEMPORAL_OVERLAP", 2)

        tile_size = _env_int("RVRT_TILE_SIZE", 128)
        tile_overlap = _env_int("RVRT_TILE_OVERLAP", 20)

        cpu_budget_gb = _env_int("RVRT_CPU_ACCUM_BUDGET_GB", 16)

        # NEW: safety cap for single CPU tensors to avoid SIGBUS around 4GiB boundary
        max_single_tensor_gb = _env_int("RVRT_MAX_SINGLE_TENSOR_GB", 4)
        disable_tensor_limit = _env_bool("RVRT_DISABLE_TENSOR_LIMIT", False)

        use_amp = _env_bool("RVRT_USE_AMP", False)
        empty_cache = _env_bool("RVRT_EMPTY_CACHE", True)

        ffmpeg_crf = _env_int("RVRT_FFMPEG_CRF", 18)
        ffmpeg_preset = _env_str("RVRT_FFMPEG_PRESET", "slow")
        fps_fallback = _env_int("RVRT_FPS_FALLBACK", 25)

        # Safety clamps
        if temporal_frames <= 0:
            temporal_frames = 1
        if temporal_overlap < 0:
            temporal_overlap = 0
        if temporal_overlap >= temporal_frames:
            temporal_overlap = max(0, temporal_frames - 1)

        if tile_size < 0:
            tile_size = 0
        if tile_overlap < 0:
            tile_overlap = 0
        if tile_size > 0 and tile_overlap >= tile_size:
            tile_overlap = max(0, tile_size // 2)

        if cpu_budget_gb <= 0:
            cpu_budget_gb = 16

        if max_single_tensor_gb <= 0:
            max_single_tensor_gb = 4

        if ffmpeg_crf < 0:
            ffmpeg_crf = 18

        return RVRTParams(
            task=task,
            weights_path=weights_path,
            scale=scale,
            window_size=window_size,
            nonblind_denoising=nonblind,
            temporal_frames=temporal_frames,
            temporal_overlap=temporal_overlap,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            temporal_frames_explicit=bool(temporal_frames_explicit),
            cpu_accum_budget_gb=int(cpu_budget_gb),
            max_single_tensor_gb=int(max_single_tensor_gb),
            disable_tensor_limit=bool(disable_tensor_limit),
            use_amp=use_amp,
            empty_cache=empty_cache,
            ffmpeg_crf=ffmpeg_crf,
            ffmpeg_preset=ffmpeg_preset,
            fps_fallback=fps_fallback,
        )


def _setup_rvrt_import_path() -> Path:
    """
    Ensure RVRT code root is on sys.path.

    In this method image we expect RVRT code under /workspace/rvrt.
    """
    root = Path(_env_str("RVRT_ROOT", "/workspace/rvrt")).resolve()
    if not root.is_dir():
        raise RuntimeError(
            f"RVRT_ROOT not found: {root}. "
            "Expected RVRT code under /workspace/rvrt (WORKDIR)."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def build_model_task_001(device: torch.device, weights_path: Path) -> torch.nn.Module:
    """
    Build RVRT model for:
      001_RVRT_videosr_bi_REDS_30frames

    This duplicates the model constructor parameters from upstream main_test_rvrt.py,
    but does NOT perform any downloads.
    """
    # Import after sys.path setup
    from models.network_rvrt import RVRT as RVRTNet  # type: ignore

    model = RVRTNet(
        upscale=4,
        clip_size=2,
        img_size=[2, 64, 64],
        window_size=[2, 8, 8],
        num_blocks=[1, 2, 1],
        depths=[2, 2, 2],
        embed_dims=[144, 144, 144],
        num_heads=[6, 6, 6],
        inputconv_groups=[1, 1, 1, 1, 1, 1],
        deformable_groups=12,
        attention_heads=12,
        attention_window=[3, 3],
        cpu_cache_length=100,
    )

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise RuntimeError(
            "RVRT weights file not found (runtime downloads are disabled).\n"
            f"Expected: {weights_path}\n"
            "Place the pretrained .pth into rvrt/model_zoo/rvrt/ before building the image "
            "or set RVRT_WEIGHTS_PATH."
        )

    ckpt = torch.load(str(weights_path), map_location="cpu")
    if isinstance(ckpt, dict) and "params" in ckpt:
        state = ckpt["params"]
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)

    model.eval()
    model.to(device)
    return model


def build_rvrt_model(params: RVRTParams, device: torch.device) -> torch.nn.Module:
    if params.task != "001_RVRT_videosr_bi_REDS_30frames":
        raise RuntimeError(
            f"Unsupported RVRT_TASK={params.task!r} in this method image. "
            "This container is configured for task 001 only."
        )
    return build_model_task_001(device, params.weights_path)


# ----------------------------------------------------------------------
# Video IO (cv2 + ffmpeg rawvideo pipe)
# ----------------------------------------------------------------------


class FFmpegWriter:
    def __init__(self, out_path: Path, fps: float, width: int, height: int, crf: int, preset: str):
        self.out_path = Path(out_path)
        _ensure_parent(self.out_path)

        self.fps = float(fps)
        self.width = int(width)
        self.height = int(height)

        if self.fps <= 0:
            self.fps = 25.0

        # ffmpeg command: raw RGB -> libx264
        # Note: output container is inferred from out_path extension.
        ff = _ffmpeg_bin()
        cmd = [
            ff,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(int(crf)),
            "-preset",
            str(preset),
            str(self.out_path),
        ]

        self._p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_rgb_u8(self, frame_rgb_u8: np.ndarray) -> None:
        """
        frame_rgb_u8: HxWx3 uint8, RGB order
        """
        if self._p.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")

        if frame_rgb_u8.dtype != np.uint8:
            raise ValueError("frame must be uint8")
        if frame_rgb_u8.ndim != 3 or frame_rgb_u8.shape[2] != 3:
            raise ValueError(f"frame must be HxWx3, got {frame_rgb_u8.shape}")
        if frame_rgb_u8.shape[0] != self.height or frame_rgb_u8.shape[1] != self.width:
            raise ValueError(
                f"frame size mismatch: got {frame_rgb_u8.shape[1]}x{frame_rgb_u8.shape[0]}, "
                f"expected {self.width}x{self.height}"
            )

        try:
            self._p.stdin.write(frame_rgb_u8.tobytes())
        except BrokenPipeError as e:
            # ffmpeg died; collect stderr for real reason.
            with contextlib.suppress(Exception):
                if self._p.stdin is not None:
                    self._p.stdin.close()

            try:
                rc = self._p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    self._p.kill()
                rc = self._p.wait()

            err = ""
            if self._p.stderr is not None:
                with contextlib.suppress(Exception):
                    err = self._p.stderr.read().decode("utf-8", errors="ignore")

            # best-effort: save ffmpeg stderr next to the output
            log_path = self.out_path.with_suffix(self.out_path.suffix + ".ffmpeg_stderr.log")
            with contextlib.suppress(Exception):
                _ensure_parent(log_path)
                log_path.write_text(err or "", encoding="utf-8")

            raise RuntimeError(
                "ffmpeg died while writing frames (BrokenPipe).\n"
                f"ffmpeg_bin={_ffmpeg_bin()}\n"
                f"ffmpeg_rc={rc}\n"
                f"ffmpeg_stderr_log={log_path}\n"
                f"ffmpeg_stderr:\n{(err or '').strip()}"
            ) from e

    def close(self) -> None:
        if self._p.stdin is not None:
            with contextlib.suppress(Exception):
                self._p.stdin.close()
        rc = self._p.wait()
        if rc != 0:
            err = ""
            if self._p.stderr is not None:
                with contextlib.suppress(Exception):
                    err = self._p.stderr.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg failed rc={rc}: {err.strip()}")


def _open_video_capture(path: Path) -> Tuple[cv2.VideoCapture, float, np.ndarray]:
    """
    Returns:
      (cap, fps, first_frame_rgb_u8)

    first_frame_rgb_u8: HxWx3 uint8 RGB
    """
    p = str(path)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2.VideoCapture cannot open input video: {p}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        cap.release()
        raise RuntimeError(f"Failed to read first frame from: {p}")

    # BGR -> RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = frame_rgb.astype(np.uint8)
    return cap, float(fps), frame_rgb


def _read_next_frame_rgb(cap: cv2.VideoCapture) -> Optional[np.ndarray]:
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        return None
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = frame_rgb.astype(np.uint8)
    return frame_rgb


# ----------------------------------------------------------------------
# RVRT inference helpers (ported from upstream test_clip with safety tweaks)
# ----------------------------------------------------------------------


def _as_bdchw(out: torch.Tensor, expected_d: int) -> torch.Tensor:
    """
    Normalize output tensor to (B, D, C, H, W).

    Upstream RVRT typically returns (B, D, C, H, W), but we keep a small
    normalization layer to avoid silent shape mismatch.

    expected_d: temporal length D of the input clip.
    """
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor output, got {type(out)}")

    if out.dim() != 5:
        raise ValueError(f"Expected 5D output, got shape={tuple(out.shape)}")

    # Heuristic: if dim1 is D -> already BDCHW
    if out.shape[1] == expected_d:
        return out

    # If dim2 is D -> assume BCDHW, permute to BDCHW
    if out.shape[2] == expected_d:
        return out.permute(0, 2, 1, 3, 4).contiguous()

    # Unknown; return as-is (best-effort)
    return out


@torch.inference_mode()
def rvrt_test_clip(
    lq_bdc_hw: torch.Tensor,
    model: torch.nn.Module,
    *,
    scale: int,
    window_size: Tuple[int, int, int],
    tile_size: int,
    tile_overlap: int,
    nonblind_denoising: bool,
    use_amp: bool,
) -> torch.Tensor:
    """
    Test the clip as a whole or as patches (spatial tiling).

    Args:
      lq_bdc_hw:
        Tensor on CUDA, shape (B, D, C, H, W), values in [0,1] (RGB),
        C=3 for VSR.

    Returns:
      output: CPU tensor float32, shape (B, D, C, H*scale, W*scale), values in [0,1]
    """
    if lq_bdc_hw.dim() != 5:
        raise ValueError(f"Expected lq to be 5D (B,D,C,H,W), got {tuple(lq_bdc_hw.shape)}")

    b, d, c_in, h, w = lq_bdc_hw.size()
    c = c_in - 1 if nonblind_denoising else c_in  # for denoise; here False, so c=c_in
    sf = int(scale)

    win_t, win_h, win_w = window_size
    _ = win_t  # unused; kept for clarity

    if tile_size and tile_size > 0:
        size_patch_testing = int(tile_size)
        overlap_size = int(tile_overlap)
        not_overlap_border = True

        # Upstream asserts tile size multiple of window_size[-1] (8).
        if size_patch_testing % int(win_w) != 0:
            raise ValueError(
                f"RVRT tile_size must be a multiple of window_size[-1]={win_w}, "
                f"got tile_size={size_patch_testing}"
            )

        stride = max(1, size_patch_testing - overlap_size)

        # patch start positions in LQ space
        h_idx_list = list(range(0, max(0, h - size_patch_testing), stride)) + [max(0, h - size_patch_testing)]
        w_idx_list = list(range(0, max(0, w - size_patch_testing), stride)) + [max(0, w - size_patch_testing)]

        # Accumulators on CPU (float32)
        E = torch.zeros((b, d, c, h * sf, w * sf), dtype=torch.float32, device="cpu")
        W = torch.zeros_like(E)

        for h_idx in h_idx_list:
            for w_idx in w_idx_list:
                h0 = int(h_idx)
                w0 = int(w_idx)
                h1 = min(h0 + size_patch_testing, h)
                w1 = min(w0 + size_patch_testing, w)

                in_patch = lq_bdc_hw[..., h0:h1, w0:w1]

                with torch.cuda.amp.autocast(enabled=bool(use_amp), dtype=torch.float16):
                    out_patch = model(in_patch)

                # Ensure BDCHW and move to CPU float32 in ONE step (avoid dtype mismatch with E/W).
                out_patch = _as_bdchw(out_patch, expected_d=d).detach().to(device="cpu", dtype=torch.float32)

                # Mask same shape/dtype (float32)
                out_patch_mask = torch.ones_like(out_patch)

                # Zero border overlaps to avoid double counting near patch edges
                if not_overlap_border and overlap_size > 0:
                    ov = int(overlap_size)
                    half = max(1, ov // 2)

                    # Determine whether this patch has a "future neighbor" in each direction
                    is_last_h = (h0 == h_idx_list[-1])
                    is_last_w = (w0 == w_idx_list[-1])
                    is_first_h = (h0 == h_idx_list[0])
                    is_first_w = (w0 == w_idx_list[0])

                    # HR-space half overlap
                    half_hr = half * sf

                    # apply masks (clamp to patch size to avoid negative slicing)
                    if not is_last_h:
                        if out_patch.size(-2) > half_hr:
                            out_patch[..., -half_hr:, :] *= 0
                            out_patch_mask[..., -half_hr:, :] *= 0
                    if not is_last_w:
                        if out_patch.size(-1) > half_hr:
                            out_patch[..., :, -half_hr:] *= 0
                            out_patch_mask[..., :, -half_hr:] *= 0
                    if not is_first_h:
                        if out_patch.size(-2) > half_hr:
                            out_patch[..., :half_hr, :] *= 0
                            out_patch_mask[..., :half_hr, :] *= 0
                    if not is_first_w:
                        if out_patch.size(-1) > half_hr:
                            out_patch[..., :, :half_hr] *= 0
                            out_patch_mask[..., :, :half_hr] *= 0

                # Accumulate into full-frame HR output
                Eh0 = h0 * sf
                Eh1 = h1 * sf
                Ew0 = w0 * sf
                Ew1 = w1 * sf

                E[..., Eh0:Eh1, Ew0:Ew1].add_(out_patch)
                W[..., Eh0:Eh1, Ew0:Ew1].add_(out_patch_mask)

                del in_patch, out_patch, out_patch_mask
                # do NOT empty_cache inside tight loops unless needed

        # Avoid division by zero
        output = E.div_(W.clamp_min_(1e-8))
        return output

    # No tiling: pad H/W to window multiples, run as whole
    h_old, w_old = h, w
    h_pad = (int(win_h) - h_old % int(win_h)) % int(win_h)
    w_pad = (int(win_w) - w_old % int(win_w)) % int(win_w)

    x = lq_bdc_hw
    if h_pad:
        x = torch.cat([x, torch.flip(x[:, :, :, -h_pad:, :], dims=[3])], dim=3)
    if w_pad:
        x = torch.cat([x, torch.flip(x[:, :, :, :, -w_pad:], dims=[4])], dim=4)

    with torch.cuda.amp.autocast(enabled=bool(use_amp), dtype=torch.float16):
        out = model(x)

    # Move to CPU float32 in ONE step (avoid temporary CPU half + CPU float spikes).
    out = _as_bdchw(out, expected_d=d).detach().to(device="cpu", dtype=torch.float32)

    # Crop back to original HR size
    out = out[:, :, :, : h_old * sf, : w_old * sf]
    return out


def _tile_sizes_to_try(base: int) -> List[int]:
    """
    Try smaller spatial tile sizes on OOM.
    """
    base = int(base)
    cands = [base, 160, 144, 128, 112, 96, 80, 64]
    out: List[int] = []
    for x in cands:
        x = int(x)
        if x <= 0:
            continue
        if x > base:
            continue
        if x not in out:
            out.append(x)
    out.sort(reverse=True)
    return out


@torch.inference_mode()
def rvrt_infer_clip_rgb_u8(
    frames_rgb_u8: List[np.ndarray],
    model: torch.nn.Module,
    device: torch.device,
    params: RVRTParams,
) -> torch.Tensor:
    """
    Run RVRT on a clip represented as a list of RGB uint8 frames.

    Returns:
      CPU float32 tensor (D, 3, H*scale, W*scale) in [0,1]
    """
    if not frames_rgb_u8:
        raise RuntimeError("rvrt_infer_clip: empty frames list")

    # Validate shapes
    h0, w0 = frames_rgb_u8[0].shape[:2]
    for fr in frames_rgb_u8:
        if fr.ndim != 3 or fr.shape[2] != 3:
            raise ValueError(f"Bad frame shape: {fr.shape}")
        if fr.shape[0] != h0 or fr.shape[1] != w0:
            raise ValueError("Input video has variable frame sizes; not supported")

    # Build uint8 tensor on CPU first (smaller than float32), then convert on GPU
    arr_u8 = np.stack(frames_rgb_u8, axis=0)  # (D,H,W,3) uint8
    ten = torch.from_numpy(arr_u8).permute(0, 3, 1, 2).contiguous()  # (D,3,H,W) uint8
    ten = ten.unsqueeze(0)  # (1,D,3,H,W)

    dtype = torch.float16 if bool(params.use_amp) else torch.float32
    ten = ten.to(device=device, dtype=dtype, non_blocking=True)
    ten.div_(255.0)

    del arr_u8

    # Spatial tiling with OOM retry
    tile_base = int(params.tile_size)
    tile_ov = int(params.tile_overlap)

    # If tile_size is 0 => run whole frame
    tile_sizes = [0] if tile_base == 0 else _tile_sizes_to_try(tile_base)

    last_err: Optional[BaseException] = None
    for ts in tile_sizes:
        try:
            ov = 0 if ts == 0 else min(tile_ov, ts // 2)
            out = rvrt_test_clip(
                ten,
                model,
                scale=params.scale,
                window_size=params.window_size,
                tile_size=ts,
                tile_overlap=ov,
                nonblind_denoising=params.nonblind_denoising,
                use_amp=params.use_amp,
            )
            # out: (B,D,C,H,W) CPU float32
            out = out.squeeze(0).clamp_(0.0, 1.0)
            return out
        except RuntimeError as e:
            last_err = e
            if _is_oom_error(e) and ts != 0:
                eprint(f"[rvrt] OOM with tile_size={ts}. Retrying smaller...")
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
                continue
            raise

    raise RuntimeError(f"RVRT failed even with smallest tile size. Last error: {last_err}")


# ----------------------------------------------------------------------
# Video inference (temporal chunking + overlap blending + ffmpeg streaming)
# ----------------------------------------------------------------------


def _write_frames_to_ffmpeg(writer: FFmpegWriter, frames_f32: torch.Tensor) -> None:
    """
    frames_f32: CPU tensor (N,3,H,W) float32 in [0,1], RGB
    """
    if frames_f32.numel() == 0:
        return

    frames_f32 = frames_f32.detach().cpu()
    n = int(frames_f32.shape[0])
    for i in range(n):
        fr = frames_f32[i]  # (3,H,W)
        fr_u8 = (fr.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        fr_np = fr_u8.permute(1, 2, 0).contiguous().numpy()  # HWC RGB
        writer.write_rgb_u8(fr_np)


def _estimate_max_temporal_frames_for_cpu_budget(
    *,
    out_h: int,
    out_w: int,
    scale: int,
    tile_size: int,
    budget_gb: int,
    headroom: float = 0.85,
) -> Tuple[int, int, int]:
    """
    Estimate maximum temporal frames D that fit in CPU budget for the main
    accumulators/output tensors:

      - no tiling: output ~ (D,3,out_h,out_w) float32
      - tiling: E and W ~ 2 * (D,3,out_h,out_w) float32

    Returns:
      (max_frames, bytes_per_step, factor)

    bytes_per_step is for ONE temporal step (i.e. for D=1).
    """
    sf = int(scale)  # kept for signature symmetry; out_h/out_w are already scaled by caller
    _ = sf

    factor = 2 if int(tile_size) > 0 else 1
    budget_gb_i = int(budget_gb)
    if budget_gb_i <= 0:
        budget_gb_i = 16

    # float32 bytes
    bytes_per_step = int(factor) * 3 * int(out_h) * int(out_w) * 4
    if bytes_per_step <= 0:
        return 1, 0, factor

    budget_bytes = budget_gb_i * (1024**3)
    headroom_bytes = int(float(budget_bytes) * float(headroom))

    max_frames = int(headroom_bytes // bytes_per_step)
    if max_frames <= 0:
        max_frames = 1

    return max_frames, bytes_per_step, factor


def process_one_video(
    in_path: Path,
    out_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    params: RVRTParams,
) -> None:
    """
    Process a single input video file and write the SR result to out_path.
    """
    in_path = Path(in_path)
    out_path = Path(out_path)
    _ensure_parent(out_path)

    cap, fps, first = _open_video_capture(in_path)
    try:
        if fps <= 0:
            fps = float(params.fps_fallback)

        in_h, in_w = first.shape[:2]
        out_h = in_h * int(params.scale)
        out_w = in_w * int(params.scale)

        # ------------------------------------------------------------------
        # Temporal chunking params + CPU RAM safety cap
        # ------------------------------------------------------------------
        req_T = int(params.temporal_frames)
        req_O = int(params.temporal_overlap)

        if req_T <= 0:
            req_T = 1
        if req_O < 0:
            req_O = 0
        if req_O >= req_T:
            req_O = max(0, req_T - 1)

        # Budget-based cap (helps avoid CPU OOM; only if T not explicit)
        max_frames_budget, bytes_per_step, factor = _estimate_max_temporal_frames_for_cpu_budget(
            out_h=out_h,
            out_w=out_w,
            scale=params.scale,
            tile_size=params.tile_size,
            budget_gb=params.cpu_accum_budget_gb,
            headroom=0.85,
        )

        # Single-tensor cap (avoid >~4GiB tensors that may SIGBUS)
        tensor_headroom = 0.85
        bytes_one_frame_one_tensor = 3 * int(out_h) * int(out_w) * 4  # C=3, float32
        max_frames_tensor = 10**9
        if not params.disable_tensor_limit:
            limit_bytes = int(params.max_single_tensor_gb) * (1024**3)
            limit_eff = int(float(limit_bytes) * float(tensor_headroom))
            if bytes_one_frame_one_tensor > 0:
                max_frames_tensor = max(1, int(limit_eff // bytes_one_frame_one_tensor))
            else:
                max_frames_tensor = 1

        # Apply caps
        eff_T = int(req_T)

        # Auto-cap by CPU budget only when not explicit
        if not params.temporal_frames_explicit:
            eff_T = min(eff_T, int(max_frames_budget))

        # Always apply tensor cap unless explicitly disabled
        if not params.disable_tensor_limit:
            eff_T = min(eff_T, int(max_frames_tensor))

        if eff_T <= 0:
            eff_T = 1

        eff_O = req_O
        if eff_T <= 1:
            eff_O = 0
        else:
            eff_O = max(0, min(req_O, eff_T - 1))

        # Per-video logs
        bytes_per_step_gb = (float(bytes_per_step) / float(1024**3)) if bytes_per_step > 0 else 0.0
        iprint(
            f"[rvrt] video={in_path} fps={fps:.6f} in={in_w}x{in_h} scale={int(params.scale)} out={out_w}x{out_h}"
        )
        iprint(
            f"[rvrt] temporal(requested) T={req_T} O={req_O} "
            f"explicit_T={int(bool(params.temporal_frames_explicit))} "
            f"use_amp={int(bool(params.use_amp))} tile_size={int(params.tile_size)}"
        )
        iprint(
            f"[rvrt] cpu_budget: RVRT_CPU_ACCUM_BUDGET_GB={int(params.cpu_accum_budget_gb)} "
            f"factor={factor} bytes_per_step={bytes_per_step} (~{bytes_per_step_gb:.3f} GiB/step) "
            f"auto_cap_max_frames={int(max_frames_budget)}"
        )
        iprint(
            f"[rvrt] tensor_limit: RVRT_MAX_SINGLE_TENSOR_GB={int(params.max_single_tensor_gb)} "
            f"headroom={tensor_headroom} bytes/frame(one_tensor)={bytes_one_frame_one_tensor} "
            f"(~{bytes_one_frame_one_tensor/(1024**3):.3f} GiB/frame) max_frames_tensor={int(max_frames_tensor)} "
            f"disable={int(bool(params.disable_tensor_limit))}"
        )

        # Explain capping reason if any
        reasons: List[str] = []
        if (not params.temporal_frames_explicit) and (req_T > int(max_frames_budget)):
            reasons.append("cpu_budget")
        if (not params.disable_tensor_limit) and (req_T > int(max_frames_tensor)):
            reasons.append("tensor_limit")
        if eff_T != req_T:
            why = ",".join(reasons) if reasons else "unknown"
            iprint(f"[rvrt][warn] capping temporal_frames ({why}): requested {req_T} -> effective {eff_T}")

        iprint(f"[rvrt] temporal(effective) T={eff_T} O={eff_O}")

        # Use effective values in the rest of processing
        T = int(eff_T)
        O = int(eff_O)

        writer = FFmpegWriter(
            out_path=out_path,
            fps=fps,
            width=out_w,
            height=out_h,
            crf=params.ffmpeg_crf,
            preset=params.ffmpeg_preset,
        )

        # Temporal chunking buffers
        frames_buf: List[np.ndarray] = [first]
        prev_overlap_out: Optional[torch.Tensor] = None  # (O,3,H,W) float32 CPU
        first_chunk = True
        eof = False
        total_written = 0
        chunk_idx = 0

        while True:
            # Fill the buffer up to T frames, reading sequentially
            while (len(frames_buf) < T) and (not eof):
                fr = _read_next_frame_rgb(cap)
                if fr is None:
                    eof = True
                    break
                frames_buf.append(fr)

            if not frames_buf:
                break

            chunk_idx += 1
            d = len(frames_buf)
            iprint(f"[rvrt] chunk {chunk_idx}: frames={d} eof={eof} tile={params.tile_size} overlap={O}")

            # Inference on this clip
            out_clip = rvrt_infer_clip_rgb_u8(frames_buf, model, device, params)
            # out_clip: (D,3,out_h,out_w) CPU float32 [0,1]

            if first_chunk:
                if eof:
                    # Only chunk -> output all
                    _write_frames_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                    break

                if O == 0 or d <= O:
                    # Can't emit anything yet; keep all as overlap buffer
                    prev_overlap_out = out_clip
                else:
                    # Emit non-overlap head, keep tail overlap
                    head = out_clip[: d - O]
                    tail = out_clip[d - O :]
                    _write_frames_to_ffmpeg(writer, head)
                    total_written += int(head.shape[0])
                    prev_overlap_out = tail

                first_chunk = False
            else:
                # Blend overlap with previous tail
                if eof:
                    # Last chunk: finalize
                    if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
                        o = min(int(O), int(prev_overlap_out.shape[0]), int(out_clip.shape[0]))
                        if o > 0:
                            blended = 0.5 * (prev_overlap_out[:o] + out_clip[:o])
                            _write_frames_to_ffmpeg(writer, blended)
                            total_written += int(blended.shape[0])
                            rest = out_clip[o:]
                            _write_frames_to_ffmpeg(writer, rest)
                            total_written += int(rest.shape[0])
                        else:
                            _write_frames_to_ffmpeg(writer, out_clip)
                            total_written += int(out_clip.shape[0])
                    else:
                        _write_frames_to_ffmpeg(writer, out_clip)
                        total_written += int(out_clip.shape[0])

                    prev_overlap_out = None
                    break

                # Not EOF: write blended overlap + middle, keep tail overlap
                if O == 0:
                    _write_frames_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                else:
                    o = 0
                    if prev_overlap_out is not None:
                        o = min(int(O), int(prev_overlap_out.shape[0]), int(out_clip.shape[0]))

                    if o > 0 and prev_overlap_out is not None:
                        blended = 0.5 * (prev_overlap_out[:o] + out_clip[:o])
                        _write_frames_to_ffmpeg(writer, blended)
                        total_written += int(blended.shape[0])

                    # Middle part excludes first overlap and last overlap
                    if d > O:
                        mid_start = int(O)
                        mid_end = int(d - O) if d > O else int(O)
                        if mid_end > mid_start:
                            mid = out_clip[mid_start:mid_end]
                            _write_frames_to_ffmpeg(writer, mid)
                            total_written += int(mid.shape[0])

                        tail = out_clip[d - O :]
                        prev_overlap_out = tail
                    else:
                        # Clip shorter than overlap: keep as overlap
                        prev_overlap_out = out_clip

            # Prepare next chunk input buffer
            if eof:
                break

            if O > 0:
                frames_buf = frames_buf[-O:]
            else:
                frames_buf = []

            if params.empty_cache:
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

        # Flush leftover overlap if any (should be rare)
        if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
            _write_frames_to_ffmpeg(writer, prev_overlap_out)
            total_written += int(prev_overlap_out.shape[0])

        writer.close()
        iprint(f"[rvrt] wrote {total_written} frames to {out_path}")

    finally:
        with contextlib.suppress(Exception):
            cap.release()

    # Final cleanup
    if params.empty_cache:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# Batch runner (manifest/status)
# ----------------------------------------------------------------------


def run_batch(manifest_path: Path, status_out: Path) -> None:
    params = RVRTParams.from_env()
    rvrt_root = _setup_rvrt_import_path()

    if not torch.cuda.is_available():
        raise RuntimeError("RVRT requires CUDA (GPU). No GPU is available in this container run.")

    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False

    # Optional TF32 speedup (safe for inference)
    with contextlib.suppress(Exception):
        torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]

    iprint(f"[rvrt] RVRT_ROOT={rvrt_root}")
    iprint(f"[rvrt] task={params.task} weights={params.weights_path}")
    iprint(
        f"[rvrt] scale={params.scale} temporal_frames={params.temporal_frames} temporal_overlap={params.temporal_overlap} "
        f"tile_size={params.tile_size} tile_overlap={params.tile_overlap} use_amp={int(params.use_amp)}"
    )
    iprint(
        f"[rvrt] cpu_accum_budget_gb={int(params.cpu_accum_budget_gb)} "
        f"temporal_frames_explicit={int(bool(params.temporal_frames_explicit))}"
    )
    iprint(
        f"[rvrt] max_single_tensor_gb={int(params.max_single_tensor_gb)} "
        f"disable_tensor_limit={int(bool(params.disable_tensor_limit))}"
    )
    iprint(f"[rvrt] FFMPEG_BIN={_ffmpeg_bin()} resolved={shutil.which(_ffmpeg_bin()) or 'NOT_IN_PATH'}")

    model = build_rvrt_model(params, device)

    manifest_path = Path(manifest_path)
    status_out = Path(status_out)
    _ensure_parent(status_out)

    items = _read_manifest_jsonl(manifest_path)
    if not items:
        iprint(f"[rvrt] manifest is empty: {manifest_path}")
        status_out.write_text("", encoding="utf-8")
        return

    with status_out.open("w", encoding="utf-8") as sf:
        for idx, rec in enumerate(items, start=1):
            ih = str(rec.get("input_hash") or "")
            input_type = str(rec.get("input_type") or "").lower()
            in_path = rec.get("input_path")
            out_path = rec.get("output_path")

            if not ih or not in_path or not out_path:
                eprint(f"[rvrt] bad manifest line #{idx}: missing fields (input_hash/input_path/output_path)")
                continue

            if input_type != "video":
                iprint(f"[rvrt] skip ih={ih}: input_type={input_type!r} (expected 'video')")
                sf.write(json.dumps({"input_hash": ih, "status": "skipped"}, ensure_ascii=False) + "\n")
                sf.flush()
                continue

            iprint(f"[rvrt] process #{idx}/{len(items)} ih={ih} in={in_path} -> out={out_path}")

            try:
                process_one_video(
                    in_path=Path(str(in_path)),
                    out_path=Path(str(out_path)),
                    model=model,
                    device=device,
                    params=params,
                )
                sf.write(json.dumps({"input_hash": ih, "status": "success"}, ensure_ascii=False) + "\n")
                sf.flush()
            except Exception as e:
                eprint(f"[rvrt] ERROR ih={ih}: {e}")
                with contextlib.suppress(Exception):
                    if params.empty_cache:
                        torch.cuda.empty_cache()
                sf.write(
                    json.dumps({"input_hash": ih, "status": "failed", "error": str(e)}, ensure_ascii=False) + "\n"
                )
                sf.flush()


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="batch",
        description="RVRT batch wrapper for SR orchestrator (manifest/status).",
    )
    ap.add_argument(
        "--manifest",
        type=str,
        default=os.getenv("SR_MANIFEST"),
        help="Path to manifest JSONL (or env SR_MANIFEST)",
    )
    ap.add_argument(
        "--status-out",
        dest="status_out",
        type=str,
        default=os.getenv("SR_STATUS_OUT"),
        help="Path to status JSONL (or env SR_STATUS_OUT)",
    )

    args = ap.parse_args(argv)

    if not args.manifest:
        ap.error("--manifest not provided and SR_MANIFEST is not set")
    if not args.status_out:
        ap.error("--status-out not provided and SR_STATUS_OUT is not set")

    run_batch(Path(args.manifest), Path(args.status_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())