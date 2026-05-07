#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RealViformer batch wrapper for the SR orchestrator.

Contract:
  batch --manifest <PATH> --status-out <PATH>

Environment fallbacks:
  SR_MANIFEST, SR_STATUS_OUT

Manifest JSONL line:
  {
    "input_hash": "...",
    "input_type": "video",
    "input_path": "/mnt/in_root/...",
    "output_path": "/mnt/out_root/<method>/<short>/by_hash/<hash>/out.mp4"
  }

Status JSONL line:
  {"input_hash":"...", "status":"success"|"skipped"|"failed", "error":"...optional..."}

This wrapper:
  - loads one RealViformer model for the whole manifest;
  - reads videos sequentially with OpenCV;
  - writes output via streaming ffmpeg rawvideo pipe;
  - supports temporal chunking;
  - supports optional temporal overlap blending;
  - supports spatial fallback modes 1/2/3, similar to DOVE/UAV:
      mode 1: full frame;
      mode 2: 3 half-size crops along the longest side;
      mode 3: 3x3 half-size crops;
  - does not download anything at runtime.

Environment knobs:
  REALVIFORMER_MODEL_PATH
      default: /workspace/RealViformer/pretrained_models/weights.pth

  REALVIFORMER_TEMPORAL_FRAMES
      default: 100
      Number of frames per chunk. This matches upstream inference_realviformer.py interval default.

  REALVIFORMER_TEMPORAL_OVERLAP
      default: 0
      Overlap between temporal chunks. Upstream script uses independent chunks with no overlap.
      You can set 2/4/8 if you want boundary blending, at the cost of extra inference.

  REALVIFORMER_TEMPORAL_MIN_FRAMES
      default: 2
      RealViformer/SpyNet path expects at least 2 frames. Single-frame chunks are padded by
      repeating the last frame and trimmed back.

  REALVIFORMER_SPATIAL_MODE
      default: auto
      One of: auto, 1, 2, 3.
      auto tries 1 -> 2 -> 3 on CUDA OOM and locks the first successful mode per video.

  REALVIFORMER_FEATHER_PX
      default: 64
      Feather width in HR pixels for spatial stitching.

  REALVIFORMER_USE_AMP
      default: 0
      Enables torch autocast fp16. Disabled by default to stay close to upstream inference.

  REALVIFORMER_EMPTY_CACHE
      default: 1

  REALVIFORMER_FFMPEG_CRF
      default: 18

  REALVIFORMER_FFMPEG_PRESET
      default: slow

  REALVIFORMER_FPS_FALLBACK
      default: 25

  FFMPEG_BIN
      default: ffmpeg
      In Dockerfile we set it to /usr/bin/ffmpeg because it has libx264.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import json
import os
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

with contextlib.suppress(Exception):
    faulthandler.enable(all_threads=True)

# Set allocator knobs before first CUDA allocation.
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", FutureWarning)

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Import path setup
# -----------------------------------------------------------------------------

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parent

for extra_path in (
    ROOT,
    Path("/workspace/RealViformer"),
    Path("/workspace"),
):
    extra = str(extra_path)
    if extra not in sys.path:
        sys.path.insert(0, extra)

from archs.realviformer_arch import RealViformer


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------


def iprint(*args: object) -> None:
    print(*args, file=sys.stdout, flush=True)


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


# -----------------------------------------------------------------------------
# Env helpers
# -----------------------------------------------------------------------------


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None:
        return str(default)
    value = str(value).strip()
    return value if value else str(default)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return int(default)
    try:
        return int(str(value).strip())
    except Exception:
        return int(default)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return ("out of memory" in msg) or isinstance(exc, torch.cuda.OutOfMemoryError)


def _ffmpeg_bin() -> str:
    return str(os.environ.get("FFMPEG_BIN") or "ffmpeg").strip() or "ffmpeg"


def _ensure_parent(path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Manifest
# -----------------------------------------------------------------------------


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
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


# -----------------------------------------------------------------------------
# Spatial helpers
# -----------------------------------------------------------------------------


def _half(n: int) -> int:
    n = int(n)
    return max(1, (n + 1) // 2)


def _positions_for_half(total: int) -> List[int]:
    """
    For a half-size crop return deterministic positions:
      start, center, end
    with deduplication.
    """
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
    """
    Mode 2:
      split along the longest side into half-size overlapping crops.
      Usually 3 crops total.
    Coordinates are LR: (x0, y0, x1, y1).
    """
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
    """
    Mode 3:
      split both dimensions into half-size overlapping crops.
      Usually 3x3 = 9 crops total.
    Coordinates are LR: (x0, y0, x1, y1).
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
    Build a 2D feather map for spatial stitching.

    The map is in HR pixels in this wrapper.
    Sides touching the original image border are not faded.
    """
    h = int(height)
    w = int(width)

    if h <= 0 or w <= 0:
        return torch.zeros((0, 0), dtype=torch.float32, device=device)

    f = int(fade)

    if f <= 0:
        return torch.ones((h, w), dtype=torch.float32, device=device)

    f = min(f, h // 2, w // 2)

    if f <= 0:
        return torch.ones((h, w), dtype=torch.float32, device=device)

    wx = torch.ones((w,), dtype=torch.float32, device=device)
    wy = torch.ones((h,), dtype=torch.float32, device=device)

    if not touch_left:
        wx[:f] = torch.linspace(0.0, 1.0, steps=f, dtype=torch.float32, device=device)

    if not touch_right:
        wx[-f:] = torch.linspace(1.0, 0.0, steps=f, dtype=torch.float32, device=device)

    if not touch_top:
        wy[:f] = torch.linspace(0.0, 1.0, steps=f, dtype=torch.float32, device=device)

    if not touch_bottom:
        wy[-f:] = torch.linspace(1.0, 0.0, steps=f, dtype=torch.float32, device=device)

    return (wy[:, None] * wx[None, :]).clamp_min_(0.0)


# -----------------------------------------------------------------------------
# Video IO
# -----------------------------------------------------------------------------


def open_video_capture(video_path: Path) -> Tuple[cv2.VideoCapture, float, np.ndarray]:
    """
    Open video with OpenCV and read first frame immediately.

    Returns:
      cap, fps, first_frame_rgb_u8
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"не удалось открыть видео: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        cap.release()
        raise RuntimeError(f"в видео нет читаемых кадров: {video_path}")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = frame_rgb.astype(np.uint8)

    return cap, fps, frame_rgb


def read_next_frame_rgb(cap: cv2.VideoCapture) -> Optional[np.ndarray]:
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        return None

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = frame_rgb.astype(np.uint8)

    return frame_rgb


class FFmpegWriter:
    """
    Stream fixed-size RGB24 frames to ffmpeg.

    Input frames:
      H x W x 3 uint8, RGB order.

    Output:
      libx264 yuv420p MP4, or another container inferred from out_path suffix.
    """

    def __init__(
        self,
        *,
        out_path: Path,
        fps: float,
        width: int,
        height: int,
        crf: int,
        preset: str,
    ):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

        self.fps = float(fps) if float(fps) > 0 else 25.0
        self.width = int(width)
        self.height = int(height)

        cmd = [
            _ffmpeg_bin(),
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

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_rgb_u8(self, frame_rgb_u8: np.ndarray) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("stdin процесса ffmpeg закрыт")

        if frame_rgb_u8.dtype != np.uint8:
            raise ValueError("кадр должен быть uint8")

        if frame_rgb_u8.ndim != 3 or int(frame_rgb_u8.shape[2]) != 3:
            raise ValueError(f"кадр должен иметь форму HxWx3, получено {frame_rgb_u8.shape}")

        if int(frame_rgb_u8.shape[0]) != self.height or int(frame_rgb_u8.shape[1]) != self.width:
            raise ValueError(
                f"несовпадение размера кадра: получено "
                f"{frame_rgb_u8.shape[1]}x{frame_rgb_u8.shape[0]}, "
                f"ожидалось {self.width}x{self.height}"
            )

        try:
            self._proc.stdin.write(frame_rgb_u8.tobytes())
        except BrokenPipeError as exc:
            with contextlib.suppress(Exception):
                if self._proc.stdin is not None:
                    self._proc.stdin.close()

            err = ""
            with contextlib.suppress(Exception):
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()

            log_path = self.out_path.with_suffix(self.out_path.suffix + ".ffmpeg_stderr.log")
            with contextlib.suppress(Exception):
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(err or "", encoding="utf-8")

            raise RuntimeError(
                "ffmpeg завершился во время записи кадров "
                f"(stderr сохранен в {log_path}): {err}"
            ) from exc

    def close(self) -> None:
        if self._proc.stdin is not None:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()

        rc = self._proc.wait()

        if rc != 0:
            err = ""
            with contextlib.suppress(Exception):
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()

            raise RuntimeError(f"ffmpeg завершился с кодом rc={rc}: {err}")


def chw_float_to_rgb_u8(frame_chw: torch.Tensor) -> np.ndarray:
    """
    Convert one frame from [C,H,W] float [0,1] to HWC uint8 RGB.
    """
    if frame_chw.ndim != 3 or int(frame_chw.shape[0]) != 3:
        raise ValueError(f"ожидался тензор CHW с 3 каналами, получено {tuple(frame_chw.shape)}")

    frame = frame_chw.detach().cpu().clamp(0.0, 1.0)
    frame = (frame * 255.0).round().to(torch.uint8)
    return frame.permute(1, 2, 0).contiguous().numpy()


def write_frames_to_ffmpeg(writer: FFmpegWriter, clip_fchw: torch.Tensor) -> None:
    """
    Write clip [F,C,H,W] float [0,1].
    """
    if clip_fchw.ndim != 4:
        raise ValueError(f"ожидался клип [F,C,H,W], получено {tuple(clip_fchw.shape)}")

    for idx in range(int(clip_fchw.shape[0])):
        writer.write_rgb_u8(chw_float_to_rgb_u8(clip_fchw[idx]))


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RealViformerParams:
    model_path: Path
    scale: int

    temporal_frames: int
    temporal_overlap: int
    temporal_min_frames: int

    spatial_mode: str
    feather_px: int

    use_amp: bool
    empty_cache: bool

    ffmpeg_crf: int
    ffmpeg_preset: str
    fps_fallback: int

    @staticmethod
    def from_env() -> "RealViformerParams":
        scale = _env_int("REALVIFORMER_SCALE", 4)
        if scale != 4:
            raise ValueError("RealViformer wrapper supports only x4. Set REALVIFORMER_SCALE=4.")

        temporal_frames = max(1, _env_int("REALVIFORMER_TEMPORAL_FRAMES", 100))
        temporal_overlap = max(0, _env_int("REALVIFORMER_TEMPORAL_OVERLAP", 0))
        if temporal_overlap >= temporal_frames:
            temporal_overlap = max(0, temporal_frames - 1)

        temporal_min_frames = max(2, _env_int("REALVIFORMER_TEMPORAL_MIN_FRAMES", 2))

        return RealViformerParams(
            model_path=Path(
                _env_str(
                    "REALVIFORMER_MODEL_PATH",
                    "/workspace/RealViformer/pretrained_models/weights.pth",
                )
            ),
            scale=scale,
            temporal_frames=temporal_frames,
            temporal_overlap=temporal_overlap,
            temporal_min_frames=temporal_min_frames,
            spatial_mode=_env_str("REALVIFORMER_SPATIAL_MODE", "auto").lower(),
            feather_px=max(0, _env_int("REALVIFORMER_FEATHER_PX", 64)),
            use_amp=_env_bool("REALVIFORMER_USE_AMP", False),
            empty_cache=_env_bool("REALVIFORMER_EMPTY_CACHE", True),
            ffmpeg_crf=_env_int("REALVIFORMER_FFMPEG_CRF", 18),
            ffmpeg_preset=_env_str("REALVIFORMER_FFMPEG_PRESET", "slow"),
            fps_fallback=_env_int("REALVIFORMER_FPS_FALLBACK", 25),
        )

    def candidate_spatial_modes(self) -> List[int]:
        value = str(self.spatial_mode).strip().lower()

        if value in {"1", "2", "3"}:
            return [int(value)]

        if value != "auto":
            raise ValueError("REALVIFORMER_SPATIAL_MODE must be one of: auto, 1, 2, 3")

        return [1, 2, 3]

    @property
    def spatial_auto(self) -> bool:
        return str(self.spatial_mode).strip().lower() == "auto"


# -----------------------------------------------------------------------------
# Runtime
# -----------------------------------------------------------------------------


def _strip_module_prefix(state: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(key, str) and key.startswith("module."):
            out[key[len("module.") :]] = value
        else:
            out[key] = value
    return out


def _extract_state_dict(ckpt: Any) -> Dict[str, Any]:
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")

    for key in ("params", "params_ema", "state_dict", "model"):
        value = ckpt.get(key)
        if isinstance(value, dict):
            return _strip_module_prefix(value)

    # Some checkpoints are directly state_dict-like.
    if all(isinstance(k, str) for k in ckpt.keys()):
        return _strip_module_prefix(ckpt)

    raise RuntimeError("Could not find a model state_dict in checkpoint")


def _frames_rgb_to_tchw_float(frames_rgb: Sequence[np.ndarray]) -> torch.Tensor:
    """
    Convert list of RGB uint8 frames to CPU float tensor [T,C,H,W] in [0,1].
    """
    if not frames_rgb:
        raise ValueError("empty frame sequence")

    h, w = frames_rgb[0].shape[:2]
    checked: List[np.ndarray] = []

    for idx, frame in enumerate(frames_rgb):
        if frame.ndim != 3 or int(frame.shape[2]) != 3:
            raise ValueError(f"frame #{idx} must be HxWx3 RGB, got shape={frame.shape}")
        if frame.shape[:2] != (h, w):
            raise ValueError("all frames in a clip must have the same size")
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)
        checked.append(np.ascontiguousarray(frame))

    array = np.stack(checked, axis=0)
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().float()
    tensor = tensor / 255.0
    return tensor


def _normalize_output_to_btchw(out: torch.Tensor) -> torch.Tensor:
    """
    Normalize model output to [B,T,C,H,W].

    RealViformer returns [B,T,C,H,W], but this function makes the wrapper more robust.
    """
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(out)}")

    if out.ndim == 5:
        # [B,T,C,H,W]
        if int(out.shape[2]) in (1, 3, 4):
            return out

        # [B,C,T,H,W]
        if int(out.shape[1]) in (1, 3, 4):
            return out.permute(0, 2, 1, 3, 4).contiguous()

        raise ValueError(f"cannot infer 5D output layout: {tuple(out.shape)}")

    if out.ndim == 4:
        # [T,C,H,W]
        if int(out.shape[1]) in (1, 3, 4):
            return out.unsqueeze(0)

        # [C,T,H,W]
        if int(out.shape[0]) in (1, 3, 4):
            return out.permute(1, 0, 2, 3).unsqueeze(0).contiguous()

        raise ValueError(f"cannot infer 4D output layout: {tuple(out.shape)}")

    raise ValueError(f"unsupported output ndim={out.ndim}, shape={tuple(out.shape)}")


class RealViformerRuntime:
    """
    Holds one RealViformer model instance.
    """

    def __init__(self, params: RealViformerParams):
        self.params = params
        self.device = torch.device("cuda:0")
        self.model = self._build_model()

    def _build_model(self) -> torch.nn.Module:
        path = Path(self.params.model_path)

        if not path.exists():
            raise RuntimeError(f"RealViformer weights not found: {path}")

        iprint(f"[realviformer] loading weights: {path}")

        model = RealViformer(
            num_feat=48,
            num_blocks=[2, 3, 4, 1],
            spynet_path=None,
            heads=[1, 2, 4],
            ffn_expansion_factor=2.66,
            merge_head=2,
            bias=False,
            LayerNorm_type="BiasFree",
            ch_compress=True,
            squeeze_factor=[4, 4, 4],
            masked=True,
        )

        ckpt = torch.load(str(path), map_location="cpu")
        state = _extract_state_dict(ckpt)
        ret = model.load_state_dict(state, strict=False)

        missing = list(getattr(ret, "missing_keys", []) or [])
        unexpected = list(getattr(ret, "unexpected_keys", []) or [])

        iprint(
            f"[realviformer] load_state_dict: "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )

        if missing:
            iprint(f"[realviformer] first missing keys: {missing[:10]}")
        if unexpected:
            iprint(f"[realviformer] first unexpected keys: {unexpected[:10]}")

        model.eval()
        model.to(self.device)

        return model

    @staticmethod
    def _clip_boxes(mode: int, *, height: int, width: int) -> List[Tuple[int, int, int, int]]:
        if int(mode) == 1:
            return [(0, 0, int(width), int(height))]
        if int(mode) == 2:
            return boxes_mode2(h=height, w=width)
        if int(mode) == 3:
            return boxes_mode3(h=height, w=width)
        raise ValueError(f"unsupported spatial mode: {mode}")

    @torch.inference_mode()
    def _infer_tchw_float(self, lq_tchw: torch.Tensor) -> torch.Tensor:
        """
        Run RealViformer on one clip tensor.

        Args:
          lq_tchw: CPU float32 [T,C,H,W], RGB, [0,1]

        Returns:
          CPU float32 [T,C,H*4,W*4], RGB, [0,1]
        """
        if lq_tchw.ndim != 4:
            raise ValueError(f"expected [T,C,H,W], got {tuple(lq_tchw.shape)}")
        if int(lq_tchw.shape[1]) != 3:
            raise ValueError(f"expected C=3, got {tuple(lq_tchw.shape)}")

        original_t = int(lq_tchw.shape[0])
        original_h = int(lq_tchw.shape[2])
        original_w = int(lq_tchw.shape[3])

        if original_t <= 0:
            raise ValueError("clip has no frames")

        # RealViformer uses SpyNet on adjacent pairs. Pad very short clips.
        min_t = int(self.params.temporal_min_frames)
        if original_t < min_t:
            repeat_n = min_t - original_t
            lq_tchw = torch.cat([lq_tchw, lq_tchw[-1:].repeat(repeat_n, 1, 1, 1)], dim=0)

        # Model expects [B,T,C,H,W].
        imgs = lq_tchw.unsqueeze(0).contiguous()
        imgs = imgs.to(self.device, dtype=torch.float32, non_blocking=True)

        # Upstream inference pads top and left to a multiple of 4, then crops back.
        h, w = int(imgs.shape[-2]), int(imgs.shape[-1])
        padh = (4 - (h % 4)) % 4
        padw = (4 - (w % 4)) % 4

        if padh != 0 or padw != 0:
            # F.pad for 5D input with spatial padding is less readable here.
            # Match upstream code exactly: squeeze B, pad [T,C,H,W], unsqueeze.
            imgs = F.pad(imgs.squeeze(0), pad=(padw, 0, padh, 0), mode="reflect").unsqueeze(0)

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.params.use_amp
            else contextlib.nullcontext()
        )

        with amp_ctx:
            out = self.model(imgs)

        if isinstance(out, (list, tuple)):
            if not out:
                raise RuntimeError("model returned an empty tuple/list")
            out = out[0]

        out_btchw = _normalize_output_to_btchw(out)

        if padh != 0 or padw != 0:
            out_btchw = out_btchw[..., padh * self.params.scale :, padw * self.params.scale :]

        # Trim temporal padding and enforce exact expected HR crop size.
        out_btchw = out_btchw[
            :,
            :original_t,
            :,
            : original_h * self.params.scale,
            : original_w * self.params.scale,
        ]

        out_tchw = out_btchw[0].detach().cpu().float().clamp(0.0, 1.0).contiguous()

        del imgs, out, out_btchw

        return out_tchw

    @torch.inference_mode()
    def _infer_rgb_frames(self, frames_rgb: Sequence[np.ndarray]) -> torch.Tensor:
        """
        Args:
          frames_rgb: list of HWC RGB uint8

        Returns:
          CPU float32 [T,C,H*4,W*4], [0,1]
        """
        lq_tchw = _frames_rgb_to_tchw_float(frames_rgb)
        return self._infer_tchw_float(lq_tchw)

    @torch.inference_mode()
    def _infer_clip_with_mode(self, frames_rgb: Sequence[np.ndarray], mode: int) -> torch.Tensor:
        """
        Run one temporal chunk with a fixed spatial mode.

        Returns:
          CPU float32 [T,C,H*4,W*4], [0,1]
        """
        if not frames_rgb:
            raise ValueError("clip has no frames")

        height, width = frames_rgb[0].shape[:2]
        scale = int(self.params.scale)

        out_h = int(height) * scale
        out_w = int(width) * scale

        boxes = self._clip_boxes(int(mode), height=int(height), width=int(width))

        if len(boxes) == 1:
            return self._infer_rgb_frames(frames_rgb)

        t = int(len(frames_rgb))
        accum = torch.zeros((t, 3, out_h, out_w), dtype=torch.float32, device="cpu")
        weight = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32, device="cpu")

        for bidx, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            iprint(
                f"[realviformer] spatial patch {bidx}/{len(boxes)} "
                f"mode={mode}: ({x0},{y0})-({x1},{y1})"
            )

            crop_frames = [
                np.ascontiguousarray(frame[y0:y1, x0:x1, :])
                for frame in frames_rgb
            ]

            out_crop = self._infer_rgb_frames(crop_frames)

            y0_hr = int(y0) * scale
            y1_hr = int(y1) * scale
            x0_hr = int(x0) * scale
            x1_hr = int(x1) * scale

            expected_h = y1_hr - y0_hr
            expected_w = x1_hr - x0_hr

            if int(out_crop.shape[2]) != expected_h or int(out_crop.shape[3]) != expected_w:
                out_crop = F.interpolate(
                    out_crop,
                    size=(expected_h, expected_w),
                    mode="bilinear",
                    align_corners=False,
                )

            feather = feather_weight_2d(
                height=expected_h,
                width=expected_w,
                fade=int(self.params.feather_px),
                touch_left=(int(x0) == 0),
                touch_right=(int(x1) == int(width)),
                touch_top=(int(y0) == 0),
                touch_bottom=(int(y1) == int(height)),
                device="cpu",
            )

            accum[:, :, y0_hr:y1_hr, x0_hr:x1_hr] += out_crop * feather[None, None, :, :]
            weight[:, :, y0_hr:y1_hr, x0_hr:x1_hr] += feather[None, None, :, :]

            del crop_frames, out_crop, feather

            if self.params.empty_cache:
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

        out = accum / weight.clamp_min(1e-6)
        return out.clamp(0.0, 1.0).contiguous()

    def infer_clip(
        self,
        frames_rgb: Sequence[np.ndarray],
        *,
        mode_hint: Optional[int] = None,
        allow_higher_modes: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        """
        Infer one temporal chunk.

        Args:
          mode_hint:
            If provided, start from this spatial mode.
          allow_higher_modes:
            If True and mode_hint fails with OOM, try stronger modes after it.
            Used only for REALVIFORMER_SPATIAL_MODE=auto.

        Returns:
          out_clip, mode_used
        """
        if mode_hint is None:
            modes: Iterable[int] = self.params.candidate_spatial_modes()
        else:
            start = int(mode_hint)
            if allow_higher_modes:
                candidates = self.params.candidate_spatial_modes()
                modes = [m for m in candidates if m >= start]
            else:
                modes = [start]

        last_exc: Optional[BaseException] = None

        for mode in modes:
            try:
                out = self._infer_clip_with_mode(frames_rgb, int(mode))
                return out, int(mode)
            except Exception as exc:
                last_exc = exc

                if not _is_oom_error(exc):
                    raise

                eprint(f"[realviformer] CUDA OOM in spatial mode={mode}, trying next mode if available")

                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

                continue

        if last_exc is None:
            raise RuntimeError("no spatial mode attempt was made")

        raise RuntimeError(f"RealViformer inference failed for all spatial modes: {last_exc}") from last_exc


# -----------------------------------------------------------------------------
# One video processing
# -----------------------------------------------------------------------------


def process_one_video(
    *,
    in_path: Path,
    out_path: Path,
    runtime: RealViformerRuntime,
    params: RealViformerParams,
) -> None:
    in_path = Path(in_path)
    out_path = Path(out_path)
    _ensure_parent(out_path)

    cap, fps, first = open_video_capture(in_path)
    writer: Optional[FFmpegWriter] = None

    try:
        if fps <= 0:
            fps = float(params.fps_fallback)

        in_h, in_w = first.shape[:2]
        out_h = int(in_h) * int(params.scale)
        out_w = int(in_w) * int(params.scale)

        req_t = max(1, int(params.temporal_frames))
        req_o = max(0, int(params.temporal_overlap))

        if req_o >= req_t:
            req_o = max(0, req_t - 1)

        # If spatial mode is fixed, keep it fixed.
        # If auto, lock the first successful mode for the video, but allow fallback to higher modes on later OOM.
        candidate_modes = params.candidate_spatial_modes()
        locked_mode: Optional[int]
        if len(candidate_modes) == 1:
            locked_mode = candidate_modes[0]
        else:
            locked_mode = None

        iprint(
            f"[realviformer] video={in_path} fps={fps:.6f} "
            f"in={in_w}x{in_h} out={out_w}x{out_h} "
            f"T={req_t} O={req_o} spatial={params.spatial_mode} amp={int(params.use_amp)}"
        )

        writer = FFmpegWriter(
            out_path=out_path,
            fps=fps,
            width=out_w,
            height=out_h,
            crf=int(params.ffmpeg_crf),
            preset=str(params.ffmpeg_preset),
        )

        frames_buf: List[np.ndarray] = [first]

        eof = False
        first_chunk = True
        prev_tail: Optional[torch.Tensor] = None

        total_written = 0
        chunk_idx = 0

        while True:
            while len(frames_buf) < req_t and not eof:
                frame = read_next_frame_rgb(cap)

                if frame is None:
                    eof = True
                    break

                frames_buf.append(frame)

            if not frames_buf:
                break

            chunk_idx += 1
            d_in = int(len(frames_buf))

            iprint(
                f"[realviformer] chunk={chunk_idx} "
                f"frames={d_in} eof={int(eof)} "
                f"mode={locked_mode if locked_mode is not None else 'auto'}"
            )

            out_clip, mode_used = runtime.infer_clip(
                frames_buf,
                mode_hint=locked_mode,
                allow_higher_modes=bool(params.spatial_auto),
            )

            if params.spatial_auto:
                if locked_mode is None:
                    locked_mode = int(mode_used)
                    iprint(f"[realviformer] locked spatial mode={locked_mode} for {in_path.name}")
                elif int(mode_used) != int(locked_mode):
                    locked_mode = int(mode_used)
                    iprint(f"[realviformer] upgraded locked spatial mode={locked_mode} for {in_path.name}")

            d_out = int(out_clip.shape[0])

            if d_out != d_in:
                raise RuntimeError(f"internal frame count mismatch: input={d_in}, output={d_out}")

            # -----------------------------------------------------------------
            # No overlap: simplest and safest path.
            # -----------------------------------------------------------------
            if req_o == 0:
                write_frames_to_ffmpeg(writer, out_clip)
                total_written += d_out

            # -----------------------------------------------------------------
            # With overlap: blend temporal seams.
            # -----------------------------------------------------------------
            else:
                if first_chunk:
                    if eof:
                        # Whole video fits into the first chunk.
                        write_frames_to_ffmpeg(writer, out_clip)
                        total_written += d_out
                        prev_tail = None
                        break

                    if d_out > req_o:
                        head = out_clip[: d_out - req_o]
                        tail = out_clip[d_out - req_o :]

                        write_frames_to_ffmpeg(writer, head)
                        total_written += int(head.shape[0])
                        prev_tail = tail
                    else:
                        # Extremely short chunk, keep everything as tail.
                        prev_tail = out_clip

                    first_chunk = False

                else:
                    overlap = 0

                    if prev_tail is not None and prev_tail.numel() > 0:
                        overlap = min(req_o, int(prev_tail.shape[0]), int(out_clip.shape[0]))

                    if overlap > 0 and prev_tail is not None:
                        blended = 0.5 * (prev_tail[:overlap] + out_clip[:overlap])
                        write_frames_to_ffmpeg(writer, blended)
                        total_written += int(blended.shape[0])

                    if eof:
                        rest = out_clip[overlap:]
                        if int(rest.shape[0]) > 0:
                            write_frames_to_ffmpeg(writer, rest)
                            total_written += int(rest.shape[0])

                        prev_tail = None
                        break

                    # Non-final chunk:
                    # skip first overlap, write middle, keep last overlap.
                    if d_out > req_o:
                        mid_start = int(req_o)
                        mid_end = int(d_out - req_o)

                        if mid_end > mid_start:
                            mid = out_clip[mid_start:mid_end]
                            write_frames_to_ffmpeg(writer, mid)
                            total_written += int(mid.shape[0])

                        prev_tail = out_clip[d_out - req_o :]
                    else:
                        # Should be rare when req_o < req_t and not EOF.
                        prev_tail = out_clip

            if eof:
                break

            # Prepare next temporal input chunk.
            if req_o > 0:
                frames_buf = frames_buf[-req_o:]
            else:
                frames_buf = []

            if params.empty_cache:
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

        # Safety flush. Normally only needed for unusual edge cases.
        if prev_tail is not None and prev_tail.numel() > 0:
            write_frames_to_ffmpeg(writer, prev_tail)
            total_written += int(prev_tail.shape[0])

        writer.close()
        writer = None

        iprint(f"[realviformer] wrote {total_written} frames -> {out_path}")

    except Exception:
        with contextlib.suppress(Exception):
            if writer is not None:
                writer.close()

        with contextlib.suppress(Exception):
            out_path.unlink(missing_ok=True)

        raise

    finally:
        with contextlib.suppress(Exception):
            cap.release()

        if params.empty_cache:
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()


# -----------------------------------------------------------------------------
# Batch runner
# -----------------------------------------------------------------------------


def run_batch(manifest_path: Path, status_out: Path) -> None:
    params = RealViformerParams.from_env()

    if not torch.cuda.is_available():
        raise RuntimeError("RealViformer requires CUDA (GPU). GPU is not available.")

    if not params.model_path.exists():
        raise RuntimeError(f"RealViformer model path does not exist: {params.model_path}")

    with contextlib.suppress(Exception):
        torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]

    iprint(f"[realviformer] model={params.model_path}")
    iprint(
        f"[realviformer] scale={params.scale} "
        f"temporal_frames={params.temporal_frames} temporal_overlap={params.temporal_overlap} "
        f"temporal_min_frames={params.temporal_min_frames}"
    )
    iprint(
        f"[realviformer] spatial={params.spatial_mode} feather_px={params.feather_px} "
        f"use_amp={int(params.use_amp)} empty_cache={int(params.empty_cache)}"
    )
    iprint(f"[realviformer] ffmpeg={shutil.which(_ffmpeg_bin()) or 'NOT_IN_PATH'} bin={_ffmpeg_bin()}")

    runtime = RealViformerRuntime(params)

    manifest_path = Path(manifest_path)
    status_out = Path(status_out)

    _ensure_parent(status_out)

    items = _read_manifest_jsonl(manifest_path)

    iprint(f"[realviformer] manifest={manifest_path}")
    iprint(f"[realviformer] status_out={status_out}")

    if not items:
        iprint(f"[realviformer] manifest is empty: {manifest_path}")
        status_out.write_text("", encoding="utf-8")
        return

    with status_out.open("w", encoding="utf-8") as status_file:
        for idx, rec in enumerate(items, start=1):
            input_hash = str(rec.get("input_hash") or "")
            input_type = str(rec.get("input_type") or "").strip().lower()
            input_path = rec.get("input_path")
            output_path = rec.get("output_path")

            if not input_hash or not input_path or not output_path:
                eprint(
                    f"[realviformer] bad manifest line #{idx}: "
                    "missing input_hash/input_path/output_path"
                )
                continue

            if input_type != "video":
                iprint(
                    f"[realviformer] skip ih={input_hash}: "
                    f"input_type={input_type!r} (expected 'video')"
                )
                status_file.write(
                    json.dumps(
                        {"input_hash": input_hash, "status": "skipped"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                status_file.flush()
                continue

            iprint(f"[realviformer] process #{idx}/{len(items)} ih={input_hash}")
            iprint(f"[realviformer]   in={input_path}")
            iprint(f"[realviformer]   out={output_path}")

            try:
                process_one_video(
                    in_path=Path(str(input_path)),
                    out_path=Path(str(output_path)),
                    runtime=runtime,
                    params=params,
                )

                status_file.write(
                    json.dumps(
                        {"input_hash": input_hash, "status": "success"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                status_file.flush()

            except Exception as exc:
                eprint(f"[realviformer] ERROR ih={input_hash}: {exc}")

                with contextlib.suppress(Exception):
                    if params.empty_cache:
                        torch.cuda.empty_cache()

                status_file.write(
                    json.dumps(
                        {
                            "input_hash": input_hash,
                            "status": "failed",
                            "error": str(exc),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                status_file.flush()


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="batch",
        description="RealViformer batch wrapper for SR orchestrator.",
    )

    # Compatible with entrypoint style:
    #   python batch_realviformer.py batch --manifest ... --status-out ...
    parser.add_argument(
        "command",
        nargs="?",
        default=None,
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--manifest",
        type=str,
        default=os.getenv("SR_MANIFEST"),
        help="Path to manifest JSONL, or SR_MANIFEST.",
    )

    parser.add_argument(
        "--status-out",
        dest="status_out",
        type=str,
        default=os.getenv("SR_STATUS_OUT"),
        help="Path to status JSONL, or SR_STATUS_OUT.",
    )

    args = parser.parse_args(argv)

    if args.command not in (None, "batch"):
        parser.error(f"unknown command: {args.command!r}; expected 'batch'")

    if not args.manifest:
        parser.error("--manifest not provided and SR_MANIFEST is not set")

    if not args.status_out:
        parser.error("--status-out not provided and SR_STATUS_OUT is not set")

    run_batch(Path(args.manifest), Path(args.status_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())