#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RealBasicVSR batch wrapper for the SR orchestrator.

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

Runtime env knobs:
  RBVSR_CONFIG_PATH       default: /workspace/RealBasicVSR/configs/realbasicvsr_x4.py
  RBVSR_CHECKPOINT_PATH   default: /workspace/RealBasicVSR/checkpoints/RealBasicVSR_x4.pth
  RBVSR_SCALE             default: 4

  RBVSR_MAX_SEQ_LEN       default: 30
      Number of frames per model call.
      Set 0 or negative to process the whole video as one sequence
      (not recommended for long videos).

  RBVSR_TEMPORAL_OVERLAP  default: 2
      Overlap frames between chunks. Overlap outputs are averaged.

  RBVSR_USE_AMP           default: 0
      Optional CUDA autocast. Kept disabled by default for maximum compatibility
      with the old MMEditing/MMCV stack.

  RBVSR_EMPTY_CACHE       default: 1

  RBVSR_ALLOW_MULTI_GPU_VISIBLE default: 0
      By default each Slurm array task is expected to see exactly one CUDA GPU.
      If torch sees more than one visible GPU, the wrapper fails fast to avoid
      silent multi-hour hangs caused by broken GPU isolation. Set this env to 1
      only for manual debugging.

  FFMPEG_BIN              default: ffmpeg
      In Dockerfile we set it to /usr/bin/ffmpeg because conda ffmpeg often
      lacks libx264.

  RBVSR_FFMPEG_CRF        default: 18
  RBVSR_FFMPEG_PRESET     default: slow
  RBVSR_FPS_FALLBACK      default: 25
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

with contextlib.suppress(Exception):
    faulthandler.enable(all_threads=True)

# Must be set before CUDA allocations.
#
# IMPORTANT:
#   The Docker image uses torch==1.10.0.
#   torch==1.10.0 does not support:
#       garbage_collection_threshold
#   If that option is present, CUDA init fails with:
#       RuntimeError: Unrecognized CachingAllocator option: garbage_collection_threshold
#
# Keep only allocator options known to be safe for this old torch stack.
def _sanitize_pytorch_cuda_alloc_conf() -> None:
    raw = str(os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "").strip()

    if not raw:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
        return

    kept = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue

        key = item.split(":", 1)[0].strip()

        # Safe for torch 1.10.x.
        if key == "max_split_size_mb":
            kept.append(item)

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(kept) if kept else "max_split_size_mb:128"


_sanitize_pytorch_cuda_alloc_conf()

warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", FutureWarning)

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parent

# Make imports robust for:
#   /workspace/RealBasicVSR/batch_realbasicvsr.py
# and also for potential copied entrypoints.
for extra_path in (ROOT, Path("/workspace/RealBasicVSR"), Path("/workspace")):
    extra = str(extra_path)
    if extra not in sys.path:
        sys.path.insert(0, extra)


# -----------------------------------------------------------------------------
# CUDA/Slurm GPU visibility guard
# -----------------------------------------------------------------------------
#
# This block MUST run before importing torch.
#
# Expected production mode:
#   - each Slurm array task requests 1 GPU;
#   - inside the container torch must see exactly 1 CUDA device;
#   - if CUDA_VISIBLE_DEVICES is missing but Slurm/Pyxis exposes the GPU id via
#     SLURM_STEP_GPUS / SLURM_JOB_GPUS / NVIDIA_VISIBLE_DEVICES, we normalize
#     CUDA_VISIBLE_DEVICES before torch initializes CUDA.
#
# Why:
#   If GPU isolation is broken, torch/mmcv/model.to(cuda) can silently hang for a
#   very long time. Failing fast is better than occupying many nodes for hours.


def _pre_torch_cuda_env() -> None:
    """
    Best-effort GPU visibility normalization before CUDA is initialized.

    On a correct Slurm/Pyxis setup each 1-GPU task should see exactly one CUDA
    device inside the container. If CUDA_VISIBLE_DEVICES is missing but Slurm
    exposes the allocated GPU id, use it.

    We intentionally keep this conservative. The later runtime check enforces
    torch.cuda.device_count() == 1 unless RBVSR_ALLOW_MULTI_GPU_VISIBLE=1.
    """
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    cvd = str(os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if cvd:
        return

    # Some container runtimes expose this instead of CUDA_VISIBLE_DEVICES.
    nvd = str(os.environ.get("NVIDIA_VISIBLE_DEVICES") or "").strip()
    if nvd and nvd.lower() not in ("all", "none", "void"):
        os.environ["CUDA_VISIBLE_DEVICES"] = nvd
        return

    for key in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        value = str(os.environ.get(key) or "").strip()
        if not value:
            continue

        # Slurm may return "0", "3", "0,1", or sometimes "gpu:0".
        candidate = value.replace("gpu:", "").strip()
        if candidate:
            os.environ["CUDA_VISIBLE_DEVICES"] = candidate
            return


_pre_torch_cuda_env()

import cv2
import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv.runner import load_checkpoint

from realbasicvsr.models.builder import build_model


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


def _ffmpeg_bin() -> str:
    return _env_str("FFMPEG_BIN", "ffmpeg")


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
# Video IO
# -----------------------------------------------------------------------------


def open_video_capture(video_path: Path) -> Tuple[cv2.VideoCapture, float, np.ndarray]:
    """Open video and read first RGB frame."""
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
    Stream RGB24 frames to ffmpeg stdin.

    Input frames:
      H x W x 3, uint8, RGB.
    """

    def __init__(self, *, out_path: Path, fps: float, width: int, height: int, crf: int, preset: str):
        self.out_path = Path(out_path)
        _ensure_parent(self.out_path)

        self.fps = float(fps) if float(fps) > 0 else 25.0
        self.width = int(width)
        self.height = int(height)
        self._closed = False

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
        if self._closed:
            raise RuntimeError("ffmpeg writer already closed")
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

            rc: Optional[int] = None
            with contextlib.suppress(Exception):
                rc = self._proc.wait(timeout=5)

            err = ""
            if self._proc.stderr is not None:
                with contextlib.suppress(Exception):
                    err = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()

            raise RuntimeError(
                "ffmpeg завершился во время записи кадров "
                f"(BrokenPipe, rc={rc}, ffmpeg={_ffmpeg_bin()}): {err}"
            ) from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._proc.stdin is not None:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()

        rc = self._proc.wait()
        if rc != 0:
            err = ""
            if self._proc.stderr is not None:
                with contextlib.suppress(Exception):
                    err = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg завершился с кодом rc={rc}: {err}")


def chw01_to_rgb_u8(frame_chw: torch.Tensor) -> np.ndarray:
    """Convert one RGB frame from CHW float [0,1] to HWC uint8 RGB."""
    if frame_chw.ndim != 3 or int(frame_chw.shape[0]) != 3:
        raise ValueError(f"ожидался тензор CHW с 3 каналами, получено {tuple(frame_chw.shape)}")

    frame = frame_chw.detach().cpu().float().clamp(0.0, 1.0)
    frame_u8 = (frame * 255.0).round().to(torch.uint8)
    return frame_u8.permute(1, 2, 0).contiguous().numpy()


def write_clip_to_ffmpeg(writer: FFmpegWriter, clip_tchw: torch.Tensor) -> None:
    """Write TCHW float [0,1] RGB clip to ffmpeg."""
    if clip_tchw.ndim != 4:
        raise ValueError(f"ожидался клип TCHW, получено {tuple(clip_tchw.shape)}")
    if int(clip_tchw.shape[1]) != 3:
        raise ValueError(f"ожидался C=3, получено {tuple(clip_tchw.shape)}")

    for idx in range(int(clip_tchw.shape[0])):
        writer.write_rgb_u8(chw01_to_rgb_u8(clip_tchw[idx]))


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class RBVSRParams:
    config_path: Path
    checkpoint_path: Path
    scale: int

    max_seq_len: int
    temporal_overlap: int

    use_amp: bool
    empty_cache: bool

    ffmpeg_crf: int
    ffmpeg_preset: str
    fps_fallback: int

    @staticmethod
    def from_env() -> "RBVSRParams":
        max_seq_len = _env_int("RBVSR_MAX_SEQ_LEN", 30)
        if max_seq_len <= 0:
            # "Full video" mode. This intentionally may consume a lot of RAM/VRAM.
            max_seq_len = 10**9

        temporal_overlap = max(0, _env_int("RBVSR_TEMPORAL_OVERLAP", 2))
        if temporal_overlap >= max_seq_len:
            temporal_overlap = max(0, max_seq_len - 1)

        scale = _env_int("RBVSR_SCALE", 4)
        if scale <= 0:
            scale = 4

        return RBVSRParams(
            config_path=Path(_env_str("RBVSR_CONFIG_PATH", "/workspace/RealBasicVSR/configs/realbasicvsr_x4.py")),
            checkpoint_path=Path(
                _env_str("RBVSR_CHECKPOINT_PATH", "/workspace/RealBasicVSR/checkpoints/RealBasicVSR_x4.pth")
            ),
            scale=int(scale),
            max_seq_len=int(max_seq_len),
            temporal_overlap=int(temporal_overlap),
            use_amp=_env_bool("RBVSR_USE_AMP", False),
            empty_cache=_env_bool("RBVSR_EMPTY_CACHE", True),
            ffmpeg_crf=_env_int("RBVSR_FFMPEG_CRF", 18),
            ffmpeg_preset=_env_str("RBVSR_FFMPEG_PRESET", "slow"),
            fps_fallback=_env_int("RBVSR_FPS_FALLBACK", 25),
        )


# -----------------------------------------------------------------------------
# Model runtime
# -----------------------------------------------------------------------------


def _normalize_model_output_to_tchw(output: torch.Tensor, *, expected_t: int) -> torch.Tensor:
    """
    Normalize RealBasicVSR output to:
      T x C x H x W

    Known official shape:
      B x T x C x H x W

    This function also accepts:
      B x C x T x H x W
      T x C x H x W
      C x T x H x W
    """
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"model output must be torch.Tensor, got {type(output)}")

    out = output

    if out.ndim == 5:
        if int(out.shape[0]) < 1:
            raise ValueError(f"empty batch in model output: {tuple(out.shape)}")
        out = out[0]

    if out.ndim != 4:
        raise ValueError(f"unsupported model output shape: {tuple(out.shape)}")

    # T C H W
    if int(out.shape[0]) == int(expected_t) and int(out.shape[1]) in (1, 3, 4):
        pass
    # C T H W
    elif int(out.shape[1]) == int(expected_t) and int(out.shape[0]) in (1, 3, 4):
        out = out.permute(1, 0, 2, 3).contiguous()
    # Best-effort fallback for C T H W when expected_t is not reliable.
    elif int(out.shape[0]) in (1, 3, 4) and int(out.shape[1]) not in (1, 3, 4):
        out = out.permute(1, 0, 2, 3).contiguous()
    else:
        raise ValueError(f"cannot interpret model output shape as TCHW: {tuple(out.shape)}")

    if int(out.shape[1]) > 3:
        out = out[:, :3, :, :]
    if int(out.shape[1]) != 3:
        raise ValueError(f"expected RGB output with C=3, got {tuple(out.shape)}")

    return out


class RealBasicVSRRuntime:
    """Owns one RealBasicVSR model instance."""

    def __init__(self, params: RBVSRParams):
        self.params = params
        self.device = torch.device("cuda:0")

        with contextlib.suppress(Exception):
            torch.cuda.set_device(self.device)

        self.model = self._build_model()

    def _build_model(self) -> torch.nn.Module:
        cfg_path = Path(self.params.config_path)
        ckpt_path = Path(self.params.checkpoint_path)

        if not cfg_path.exists():
            raise RuntimeError(f"config RealBasicVSR не найден: {cfg_path}")
        if not ckpt_path.exists():
            raise RuntimeError(f"checkpoint RealBasicVSR не найден: {ckpt_path}")

        iprint(f"[realbasicvsr] loading config: {cfg_path}")
        cfg = mmcv.Config.fromfile(str(cfg_path))

        # Avoid any pretrained runtime downloads.
        cfg.model.pretrained = None
        with contextlib.suppress(Exception):
            cfg.model.generator.spynet_pretrained = None

        if not hasattr(cfg, "test_cfg") or cfg.test_cfg is None:
            cfg.test_cfg = dict(metrics=None)
        else:
            cfg.test_cfg.metrics = None

        iprint("[realbasicvsr] building model ...")
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        iprint("[realbasicvsr] model built")

        iprint("[realbasicvsr] before load_checkpoint")
        load_checkpoint(model, str(ckpt_path), map_location="cpu")
        iprint("[realbasicvsr] after load_checkpoint")

        model.cfg = cfg
        model.eval()

        iprint(f"[realbasicvsr] before model.to({self.device})")
        model.to(self.device)

        # Force CUDA synchronization so hangs/errors happen here, not later.
        with contextlib.suppress(Exception):
            torch.cuda.synchronize(self.device)

        iprint(f"[realbasicvsr] after model.to({self.device})")
        iprint(f"[realbasicvsr] checkpoint loaded: {ckpt_path}")
        return model

    @torch.inference_mode()
    def infer_frames(self, frames_rgb_u8: Sequence[np.ndarray]) -> torch.Tensor:
        """
        Run RealBasicVSR on one RGB uint8 clip.

        Args:
          frames_rgb_u8: list of H x W x 3 uint8 RGB frames

        Returns:
          T x 3 x H*4 x W*4 float32 CPU, values in [0,1]
        """
        if not frames_rgb_u8:
            raise ValueError("empty clip")

        h0, w0 = frames_rgb_u8[0].shape[:2]
        for idx, frame in enumerate(frames_rgb_u8):
            if frame.ndim != 3 or int(frame.shape[2]) != 3:
                raise ValueError(f"frame #{idx} is not HxWx3: shape={frame.shape}")
            if frame.shape[:2] != (h0, w0):
                raise ValueError(
                    f"all frames in a clip must have same size; "
                    f"frame #0={w0}x{h0}, frame #{idx}={frame.shape[1]}x{frame.shape[0]}"
                )

        array = np.stack([np.asarray(frame, dtype=np.uint8) for frame in frames_rgb_u8], axis=0)
        # T H W C -> 1 T C H W, RGB, [0,1]
        inp = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        inp = inp.unsqueeze(0).to(self.device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=bool(self.params.use_amp)):
            result = self.model(inp, test_mode=True)

        if isinstance(result, dict):
            if "output" not in result:
                raise RuntimeError(f"model result dict has no 'output' key: keys={list(result.keys())}")
            output = result["output"]
        elif isinstance(result, (tuple, list)) and result:
            output = result[0]
        else:
            output = result

        out_tchw = _normalize_model_output_to_tchw(output, expected_t=len(frames_rgb_u8))
        out_cpu = out_tchw.detach().to("cpu", dtype=torch.float32).clamp_(0.0, 1.0).contiguous()

        del inp, result, output, out_tchw

        if self.params.empty_cache:
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

        return out_cpu


# -----------------------------------------------------------------------------
# Processing
# -----------------------------------------------------------------------------


def _resize_clip_if_needed(clip_tchw: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    if int(clip_tchw.shape[-2]) == int(height) and int(clip_tchw.shape[-1]) == int(width):
        return clip_tchw
    return F.interpolate(
        clip_tchw.float(),
        size=(int(height), int(width)),
        mode="bilinear",
        align_corners=False,
    ).clamp_(0.0, 1.0)


def process_one_video(
    *,
    in_path: Path,
    out_path: Path,
    runtime: RealBasicVSRRuntime,
    params: RBVSRParams,
) -> None:
    in_path = Path(in_path)
    out_path = Path(out_path)
    _ensure_parent(out_path)

    cap: Optional[cv2.VideoCapture] = None
    writer: Optional[FFmpegWriter] = None

    try:
        cap, fps, first = open_video_capture(in_path)
        if fps <= 0:
            fps = float(params.fps_fallback)

        in_h, in_w = first.shape[:2]
        out_h = int(in_h) * int(params.scale)
        out_w = int(in_w) * int(params.scale)

        t = int(params.max_seq_len)
        o = int(params.temporal_overlap)
        if t <= 0:
            t = 1
        if o < 0:
            o = 0
        if o >= t:
            o = max(0, t - 1)

        t_log = "full" if t >= 10**8 else str(t)

        iprint(
            f"[realbasicvsr] video={in_path} fps={fps:.6f} "
            f"in={in_w}x{in_h} out={out_w}x{out_h} "
            f"T={t_log} O={o} amp={int(bool(params.use_amp))}"
        )

        writer = FFmpegWriter(
            out_path=out_path,
            fps=float(fps),
            width=int(out_w),
            height=int(out_h),
            crf=int(params.ffmpeg_crf),
            preset=str(params.ffmpeg_preset),
        )

        frames_buf: List[np.ndarray] = [first]
        prev_overlap_out: Optional[torch.Tensor] = None

        first_chunk = True
        eof = False
        total_written = 0
        chunk_idx = 0

        while True:
            while len(frames_buf) < t and not eof:
                frame = read_next_frame_rgb(cap)
                if frame is None:
                    eof = True
                    break
                frames_buf.append(frame)

            if not frames_buf:
                break

            chunk_idx += 1
            d = len(frames_buf)
            iprint(f"[realbasicvsr] chunk={chunk_idx} frames={d} eof={int(eof)}")

            out_clip = runtime.infer_frames(frames_buf)

            if int(out_clip.shape[0]) < d:
                raise RuntimeError(
                    f"model returned fewer frames than requested: got={out_clip.shape[0]}, expected={d}"
                )
            if int(out_clip.shape[0]) > d:
                out_clip = out_clip[:d]

            out_clip = _resize_clip_if_needed(out_clip, height=out_h, width=out_w)

            if first_chunk:
                if eof:
                    write_clip_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                    break

                if o == 0:
                    write_clip_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                elif d <= o:
                    # Not enough frames to emit safely; keep all as tail.
                    prev_overlap_out = out_clip
                else:
                    head = out_clip[: d - o]
                    tail = out_clip[d - o :]
                    write_clip_to_ffmpeg(writer, head)
                    total_written += int(head.shape[0])
                    prev_overlap_out = tail

                first_chunk = False

            else:
                if eof:
                    if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
                        overlap = min(o, int(prev_overlap_out.shape[0]), int(out_clip.shape[0]))
                        if overlap > 0:
                            blended = 0.5 * (prev_overlap_out[:overlap] + out_clip[:overlap])
                            write_clip_to_ffmpeg(writer, blended)
                            total_written += int(blended.shape[0])

                            rest = out_clip[overlap:]
                            if int(rest.shape[0]) > 0:
                                write_clip_to_ffmpeg(writer, rest)
                                total_written += int(rest.shape[0])
                        else:
                            write_clip_to_ffmpeg(writer, out_clip)
                            total_written += int(out_clip.shape[0])
                    else:
                        write_clip_to_ffmpeg(writer, out_clip)
                        total_written += int(out_clip.shape[0])

                    prev_overlap_out = None
                    break

                if o == 0:
                    write_clip_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                else:
                    overlap = 0
                    if prev_overlap_out is not None:
                        overlap = min(o, int(prev_overlap_out.shape[0]), int(out_clip.shape[0]))

                    if overlap > 0 and prev_overlap_out is not None:
                        blended = 0.5 * (prev_overlap_out[:overlap] + out_clip[:overlap])
                        write_clip_to_ffmpeg(writer, blended)
                        total_written += int(blended.shape[0])

                    if d > o:
                        mid_start = int(o)
                        mid_end = int(d - o)
                        if mid_end > mid_start:
                            mid = out_clip[mid_start:mid_end]
                            write_clip_to_ffmpeg(writer, mid)
                            total_written += int(mid.shape[0])

                        prev_overlap_out = out_clip[d - o :]
                    else:
                        prev_overlap_out = out_clip

            if eof:
                break

            frames_buf = frames_buf[-o:] if o > 0 else []

            if params.empty_cache:
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

        if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
            write_clip_to_ffmpeg(writer, prev_overlap_out)
            total_written += int(prev_overlap_out.shape[0])

        writer.close()
        writer = None

        iprint(f"[realbasicvsr] wrote {total_written} frames -> {out_path}")

    except Exception:
        with contextlib.suppress(Exception):
            if writer is not None:
                writer.close()
        with contextlib.suppress(Exception):
            out_path.unlink(missing_ok=True)
        raise

    finally:
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()

        if params.empty_cache:
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()


# -----------------------------------------------------------------------------
# Batch runner
# -----------------------------------------------------------------------------


def run_batch(manifest_path: Path, status_out: Path) -> None:
    params = RBVSRParams.from_env()

    manifest_path = Path(manifest_path)
    status_out = Path(status_out)
    _ensure_parent(status_out)

    # Log Slurm/container CUDA environment before touching the model.
    iprint(f"[realbasicvsr] CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')}")
    iprint(f"[realbasicvsr] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    iprint(f"[realbasicvsr] NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES')}")
    iprint(f"[realbasicvsr] SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS')}")
    iprint(f"[realbasicvsr] SLURM_STEP_GPUS={os.environ.get('SLURM_STEP_GPUS')}")
    iprint(f"[realbasicvsr] SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}")
    iprint(f"[realbasicvsr] SLURM_ARRAY_JOB_ID={os.environ.get('SLURM_ARRAY_JOB_ID')}")
    iprint(f"[realbasicvsr] SLURM_ARRAY_TASK_ID={os.environ.get('SLURM_ARRAY_TASK_ID')}")
    iprint(f"[realbasicvsr] PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}")

    if not torch.cuda.is_available():
        raise RuntimeError("RealBasicVSR требует CUDA GPU, но CUDA недоступна в контейнере.")

    cuda_count = int(torch.cuda.device_count() or 0)
    iprint(f"[realbasicvsr] torch.cuda.device_count={cuda_count}")

    if cuda_count != 1 and os.environ.get("RBVSR_ALLOW_MULTI_GPU_VISIBLE", "0") != "1":
        raise RuntimeError(
            "RealBasicVSR task expected exactly 1 visible CUDA device, "
            f"but torch sees {cuda_count}. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
            f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES')!r}, "
            f"SLURM_JOB_GPUS={os.environ.get('SLURM_JOB_GPUS')!r}, "
            f"SLURM_STEP_GPUS={os.environ.get('SLURM_STEP_GPUS')!r}. "
            "This likely means Slurm/Pyxis GPU isolation is not working for this job. "
            "Failing fast to avoid silent multi-hour hangs. "
            "For manual debugging only, set RBVSR_ALLOW_MULTI_GPU_VISIBLE=1."
        )

    torch.cuda.set_device(0)
    iprint(f"[realbasicvsr] torch.cuda.current_device={torch.cuda.current_device()}")
    iprint(f"[realbasicvsr] torch.cuda.get_device_name={torch.cuda.get_device_name(0)}")

    if not params.config_path.exists():
        raise RuntimeError(f"config не найден: {params.config_path}")
    if not params.checkpoint_path.exists():
        raise RuntimeError(f"checkpoint не найден: {params.checkpoint_path}")

    torch.backends.cudnn.benchmark = False

    with contextlib.suppress(Exception):
        torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]

    iprint(f"[realbasicvsr] config={params.config_path}")
    iprint(f"[realbasicvsr] checkpoint={params.checkpoint_path}")
    iprint(
        f"[realbasicvsr] scale={params.scale} max_seq_len="
        f"{'full' if params.max_seq_len >= 10**8 else params.max_seq_len} "
        f"overlap={params.temporal_overlap} empty_cache={int(bool(params.empty_cache))}"
    )
    iprint(f"[realbasicvsr] ffmpeg={_ffmpeg_bin()} resolved={shutil.which(_ffmpeg_bin()) or 'NOT_IN_PATH'}")

    items = _read_manifest_jsonl(manifest_path)
    iprint(f"[realbasicvsr] manifest={manifest_path}")
    iprint(f"[realbasicvsr] status_out={status_out}")

    if not items:
        iprint(f"[realbasicvsr] manifest is empty: {manifest_path}")
        status_out.write_text("", encoding="utf-8")
        return

    runtime = RealBasicVSRRuntime(params)

    with status_out.open("w", encoding="utf-8") as status_file:
        for idx, rec in enumerate(items, start=1):
            input_hash = str(rec.get("input_hash") or "")
            input_type = str(rec.get("input_type") or "").strip().lower()
            input_path = rec.get("input_path")
            output_path = rec.get("output_path")

            if not input_hash or not input_path or not output_path:
                eprint(
                    f"[realbasicvsr] bad manifest line #{idx}: "
                    "missing input_hash/input_path/output_path"
                )
                if input_hash:
                    status_file.write(
                        json.dumps(
                            {
                                "input_hash": input_hash,
                                "status": "failed",
                                "error": "bad manifest line: missing input_hash/input_path/output_path",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    status_file.flush()
                continue

            if input_type != "video":
                iprint(
                    f"[realbasicvsr] skip ih={input_hash}: "
                    f"input_type={input_type!r} (expected 'video')"
                )
                status_file.write(
                    json.dumps({"input_hash": input_hash, "status": "skipped"}, ensure_ascii=False) + "\n"
                )
                status_file.flush()
                continue

            iprint(f"[realbasicvsr] process #{idx}/{len(items)} ih={input_hash}")
            iprint(f"[realbasicvsr] in={input_path}")
            iprint(f"[realbasicvsr] out={output_path}")

            try:
                process_one_video(
                    in_path=Path(str(input_path)),
                    out_path=Path(str(output_path)),
                    runtime=runtime,
                    params=params,
                )
                status_file.write(
                    json.dumps({"input_hash": input_hash, "status": "success"}, ensure_ascii=False) + "\n"
                )
                status_file.flush()

            except Exception as exc:
                eprint(f"[realbasicvsr] ERROR ih={input_hash}: {exc}")
                with contextlib.suppress(Exception):
                    if params.empty_cache:
                        torch.cuda.empty_cache()

                status_file.write(
                    json.dumps(
                        {"input_hash": input_hash, "status": "failed", "error": str(exc)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                status_file.flush()


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def _normalize_cli_argv(argv: List[str]) -> List[str]:
    """
    Accept:
      batch --manifest M --status-out S
      batch batch --manifest M --status-out S
      batch M S
    """
    xs = list(argv)

    if xs and xs[0] == "batch":
        xs = xs[1:]

    if len(xs) >= 2 and not xs[0].startswith("-") and not xs[1].startswith("-"):
        xs = ["--manifest", xs[0], "--status-out", xs[1], *xs[2:]]

    return xs


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = _normalize_cli_argv(argv)

    parser = argparse.ArgumentParser(
        prog="batch_realbasicvsr",
        description="RealBasicVSR batch wrapper for SR orchestrator.",
    )
    parser.add_argument("--manifest", type=str, default=os.getenv("SR_MANIFEST"))
    parser.add_argument("--status-out", dest="status_out", type=str, default=os.getenv("SR_STATUS_OUT"))

    args = parser.parse_args(argv)

    if not args.manifest:
        parser.error("--manifest не передан и SR_MANIFEST не задан")
    if not args.status_out:
        parser.error("--status-out не передан и SR_STATUS_OUT не задан")

    run_batch(Path(args.manifest), Path(args.status_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())