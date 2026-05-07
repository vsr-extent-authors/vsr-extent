#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Low-level helpers for streaming video I/O.

OpenCV is used only for sequential frame reads. ffmpeg is called directly as a
subprocess for streaming writes. This keeps the module small and container-
friendly.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


def _ffmpeg_bin() -> str:
    # Allow explicit ffmpeg override, e.g. `/usr/bin/ffmpeg` inside the image.
    return str(os.environ.get("FFMPEG_BIN") or "ffmpeg").strip() or "ffmpeg"


def open_video_capture(video_path: Path) -> Tuple[cv2.VideoCapture, float, np.ndarray]:
    """Open a video and read the first frame immediately."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"не удалось открыть видео: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        cap.release()
        raise RuntimeError(f"в видео нет читаемых кадров: {video_path}")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return cap, fps, frame_rgb


def read_next_frame_rgb(cap: cv2.VideoCapture) -> Optional[np.ndarray]:
    # Return the next RGB frame or `None` on EOF.
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def chw_float_to_rgb_u8(frame_chw: torch.Tensor) -> np.ndarray:
    """Convert one frame from PyTorch `[C, H, W]` to NumPy `HWC uint8`."""
    if frame_chw.ndim != 3 or int(frame_chw.shape[0]) != 3:
        raise ValueError(f"ожидался тензор CHW с 3 каналами, получено {tuple(frame_chw.shape)}")

    frame = frame_chw.detach().cpu().clamp(0.0, 1.0)
    frame = (frame * 255.0).round().to(torch.uint8)
    return frame.permute(1, 2, 0).contiguous().numpy()


class FFmpegWriter:
    """
    Stream fixed-size RGB24 frames to ffmpeg.

    Frames are passed through stdin as rawvideo, so no intermediate frame dumps
    are needed and memory stays bounded by a single frame.
    """

    def __init__(self, *, out_path: Path, fps: float, width: int, height: int, crf: int, preset: str):
        # Create the output directory up front.
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

        # Guard against zero or invalid FPS values.
        self.fps = float(fps) if float(fps) > 0 else 25.0
        self.width = int(width)
        self.height = int(height)

        # Use rawvideo stdin -> libx264 with yuv420p for broad MP4 compatibility.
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
        # Validate frames early. Rawvideo ffmpeg failures are hard to debug later.
        if frame_rgb_u8.dtype != np.uint8:
            raise ValueError("кадр должен быть в формате uint8")
        if frame_rgb_u8.ndim != 3 or int(frame_rgb_u8.shape[2]) != 3:
            raise ValueError(f"кадр должен иметь форму HxWx3, получено {frame_rgb_u8.shape}")
        if int(frame_rgb_u8.shape[0]) != self.height or int(frame_rgb_u8.shape[1]) != self.width:
            raise ValueError(
                f"несовпадение размера кадра: получено {frame_rgb_u8.shape[1]}x{frame_rgb_u8.shape[0]}, "
                f"ожидалось {self.width}x{self.height}"
            )
        if self._proc.stdin is None:
            raise RuntimeError("stdin процесса ffmpeg закрыт")

        try:
            # Send raw RGB bytes directly to ffmpeg stdin.
            self._proc.stdin.write(frame_rgb_u8.tobytes())
        except BrokenPipeError as exc:
            # If ffmpeg already died, surface stderr in the exception.
            err = ""
            with contextlib.suppress(Exception):
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            with contextlib.suppress(Exception):
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"процесс ffmpeg завершился с ошибкой: {err}") from exc

    def close(self) -> None:
        # Close stdin so ffmpeg can finalize the MP4 container.
        if self._proc.stdin is not None:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()

        rc = self._proc.wait()
        if rc != 0:
            # Treat a non-zero exit code as a hard failure.
            err = ""
            with contextlib.suppress(Exception):
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"ffmpeg завершился с кодом rc={rc}: {err}")
