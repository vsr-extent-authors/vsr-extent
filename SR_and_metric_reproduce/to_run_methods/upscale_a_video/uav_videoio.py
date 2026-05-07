#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import contextlib
import os
import subprocess
from pathlib import Path

import numpy as np


def _ffmpeg_bin() -> str:
    return str(os.environ.get("FFMPEG_BIN") or "ffmpeg").strip() or "ffmpeg"


class FFmpegWriter:
    """
    Streaming raw RGB24 frames -> ffmpeg -> H.264 MP4.

    write_rgb_u8 expects:
      frame_rgb_u8: HxWx3 uint8, RGB order.
    """

    def __init__(self, *, out_path: Path, fps: float, width: int, height: int, crf: int, preset: str):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

        self.fps = float(fps) if float(fps) > 0 else 25.0
        self.width = int(width)
        self.height = int(height)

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
            with contextlib.suppress(Exception):
                if self._p.stdin is not None:
                    self._p.stdin.close()

            err = ""
            if self._p.stderr is not None:
                with contextlib.suppress(Exception):
                    err = self._p.stderr.read().decode("utf-8", errors="ignore")

            raise RuntimeError(f"ffmpeg died (BrokenPipe): {err.strip()}") from e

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