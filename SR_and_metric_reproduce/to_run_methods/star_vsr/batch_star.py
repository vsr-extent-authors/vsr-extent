#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STAR wrapper for SR orchestrator (manifest/status contract).

Contract:
  batch --manifest <PATH> --status-out <PATH>
Environment fallbacks:
  SR_MANIFEST, SR_STATUS_OUT

Manifest JSONL (one per input):
  {
    "input_hash": "...",
    "input_type": "video" | "image",
    "rel_path": "...",
    "input_path": "/mnt/in_root/...",
    "output_path": "/mnt/out_root/<method>/<short>/by_hash/<hash>/out.mp4"
  }

Status JSONL (one per input):
  {"input_hash":"...", "status":"success"|"skipped"|"failed", "error":"...optional..."}

Notes:
  - This wrapper is designed for cluster execution (Slurm/enroot).
  - NO runtime downloads of weights/datasets are allowed.
  - Streams output to ffmpeg (no PNG frame dumps).
  - Uses temporal chunking + spatial tiling.

Tunable via environment variables (inside container):
  STAR_MODEL_PATH              (default: /workspace/star/pretrained_weights/heavy_deg.pt)
  STAR_POSITIVE_PROMPT         (default: "a good video")
  STAR_NEGATIVE_PROMPT         (default: "low quality, blurry, distorted")
  STAR_SCALE                   (default: 4)

  STAR_SOLVER_MODE            (default: "fast")   [fast | normal]
  STAR_STEPS                  (default: 15)
  STAR_GUIDE_SCALE            (default: 7.5)
  STAR_TOTAL_NOISE_LEVELS     (default: 900)

  STAR_TEMPORAL_FRAMES        (default: 32)       [chunk size, analogous to max_chunk_len]
  STAR_TEMPORAL_OVERLAP       (default: 16)       [overlap frames between chunks] (STAR_TEMPORAL_FRAMES x 0.5)

  STAR_TILE_SIZE              (default: 0)        [0 = whole frame, else spatial tile size in HR pixels]
  STAR_TILE_OVERLAP           (default: 20)       [overlap in HR pixels]

  STAR_USE_AMP               (default: 0)         [1 enables autocast fp16]
  STAR_EMPTY_CACHE           (default: 1)

  STAR_CPU_ACCUM_BUDGET_GB   (default: 16)
      CPU RAM budget used for auto-cap (only when STAR_TEMPORAL_FRAMES is NOT explicitly set).

  STAR_MAX_SINGLE_TENSOR_GB  (default: 4)
      Hard safety cap (applied even when STAR_TEMPORAL_FRAMES is explicit) to avoid
      creating huge single CPU tensors (E/W/out_clip) that can cross ~4GiB and crash
      with SIGBUS on some systems.

  STAR_DISABLE_TENSOR_LIMIT  (default: 0)
      Set to 1 to disable the tensor-size cap (NOT recommended; for debugging only).

  FFMPEG_BIN                 (default: ffmpeg)
      ffmpeg executable to use. Recommended in this image: /usr/bin/ffmpeg
      (conda ffmpeg under /opt/conda/bin often lacks libx264).

  STAR_FFMPEG_CRF            (default: 18)
  STAR_FFMPEG_PRESET         (default: slow)
  STAR_FPS_FALLBACK          (default: 25)

Auto safety (important for large videos):
  - If STAR_TEMPORAL_FRAMES is NOT explicitly set, we auto-cap it per input video based on
    STAR_CPU_ACCUM_BUDGET_GB (helps avoid CPU RAM OOM).
  - Independently of that, we also cap temporal_frames by STAR_MAX_SINGLE_TENSOR_GB to avoid
    huge single CPU tensors that may crash with SIGBUS (even if RAM seems sufficient).

Expected code location in image:
  /workspace/star/  (WORKDIR in Dockerfile)
and we also install this script as /usr/local/bin/batch.
"""
from __future__ import annotations

# Best-effort: print Python tracebacks even on some fatal signals.
# (Not guaranteed for all SIGBUS/segfault cases, but often helps.)
import contextlib
import faulthandler

with contextlib.suppress(Exception):
    faulthandler.enable(all_threads=True)

import argparse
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
import torch.nn.functional as F
from einops import rearrange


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
# STAR imports (assumed to be available under /workspace/star)
# ----------------------------------------------------------------------
def _setup_star_import_path() -> Path:
    root = Path(os.environ.get("STAR_ROOT", "/workspace/star")).resolve()
    if not root.is_dir():
        raise RuntimeError(f"STAR_ROOT not found: {root}. Expected STAR code under /workspace/star.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root

_setup_star_import_path()

# These imports will work after path setup
from video_to_video.modules import FrozenOpenCLIPEmbedder, ControlledV2VUNet
from video_to_video.diffusion.diffusion_sdedit import GaussianDiffusion
from video_to_video.diffusion.schedules_sdedit import noise_schedule


# ----------------------------------------------------------------------
# STAR config + model creation
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class STARParams:
    # Paths
    weights_path: Path
    positive_prompt: str
    negative_prompt: str

    # Model hyperparameters
    scale: int
    solver_mode: str        # "fast" or "normal"
    steps: int
    guide_scale: float
    total_noise_levels: int

    # Temporal chunking
    temporal_frames: int
    temporal_overlap: int

    # Spatial tiling
    tile_size: int
    tile_overlap: int
    # If STAR_TEMPORAL_FRAMES is explicitly set in env, this becomes True.
    temporal_frames_explicit: bool

    # Memory / performance
    use_amp: bool
    empty_cache: bool
    # Budget for CPU accumulators/output per clip, used for auto-cap when not explicit.
    cpu_accum_budget_gb: int
    # Hard safety cap for single CPU tensor sizes (E/W/out_clip).
    max_single_tensor_gb: int
    disable_tensor_limit: bool

    # FFmpeg
    ffmpeg_crf: int
    ffmpeg_preset: str
    fps_fallback: int

    @staticmethod
    def from_env() -> "STARParams":
        weights_path = Path(_env_str("STAR_MODEL_PATH", "/workspace/star/pretrained_weights/heavy_deg.pt"))
        positive_prompt = _env_str("STAR_POSITIVE_PROMPT", "a good video")
        negative_prompt = _env_str("STAR_NEGATIVE_PROMPT", "low quality, blurry, distorted")

        scale = _env_int("STAR_UPSCALE", 4)
        solver_mode = _env_str("STAR_SOLVER_MODE", "fast")
        steps = _env_int("STAR_STEPS", 15)
        guide_scale = float(_env_str("STAR_GUIDE_SCALE", "7.5"))
        total_noise_levels = _env_int("STAR_TOTAL_NOISE_LEVELS", 900)

        # Detect whether temporal_frames was explicitly specified.
        tf_raw = os.environ.get("STAR_TEMPORAL_FRAMES")
        temporal_frames_explicit = tf_raw is not None and str(tf_raw).strip() != ""

        temporal_frames = _env_int("STAR_TEMPORAL_FRAMES", 32)
        temporal_overlap = _env_int("STAR_TEMPORAL_OVERLAP", 16)

        tile_size = _env_int("STAR_TILE_SIZE", 0)
        tile_overlap = _env_int("STAR_TILE_OVERLAP", 20)

        use_amp = _env_bool("STAR_USE_AMP", False)
        empty_cache = _env_bool("STAR_EMPTY_CACHE", True)

        # NEW: safety cap for single CPU tensors to avoid SIGBUS around 4GiB boundary
        cpu_budget_gb = _env_int("STAR_CPU_ACCUM_BUDGET_GB", 16)
        max_single_tensor_gb = _env_int("STAR_MAX_SINGLE_TENSOR_GB", 4)
        disable_tensor_limit = _env_bool("STAR_DISABLE_TENSOR_LIMIT", False)

        ffmpeg_crf = _env_int("STAR_FFMPEG_CRF", 18)
        ffmpeg_preset = _env_str("STAR_FFMPEG_PRESET", "slow")
        fps_fallback = _env_int("STAR_FPS_FALLBACK", 25)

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
        if tile_size > 0 and tile_overlap >= 720:
            tile_overlap = max(0, tile_size // 2)

        if cpu_budget_gb <= 0:
            cpu_budget_gb = 16

        if max_single_tensor_gb <= 0:
            max_single_tensor_gb = 4

        if ffmpeg_crf < 0:
            ffmpeg_crf = 18

        return STARParams(
            weights_path=weights_path,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            scale=scale,
            solver_mode=solver_mode,
            steps=steps,
            guide_scale=guide_scale,
            total_noise_levels=total_noise_levels,
            temporal_frames=temporal_frames,
            temporal_overlap=temporal_overlap,
            temporal_frames_explicit=temporal_frames_explicit,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            use_amp=use_amp,
            empty_cache=empty_cache,
            cpu_accum_budget_gb=cpu_budget_gb,
            max_single_tensor_gb=max_single_tensor_gb,
            disable_tensor_limit=disable_tensor_limit,
            ffmpeg_crf=ffmpeg_crf,
            ffmpeg_preset=ffmpeg_preset,
            fps_fallback=fps_fallback,
        )


class STARModel:
    """Container for all STAR components (text_encoder, generator, diffusion, vae, negative_y)."""
    def __init__(self, params: STARParams):
        self.params = params

        self.dtype = torch.float16 if params.use_amp else torch.float32

        # Determine cross-GPU distribution
        num_gpus = torch.cuda.device_count()
        self.dev_gen = torch.device("cuda:0" if num_gpus > 1 else "cuda:0")
        self.dev_vae = torch.device("cuda:0" if num_gpus > 1 else "cuda:0")
        self.dev_txt = torch.device("cuda:1" if num_gpus > 1 else "cuda:0")

        iprint(f"[star] GPU distribution: Generator={self.dev_gen}, VAE={self.dev_vae}, TextEnc={self.dev_txt}")

        # 1. Text encoder
        self.text_encoder = FrozenOpenCLIPEmbedder(
            device=self.dev_txt, 
            pretrained="/workspace/star/pretrained_weights/models/clip/open_clip_pytorch_model.bin"
        )
        self.text_encoder.model.to(self.dev_txt)
        iprint(f"[star] Build encoder with FrozenOpenCLIPEmbedder")

        # 2. Generator (UNet + ControlNet)
        self.generator = ControlledV2VUNet()
        self.generator.to(self.dev_gen)
        self.generator.eval()

        # Load weights
        ckpt = torch.load(str(params.weights_path), map_location="cpu")
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        ret = self.generator.load_state_dict(ckpt, strict=False)
        # self.generator.half() # original
        iprint(f"[star] Load model path {params.weights_path}, with local status {ret}")

        # 3. Noise schedule
        sigmas = noise_schedule(
            schedule="logsnr_cosine_interp",
            n=params.total_noise_levels,
            zero_terminal_snr=True,
            scale_min=2.0,
            scale_max=4.0,
        )
        self.diffusion = GaussianDiffusion(sigmas=sigmas)
        iprint(f"[star] Build diffusion with GaussianDiffusion")

        # 4. Temporal VAE
        from diffusers import AutoencoderKLTemporalDecoder
        self.vae = AutoencoderKLTemporalDecoder.from_pretrained(
            "/workspace/star/pretrained_weights/models/vae",
            # subfolder="vae", # already pass only vae folder
            variant="fp16",
            torch_dtype=self.dtype,
            local_files_only=True
        )
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.vae.to(self.dev_vae)
        iprint(f"[star] Build Temporal VAE")

        torch.cuda.empty_cache()


def build_star_model(params: STARParams) -> STARModel:
    return STARModel(params)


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
# STAR inference helpers (ported from upstream test_clip with safety tweaks)
# ----------------------------------------------------------------------


def vae_encode(model: STARModel, x: torch.Tensor) -> torch.Tensor:
    """
    Encode a batch of frames using the temporal VAE.

    Args:
        x: (D, 3, H, W) on GPU, values in [-1, 1].

    Returns:
        (1, C, D, H_lat, W_lat) on GPU, multiplied by scaling_factor.
    """
    # x: (D,3,H,W)
    x = rearrange(x, "f c h w -> 1 c f h w")   # (1,3,D,H,W)
    x_reshaped = rearrange(x, "b c f h w -> (b f) c h w")  # (D,3,H,W)

    z_list = []
    for i in range(0, x_reshaped.shape[0], 1):
        # vae.encode expects (b c h w) and returns latent distribution
        z = model.vae.encode(x_reshaped[i:i+1]).latent_dist.sample()  # (1, C, H//8, W//8)
        z_list.append(z)
    z = torch.cat(z_list, dim=0)  # (D, C, H_lat, W_lat)
    z = rearrange(z, "(b f) c h w -> b c f h w", b=1, f=x.shape[2])  # (1, C, D, H_lat, W_lat)
    z = z * model.vae.config.scaling_factor
    return z


def vae_decode_chunk(model: STARModel, z: torch.Tensor, chunk_size: int = 3) -> torch.Tensor:
    """
    Decode latent tensor back to video frames.

    Args:
        z: (1, C, D, H_lat, W_lat) on GPU.
        chunk_size: number of frames to decode at once (default 3).

    Returns:
        (D, 3, H, W) on GPU (same device as z).
    """
    z = rearrange(z, "b c f h w -> (b f) c h w")  # (D, C, H_lat, W_lat)
    video = []
    for ind in range(0, z.shape[0], chunk_size):
        num_f = min(chunk_size, z.shape[0] - ind)
        z_chunk = z[ind:ind+num_f] / model.vae.config.scaling_factor
        out = model.vae.decode(z_chunk, num_frames=num_f).sample  # (num_f, 3, H, W)
        video.append(out)
    return torch.cat(video, dim=0)  # (D, 3, H, W)


def pad_to_fit(h: int, w: int) -> Tuple[int, int, int, int]:
    """
    Returns padding (left, right, top, bottom) to reach dimensions that are multiples of 64,
    with a bias towards 720x1280 as preferred size.
    """
    BEST_H, BEST_W = 720, 1280

    if h < BEST_H:
        h1 = (BEST_H - h) // 2
        h2 = BEST_H - h - h1
    elif h == BEST_H:
        h1 = h2 = 0
    else:
        h1 = 0
        h2 = (h + 48) // 64 * 64 + 64 - 48 - h   # from original code

    if w < BEST_W:
        w1 = (BEST_W - w) // 2
        w2 = BEST_W - w - w1
    elif w == BEST_W:
        w1 = w2 = 0
    else:
        w1 = 0
        w2 = w // 64 * 64 + 64 - w

    return (w1, w2, h1, h2)


def feather_weight_2d(height: int, width: int, fade: int, 
                      touch_left: bool, touch_right: bool, touch_top: bool, touch_bottom: bool) -> torch.Tensor:
    h, w, f = int(height), int(width), int(fade)
    if h <= 0 or w <= 0: return torch.zeros((0, 0), dtype=torch.float32)
    if f <= 0: return torch.ones((h, w), dtype=torch.float32)
    
    f = min(f, w // 2, h // 2)
    if f <= 0: return torch.ones((h, w), dtype=torch.float32)

    wx = torch.ones(w, dtype=torch.float32)
    wy = torch.ones(h, dtype=torch.float32)

    if not touch_left: wx[:f] = torch.linspace(0.0, 1.0, f)
    if not touch_right: wx[-f:] = torch.linspace(1.0, 0.0, f)
    if not touch_top: wy[:f] = torch.linspace(0.0, 1.0, f)
    if not touch_bottom: wy[-f:] = torch.linspace(1.0, 0.0, f)

    return (wy.unsqueeze(1) * wx.unsqueeze(0))

@torch.inference_mode()
def star_infer_clip_rgb_u8(
    frames_rgb_u8: List[np.ndarray],
    model: STARModel,
    params: STARParams,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run STAR on a clip of RGB uint8 frames.

    Returns:
        hr_tensor: (D, 3, H*scale, W*scale) float32 CPU, values in [-1,1] (will be color-fixed later).
    """
    if not frames_rgb_u8:
        raise RuntimeError("Empty frames list")

    h_lr, w_lr = frames_rgb_u8[0].shape[:2]
    for fr in frames_rgb_u8:
        if fr.shape[:2] != (h_lr, w_lr):
            raise ValueError("All frames must have the same dimensions")

    # Preprocess: uint8 -> float32 in [-1,1]
    frames_np = np.stack(frames_rgb_u8, axis=0).astype(np.float32)  # (D,H,W,3)
    lr_orig = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float()  # (D,3,H,W)
    lr_orig = lr_orig / 255.0 * 2.0 - 1.0  # [0,255] -> [-1,1]

    target_h = h_lr * params.scale
    target_w = w_lr * params.scale

    lr_up = F.interpolate(lr_orig, size=(target_h, target_w), mode="bilinear", align_corners=False)

    # ------------------------------------------------------------------
    # Textual embeddings alignment
    # ------------------------------------------------------------------
    y_raw = model.text_encoder([params.positive_prompt])
    ny_raw = model.text_encoder([params.negative_prompt])
    
    y = y_raw[0] if isinstance(y_raw, list) else y_raw
    negative_y = ny_raw[0] if isinstance(ny_raw, list) else ny_raw
    
    y = y.detach().to(device=model.dev_txt)
    negative_y = negative_y.detach().to(device=model.dev_txt)

    # Fill short embedding with zeroes
    max_len = max(y.shape[1], negative_y.shape[1])
    if y.shape[1] < max_len:
        pad_tensor = torch.zeros((y.shape[0], max_len - y.shape[1], y.shape[2]), device=y.device, dtype=y.dtype)
        y = torch.cat([y, pad_tensor], dim=1)
    if negative_y.shape[1] < max_len:
        pad_tensor = torch.zeros((negative_y.shape[0], max_len - negative_y.shape[1], negative_y.shape[2]), device=negative_y.device, dtype=negative_y.dtype)
        negative_y = torch.cat([negative_y, pad_tensor], dim=1)

    D = lr_up.shape[0]
    
    modes_to_try = [False] if params.tile_size == 0 else []
    if target_h > 720 or target_w > 1280:
        modes_to_try.append(True)

    last_err: Optional[BaseException] = None
    
    for is_tiled in modes_to_try:
        try:
            if not is_tiled:
                # ----------------------------------------------------
                # Full frame
                # ----------------------------------------------------
                pad_left, pad_right, pad_top, pad_bottom = pad_to_fit(target_h, target_w)
                lr_padded = F.pad(lr_up, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0)
                
                lr_gpu = lr_padded.to(model.dev_vae, dtype=torch.float16 if params.use_amp else torch.float32)
                latent = vae_encode(model, lr_gpu)  # (1, C, D, H_lat, W_lat)

                t = torch.full((1,), params.total_noise_levels - 1, dtype=torch.long, device=model.dev_gen)
                noised = model.diffusion.diffuse(latent, t)

                # Text conditioning
                model_kwargs = [{"y": y}, {"y": negative_y}, {"hint": latent}]

                solver = "dpmpp_2m_sde"  # fixed as in original
                with torch.cuda.amp.autocast(enabled=params.use_amp):
                    gen_latent = model.diffusion.sample_sr(
                        noise=noised,
                        model=model.generator,
                        model_kwargs=model_kwargs,
                        guide_scale=params.guide_scale,
                        guide_rescale=0.2,
                        solver=solver,
                        solver_mode=params.solver_mode,
                        steps=params.steps,
                        t_max=params.total_noise_levels - 1,
                        t_min=0,
                        discretization="trailing",
                        chunk_inds=None,
                    )

                hr_padded = vae_decode_chunk(model, gen_latent, chunk_size=3)  # (D,3,H_pad,W_pad) on GPU
                hr_padded = hr_padded.detach().cpu().float()

                # Crop padding
                hr = hr_padded[:, :, pad_top:pad_top+target_h, pad_left:pad_left+target_w]
                return hr, lr_orig

            else:
                # ----------------------------------------------------
                # Tiling (720x1280)
                # ----------------------------------------------------
                th, tw = 720, 1280
                ov = int(params.tile_overlap)
                if ov <= 0: ov = 32
                iprint(f"[star] Applying tiling... tile overlap={ov}")
                
                stride_h = th - ov
                stride_w = tw - ov
                
                h_idx_list = list(range(0, max(0, target_h - th) + 1, stride_h))
                w_idx_list = list(range(0, max(0, target_w - tw) + 1, stride_w))
                if not h_idx_list or h_idx_list[-1] != max(0, target_h - th): h_idx_list.append(max(0, target_h - th))
                if not w_idx_list or w_idx_list[-1] != max(0, target_w - tw): w_idx_list.append(max(0, target_w - tw))
                
                hr_accum = torch.zeros((D, 3, target_h, target_w), dtype=torch.float32, device="cpu")
                weight_accum = torch.zeros_like(hr_accum)
                
                for h0 in h_idx_list:
                    for w0 in w_idx_list:
                        h1 = min(h0 + th, target_h)
                        w1 = min(w0 + tw, target_w)
                        
                        lr_crop = lr_up[:, :, h0:h1, w0:w1]
                        
                        # Each cut piece is padded to exactly 720x1280
                        c_pl, c_pr, c_pt, c_pb = pad_to_fit(h1 - h0, w1 - w0)
                        lr_crop_padded = F.pad(lr_crop, (c_pl, c_pr, c_pt, c_pb), mode="constant", value=1.0)
                        
                        lr_gpu = lr_crop_padded.to(model.dev_vae, dtype=torch.float16 if params.use_amp else torch.float32)
                        latent = vae_encode(model, lr_gpu)  # (1, C, D, H_lat, W_lat)

                        t = torch.full((1,), params.total_noise_levels - 1, dtype=torch.long, device=model.dev_gen)
                        noised = model.diffusion.diffuse(latent, t)

                        model_kwargs = [{"y": y}, {"y": negative_y}, {"hint": latent}]

                        solver = "dpmpp_2m_sde"  # fixed as in original
                        with torch.cuda.amp.autocast(enabled=params.use_amp):
                            gen_latent = model.diffusion.sample_sr(
                                noise=noised,
                                model=model.generator,
                                model_kwargs=model_kwargs,
                                guide_scale=params.guide_scale,
                                guide_rescale=0.2,
                                solver=solver,
                                solver_mode=params.solver_mode,
                                steps=params.steps,
                                t_max=params.total_noise_levels - 1,
                                t_min=0,
                                discretization="trailing",
                                chunk_inds=None,
                            )
                        hr_crop_padded = vae_decode_chunk(model, gen_latent, chunk_size=3)  # (D,3,H_pad,W_pad) on GPU
                        hr_crop_padded = hr_crop_padded.detach().cpu().float()
                        # We cut off the padding and return the actual size of the piece (h1-h0, w1-w0)
                        hr_crop = hr_crop_padded[:, :, c_pt:c_pt+(h1-h0), c_pl:c_pl+(w1-w0)]
                        
                        touch_left = (w0 == 0)
                        touch_right = (w1 == target_w)
                        touch_top = (h0 == 0)
                        touch_bottom = (h1 == target_h)
                        
                        mask = feather_weight_2d(h1-h0, w1-w0, fade=ov,
                                                 touch_left=touch_left, touch_right=touch_right,
                                                 touch_top=touch_top, touch_bottom=touch_bottom)
                        
                        hr_accum[:, :, h0:h1, w0:w1] += hr_crop * mask
                        weight_accum[:, :, h0:h1, w0:w1] += mask
                hr_final = hr_accum / (weight_accum + 1e-8)
                return hr_final, lr_orig

        except RuntimeError as e:
            last_err = e
            if _is_oom_error(e):
                eprint(f"[star] OOM with tiling={is_tiled}. Retrying...")
                params.tile_size = 1
                with contextlib.suppress(Exception): torch.cuda.empty_cache()
                continue
            raise

    raise RuntimeError(f"[star] STAR failed even with tiling mode. Last error: {last_err}")


# ----------------------------------------------------------------------
# Video inference (temporal chunking + overlap blending + ffmpeg streaming)
# ----------------------------------------------------------------------

def _tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """Convert float32 tensor in [-1,1] to uint8 numpy (H,W,3)."""
    t = t.clamp(-1, 1)
    t = (t + 1) / 2 * 255
    return t.permute(1, 2, 0).byte().numpy()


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


def calc_mean_std(feat: torch.Tensor, eps=1e-5):
    """Calculate mean and std for adaptive_instance_normalization."""
    size = feat.size()
    assert len(size) == 4, 'The input feature should be 4D tensor.'
    b, c = size[:2]
    feat_var = feat.reshape(b, c, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().reshape(b, c, 1, 1)
    feat_mean = feat.reshape(b, c, -1).mean(dim=2).reshape(b, c, 1, 1)
    return feat_mean, feat_std

def adaptive_instance_normalization(content_feat: torch.Tensor, style_feat: torch.Tensor):
    """Adaptive instance normalization."""
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)

def adain_color_fix_tensor(content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    """
    Apply color fix to each frame.
    Args:
        content: (D, C, H, W) tensor in range [-1, 1]
        style:   (D, C, H, W) tensor in range [-1, 1]
    Returns:
        (D, C, H, W) tensor in range [-1, 1] after color correction
    """
    # Convert from [-1,1] to [0,1]
    content = (content + 1) / 2
    style   = (style + 1) / 2

    out_frames = []
    for i in range(content.shape[0]):
        c = content[i].unsqueeze(0)  # (1, C, H, W)
        s = style[i].unsqueeze(0)
        out = adaptive_instance_normalization(c, s)
        out_frames.append(out)

    out = torch.cat(out_frames, dim=0)  # (D, C, H, W)
    # Convert back to [-1,1]
    out = out * 2 - 1
    return out


def process_one_video(
    in_path: Path,
    out_path: Path,
    model: STARModel,
    params: STARParams,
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
            f"[star] video={in_path} fps={fps:.6f} in={in_w}x{in_h} scale={int(params.scale)} out={out_w}x{out_h}"
        )
        iprint(
            f"[star] temporal(requested) T={req_T} O={req_O} "
            f"explicit_T={int(bool(params.temporal_frames_explicit))} "
            f"use_amp={int(bool(params.use_amp))} tile_size={int(params.tile_size)}"
        )
        iprint(
            f"[star] cpu_budget: STAR_CPU_ACCUM_BUDGET_GB={int(params.cpu_accum_budget_gb)} "
            f"factor={factor} bytes_per_step={bytes_per_step} (~{bytes_per_step_gb:.3f} GiB/step) "
            f"auto_cap_max_frames={int(max_frames_budget)}"
        )
        iprint(
            f"[star] tensor_limit: STAR_MAX_SINGLE_TENSOR_GB={int(params.max_single_tensor_gb)} "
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
            iprint(f"[star][warn] capping temporal_frames ({why}): requested {req_T} -> effective {eff_T}")

        iprint(f"[star] temporal(effective) T={eff_T} O={eff_O}")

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
            iprint(f"[star] chunk {chunk_idx}: frames={d} eof={eof} tile={params.tile_size} overlap={O}")

            hr_chunk, lr_orig_chunk = star_infer_clip_rgb_u8(frames_buf, model, params)
            # out_clip: (D,3,out_h,out_w) CPU float32 [0,1]
            iprint(f"[star] finished chunk {chunk_idx}")
            iprint(f"[star] chunk {chunk_idx} hr: {hr_chunk.shape}")
            iprint(f"[star] chunk {chunk_idx} lr: {lr_orig_chunk.shape}")
            # Apply color fix using original LR frames
            hr_chunk = adain_color_fix_tensor(hr_chunk, lr_orig_chunk)
            iprint(f"[star] chunk {chunk_idx} hr: fixed color")

            if hr_chunk.shape[2] != out_h or hr_chunk.shape[3] != out_w:
                hr_chunk = F.interpolate(hr_chunk, size=(out_h, out_w), mode='bilinear', align_corners=False)

            if first_chunk:
                if eof:
                    # Only chunk -> output all
                    for i in range(hr_chunk.shape[0]):
                        writer.write_rgb_u8(_tensor_to_uint8(hr_chunk[i]))
                    total_written += hr_chunk.shape[0]
                    prev_overlap_out = None
                    break

                if O == 0 or d <= O:
                    # Can't emit anything yet; keep all as overlap buffer
                    prev_overlap_out = hr_chunk
                else:
                    # Emit non-overlap head, keep tail overlap
                    head = hr_chunk[: d - O]
                    tail = hr_chunk[d - O :]
                    for i in range(head.shape[0]):
                        writer.write_rgb_u8(_tensor_to_uint8(head[i]))
                    total_written += head.shape[0]
                    prev_overlap_out = tail

                first_chunk = False
            else:
                # Blend overlap with previous tail
                if eof:
                    # Last chunk: finalize
                    if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
                        o = min(int(O), int(prev_overlap_out.shape[0]), int(hr_chunk.shape[0]))
                        if o > 0:
                            blended = 0.5 * (prev_overlap_out[:o] + hr_chunk[:o])
                            for i in range(blended.shape[0]):
                                writer.write_rgb_u8(_tensor_to_uint8(blended[i]))
                            total_written += blended.shape[0]
                            rest = hr_chunk[o:]
                            for i in range(rest.shape[0]):
                                writer.write_rgb_u8(_tensor_to_uint8(rest[i]))
                            total_written += rest.shape[0]
                        else:
                            for i in range(hr_chunk.shape[0]):
                                writer.write_rgb_u8(_tensor_to_uint8(hr_chunk[i]))
                            total_written += hr_chunk.shape[0]
                    else:
                        for i in range(hr_chunk.shape[0]):
                            writer.write_rgb_u8(_tensor_to_uint8(hr_chunk[i]))
                        total_written += hr_chunk.shape[0]

                    prev_overlap_out = None
                    break

                # Not EOF: write blended overlap + middle, keep tail overlap
                if O == 0:
                    for i in range(hr_chunk.shape[0]):
                        writer.write_rgb_u8(_tensor_to_uint8(hr_chunk[i]))
                    total_written += hr_chunk.shape[0]
                    prev_overlap_out = None
                else:
                    o = 0
                    if prev_overlap_out is not None:
                        o = min(int(O), int(prev_overlap_out.shape[0]), int(hr_chunk.shape[0]))

                    if o > 0 and prev_overlap_out is not None:
                        blended = 0.5 * (prev_overlap_out[:o] + hr_chunk[:o])
                        for i in range(blended.shape[0]):
                            writer.write_rgb_u8(_tensor_to_uint8(blended[i]))
                        total_written += blended.shape[0]

                    # Middle part excludes first overlap and last overlap
                    if d > O:
                        mid_start = int(O)
                        mid_end = int(d - O) if d > O else int(O)
                        if mid_end > mid_start:
                            mid = hr_chunk[mid_start:mid_end]
                            for i in range(mid.shape[0]):
                                writer.write_rgb_u8(_tensor_to_uint8(mid[i]))
                            total_written += mid.shape[0]

                        tail = hr_chunk[d - O :]
                        prev_overlap_out = tail
                    else:
                        # Clip shorter than overlap: keep as overlap
                        prev_overlap_out = hr_chunk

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
        iprint(f"[star] wrote {total_written} frames to {out_path}")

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
    params = STARParams.from_env()
    star_root = _setup_star_import_path()

    if not torch.cuda.is_available():
        raise RuntimeError("STAR requires CUDA (GPU). No GPU is available in this container run.")

    torch.backends.cudnn.benchmark = False

    # Optional TF32 speedup (safe for inference)
    with contextlib.suppress(Exception):
        torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]

    iprint(f"[star] STAR_ROOT={star_root}")
    iprint(f"[star] weights={params.weights_path} prompt='{params.positive_prompt}' negative='{params.negative_prompt}'")
    iprint(
        f"[star] scale={params.scale} solver_mode={params.solver_mode} steps={params.steps} "
        f"guide_scale={params.guide_scale} total_noise_levels={params.total_noise_levels}"
    )
    iprint(
        f"[star] temporal_frames={params.temporal_frames} temporal_overlap={params.temporal_overlap} "
        f"tile_size={params.tile_size} tile_overlap={params.tile_overlap} use_amp={int(params.use_amp)}"
    )
    iprint(
        f"[star] cpu_accum_budget_gb={int(params.cpu_accum_budget_gb)} "
        f"temporal_frames_explicit={int(bool(params.temporal_frames_explicit))}"
    )
    iprint(
        f"[star] max_single_tensor_gb={int(params.max_single_tensor_gb)} "
        f"disable_tensor_limit={int(bool(params.disable_tensor_limit))}"
    )
    iprint(f"[star] FFMPEG_BIN={_ffmpeg_bin()} resolved={shutil.which(_ffmpeg_bin()) or 'NOT_IN_PATH'}")

    model = build_star_model(params)

    manifest_path = Path(manifest_path)
    status_out = Path(status_out)
    _ensure_parent(status_out)

    items = _read_manifest_jsonl(manifest_path)
    iprint(f"[star] manifest={manifest_path}")
    iprint(f"[star] status_out={status_out}")
    if not items:
        iprint(f"[star] manifest is empty: {manifest_path}")
        status_out.write_text("", encoding="utf-8")
        return
    

    with status_out.open("w", encoding="utf-8") as sf:
        for idx, rec in enumerate(items, start=1):
            ih = str(rec.get("input_hash") or "")
            input_type = str(rec.get("input_type") or "").lower()
            in_path = rec.get("input_path")
            out_path = rec.get("output_path")

            if not ih or not in_path or not out_path:
                eprint(f"[star] bad manifest line #{idx}: missing fields (input_hash/input_path/output_path)")
                continue

            if input_type != "video":
                iprint(f"[star] skip ih={ih}: input_type={input_type!r} (expected 'video')")
                sf.write(json.dumps({"input_hash": ih, "status": "skipped"}, ensure_ascii=False) + "\n")
                sf.flush()
                continue

            iprint(f"[star] process #{idx}/{len(items)} ih={ih}")
            iprint(f"[star] in={in_path}")
            iprint(f"[star] out={out_path}")

            try:
                process_one_video(
                    in_path=Path(str(in_path)),
                    out_path=Path(str(out_path)),
                    model=model,
                    params=params,
                )
                sf.write(json.dumps({"input_hash": ih, "status": "success"}, ensure_ascii=False) + "\n")
                sf.flush()
            except Exception as e:
                eprint(f"[star] ERROR ih={ih}: {e}")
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

def _normalize_cli_argv(argv: List[str]) -> List[str]:
    """
    Accept all of:
      1) batch --manifest M --status-out S
      2) batch batch --manifest M --status-out S
      3) batch M S
    """
    xs = list(argv)

    # Backward-compatible form:
    #   batch batch --manifest ...
    if xs and xs[0] == "batch":
        xs = xs[1:]

    # Positional fallback:
    #   batch <manifest> <status_out>
    if len(xs) >= 2 and not xs[0].startswith("-") and not xs[1].startswith("-"):
        xs = ["--manifest", xs[0], "--status-out", xs[1], *xs[2:]]

    return xs


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = _normalize_cli_argv(argv)

    ap = argparse.ArgumentParser(
        prog="batch_star",
        description="STAR SR batch wrapper for sr_orchestrator (manifest/status).",
    )
    ap.add_argument("--manifest", type=str, default=os.getenv("SR_MANIFEST"))
    ap.add_argument("--status-out", dest="status_out", type=str, default=os.getenv("SR_STATUS_OUT"))

    args = ap.parse_args(argv)

    if not args.manifest:
        ap.error("--manifest not provided and SR_MANIFEST is not set")
    if not args.status_out:
        ap.error("--status-out not provided and SR_STATUS_OUT is not set")

    run_batch(Path(args.manifest), Path(args.status_out))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())