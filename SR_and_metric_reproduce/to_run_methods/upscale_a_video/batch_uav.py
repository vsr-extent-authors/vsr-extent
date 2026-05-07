#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upscale-A-Video v2 (Variant A) wrapper for current SR orchestrator (manifest/status).

Key changes vs v1 wrapper:
  - NO external temporal batching. Each input video is processed by a SINGLE pipeline call.
  - Keeps authors' internal temporal windowing INSIDE the original pipeline:
      * denoising: short_seq = 8, overlap_seq = 2
      * VAE decode: chunks of 3 frames
  - Video is decoded sequentially with OpenCV into one final CPU uint8 tensor.
    This avoids torchvision.io.read_video(...) eagerly decoding the whole file at once.
  - Uses ONE torch.Generator per clip. Spatial stitching (mode2/mode3) reuses the
    same generator across all patches instead of reseeding every patch/window.
  - Spatial fallback remains:
      1) full-frame (1 pass)
      2) mode2 (3 passes, split along the longest side)
      3) mode3 (9 passes, split along both sides)

IMPORTANT:
  - This is the "quality-first" Variant A.
  - It does NOT implement true arbitrary-length / constant-memory video processing.
  - The whole video still has to fit this whole-video path, especially for long T.

Env knobs (optional):
  UAV_STEPS=30
  UAV_PROBE_STEPS=1
  UAV_NOISE_LEVEL=120
  UAV_GUIDANCE=6
  UAV_USE_VIDEO_VAE=0|1
  UAV_A_PROMPT="..."
  UAV_N_PROMPT="..."
  UAV_SEED=10
  UAV_SCALE=4

  UAV_FEATHER_PX=64

  UAV_ENABLE_ATTENTION_SLICING=1
  UAV_ENABLE_XFORMERS=0
  UAV_USE_AUTOCAST=0
  UAV_PRINT_MEM=0

  UAV_FPS_FALLBACK=25
  UAV_FFMPEG_CRF=18
  UAV_FFMPEG_PRESET=slow
"""

from __future__ import annotations

import contextlib
import faulthandler
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

with contextlib.suppress(Exception):
    faulthandler.enable(all_threads=True)

# CUDA allocator knobs must be set before torch starts allocating.
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", FutureWarning)

import cv2
import numpy as np
import torch

# Local imports
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_video.autoencoder_kl_cond_video import AutoencoderKLVideo
from models_video.pipeline_upscale_a_video import VideoUpscalePipeline
from models_video.scheduling_ddim import DDIMScheduler
from models_video.unet_video import UNetVideoModel

from uav_spatial import boxes_mode2, boxes_mode3, feather_weight_2d
from uav_videoio import FFmpegWriter


# -----------------------------------------------------------------------------
# logging helpers
# -----------------------------------------------------------------------------


def iprint(*a: object) -> None:
    print(*a, file=sys.stdout, flush=True)


def eprint(*a: object) -> None:
    print(*a, file=sys.stderr, flush=True)


def _is_oom_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return ("out of memory" in msg) or isinstance(e, torch.cuda.OutOfMemoryError)


# -----------------------------------------------------------------------------
# env parsing
# -----------------------------------------------------------------------------


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    if v is None:
        return default
    s = str(v).strip()
    return s if s else default


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return int(default)
    try:
        return int(str(v).strip())
    except Exception:
        return int(default)


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return float(default)
    try:
        return float(str(v).strip())
    except Exception:
        return float(default)


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or not str(v).strip():
        return bool(default)
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "on")


# -----------------------------------------------------------------------------
# tensor helpers
# -----------------------------------------------------------------------------


def _as_cthw(out: torch.Tensor) -> torch.Tensor:
    """
    Normalize pipeline output to C T H W.

    Accepts:
      - B C T H W
      - B T C H W
      - C T H W
      - T C H W
    """
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(out)}")

    if out.dim() == 5:
        # B C T H W or B T C H W
        if out.shape[1] in (1, 3, 4):
            out = out[0]  # C T H W
        elif out.shape[2] in (1, 3, 4):
            out = out[0].permute(1, 0, 2, 3).contiguous()  # T C H W -> C T H W
        else:
            out = out[0]
    elif out.dim() == 4:
        # C T H W or T C H W
        if out.shape[0] in (1, 3, 4):
            pass
        elif out.shape[1] in (1, 3, 4):
            out = out.permute(1, 0, 2, 3).contiguous()
    else:
        raise ValueError(f"Unsupported output dims={out.dim()}, shape={tuple(out.shape)}")

    return out


def _u8_tchw_to_bcthw_on_device(
    frames_u8_tchw: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    frames_u8_tchw: CPU uint8 (T,C,H,W), RGB in [0..255]
    returns: GPU/CPU tensor (1,3,T,H,W) in [-1,1]
    """
    if not isinstance(frames_u8_tchw, torch.Tensor):
        raise TypeError("frames must be torch.Tensor")
    if frames_u8_tchw.ndim != 4:
        raise ValueError(f"Expected (T,C,H,W), got {tuple(frames_u8_tchw.shape)}")
    if frames_u8_tchw.shape[1] != 3:
        raise ValueError(f"Expected C=3, got {tuple(frames_u8_tchw.shape)}")

    x = frames_u8_tchw
    if x.dtype != torch.uint8:
        x = x.to(torch.float32).clamp_(0, 255).to(torch.uint8)

    x = x.to(device=device, dtype=dtype, non_blocking=True)
    x.div_(255.0)
    x.sub_(0.5).mul_(2.0)
    x = x.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()  # 1 C T H W
    return x


def _frame_chw_to_rgb_u8_numpy(frame_chw: torch.Tensor) -> np.ndarray:
    """
    frame_chw: (3,H,W) float tensor in [-1,1], CPU
    returns: HxWx3 uint8 RGB
    """
    fr = frame_chw
    if fr.device.type != "cpu":
        fr = fr.detach().to("cpu")
    if fr.dtype != torch.float32:
        fr = fr.to(torch.float32)

    u8 = ((fr * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    return u8.permute(1, 2, 0).contiguous().numpy()


# -----------------------------------------------------------------------------
# sequential video decode helpers
# -----------------------------------------------------------------------------


def _frame_bgr_to_chw_u8_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    if frame_bgr is None:
        raise ValueError("frame_bgr is None")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = frame_rgb.astype(np.uint8)
    return torch.from_numpy(frame_rgb).permute(2, 0, 1).contiguous()


def _read_video_u8_tchw_cv2(path: Path) -> Tuple[torch.Tensor, float]:
    """
    Sequential OpenCV decode into one final CPU uint8 tensor (T,C,H,W), RGB.

    Notes:
      - This avoids torchvision.io.read_video eagerly materializing the whole video.
      - Variant A still stores the whole clip in RAM eventually, because the pipeline
        processes the whole video in one call.
    """
    path = Path(path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cv2.VideoCapture cannot open input video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    ok, first_bgr = cap.read()
    if not ok or first_bgr is None:
        cap.release()
        raise RuntimeError(f"Failed to read first frame from: {path}")

    h, w = first_bgr.shape[:2]
    capacity = max(frame_count_hint, 1)
    frames = torch.empty((capacity, 3, h, w), dtype=torch.uint8)

    idx = 0
    frames[idx].copy_(_frame_bgr_to_chw_u8_tensor(first_bgr))
    idx += 1

    while True:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break

        if frame_bgr.shape[0] != h or frame_bgr.shape[1] != w:
            cap.release()
            raise RuntimeError(
                f"Variable frame sizes are not supported: expected {w}x{h}, "
                f"got {frame_bgr.shape[1]}x{frame_bgr.shape[0]} in {path}"
            )

        if idx >= frames.shape[0]:
            new_capacity = max(idx + 1, int(frames.shape[0] * 1.5), frames.shape[0] + 256)
            grown = torch.empty((new_capacity, 3, h, w), dtype=torch.uint8)
            grown[:idx].copy_(frames[:idx])
            frames = grown

        frames[idx].copy_(_frame_bgr_to_chw_u8_tensor(frame_bgr))
        idx += 1

    cap.release()

    if idx <= 0:
        raise RuntimeError(f"Decoded 0 frames from: {path}")

    return frames[:idx].contiguous(), fps


# -----------------------------------------------------------------------------
# config
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class UAVConfig:
    # model params
    noise_level: int
    guidance_scale: float
    inference_steps: int
    probe_steps: int
    a_prompt: str
    n_prompt: str
    use_video_vae: bool
    seed: int
    scale: int

    # stitching
    feather_px: int

    # toggles
    enable_attention_slicing: bool
    enable_xformers: bool
    use_autocast: bool
    print_mem: bool

    # output
    fps_fallback: int
    ffmpeg_crf: int
    ffmpeg_preset: str

    @staticmethod
    def from_env() -> "UAVConfig":
        probe = _env_int("UAV_PROBE_STEPS", 1)
        if probe <= 0:
            probe = 1

        return UAVConfig(
            noise_level=_env_int("UAV_NOISE_LEVEL", 120),
            guidance_scale=float(_env_float("UAV_GUIDANCE", 6.0)),
            inference_steps=int(_env_int("UAV_STEPS", 30)),
            probe_steps=int(probe),
            a_prompt=_env_str("UAV_A_PROMPT", "best quality, extremely detailed"),
            n_prompt=_env_str("UAV_N_PROMPT", "blur, worst quality"),
            use_video_vae=_env_bool("UAV_USE_VIDEO_VAE", False),
            seed=_env_int("UAV_SEED", 10),
            scale=_env_int("UAV_SCALE", 4),
            feather_px=_env_int("UAV_FEATHER_PX", 64),
            enable_attention_slicing=_env_bool("UAV_ENABLE_ATTENTION_SLICING", True),
            enable_xformers=_env_bool("UAV_ENABLE_XFORMERS", False),
            use_autocast=_env_bool("UAV_USE_AUTOCAST", False),
            print_mem=_env_bool("UAV_PRINT_MEM", False),
            fps_fallback=_env_int("UAV_FPS_FALLBACK", 25),
            ffmpeg_crf=_env_int("UAV_FFMPEG_CRF", 18),
            ffmpeg_preset=_env_str("UAV_FFMPEG_PRESET", "slow"),
        )


# -----------------------------------------------------------------------------
# runner
# -----------------------------------------------------------------------------


class UpscaleAVideoRunner:
    def __init__(self, cfg: UAVConfig):
        self.cfg = cfg

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Upscale-A-Video (no GPU visible).")

        self.device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = False

        model_dir = ROOT / "pretrained_models" / "upscale_a_video"
        if not model_dir.exists():
            raise RuntimeError(f"Missing weights dir: {model_dir} (expected build-time download)")

        iprint("[uav] loading pipeline ...")
        iprint("[uav] variant=A: whole-video single-call path (no external temporal batching)")
        iprint("[uav][warn] Variant A is not arbitrary-length; the whole video still has to fit.")

        # base pipeline (low_res_scheduler, tokenizer, text encoder etc.)
        self.pipeline = VideoUpscalePipeline.from_pretrained(str(model_dir), torch_dtype=torch.float16)

        # VAE
        if self.cfg.use_video_vae:
            vae_cfg = model_dir / "vae" / "vae_video_config.json"
            vae_ckpt = model_dir / "vae" / "vae_video.bin"
        else:
            vae_cfg = model_dir / "vae" / "vae_3d_config.json"
            vae_ckpt = model_dir / "vae" / "vae_3d.bin"

        self.pipeline.vae = AutoencoderKLVideo.from_config(str(vae_cfg))
        self.pipeline.vae.load_state_dict(torch.load(str(vae_ckpt), map_location="cpu"))
        self.pipeline.vae = self.pipeline.vae.to(self.device).eval()

        # UNet
        unet_cfg = model_dir / "unet" / "unet_video_config.json"
        unet_ckpt = model_dir / "unet" / "unet_video.bin"
        self.pipeline.unet = UNetVideoModel.from_config(str(unet_cfg))
        self.pipeline.unet.load_state_dict(torch.load(str(unet_ckpt), map_location="cpu"), strict=True)
        self.pipeline.unet = self.pipeline.unet.half().to(self.device).eval()

        # Scheduler
        sched_cfg = model_dir / "scheduler" / "scheduler_config.json"
        self.pipeline.scheduler = DDIMScheduler.from_config(str(sched_cfg))

        # No RAFT/propagation
        if hasattr(self.pipeline, "propagator"):
            self.pipeline.propagator = None

        self.pipeline = self.pipeline.to(self.device)

        # Memory optimizations (optional)
        if self.cfg.enable_attention_slicing and hasattr(self.pipeline, "enable_attention_slicing"):
            with contextlib.suppress(Exception):
                self.pipeline.enable_attention_slicing()
                iprint("[uav] attention slicing: enabled")

        # Closer to authors => do NOT enable xformers by default
        if self.cfg.enable_xformers and hasattr(self.pipeline, "enable_xformers_memory_efficient_attention"):
            with contextlib.suppress(Exception):
                self.pipeline.enable_xformers_memory_efficient_attention()
                iprint("[uav] xformers attention: enabled (explicit)")

        iprint(
            f"[uav] loaded. steps={self.cfg.inference_steps} probe_steps={self.cfg.probe_steps} "
            f"guidance={self.cfg.guidance_scale} noise={self.cfg.noise_level} scale={self.cfg.scale} "
            f"use_autocast={int(self.cfg.use_autocast)} xformers={int(self.cfg.enable_xformers)}"
        )

        # cache chosen mode per full clip shape (T,H,W)
        self._mode_cache: Dict[Tuple[int, int, int], int] = {}

    def _log_mem(self, prefix: str) -> None:
        if not self.cfg.print_mem:
            return
        with contextlib.suppress(Exception):
            alloc = torch.cuda.memory_allocated(self.device) / (1024**3)
            reserv = torch.cuda.memory_reserved(self.device) / (1024**3)
            max_alloc = torch.cuda.max_memory_allocated(self.device) / (1024**3)
            max_reserv = torch.cuda.max_memory_reserved(self.device) / (1024**3)
            iprint(
                f"[uav][mem] {prefix} | alloc={alloc:.2f}GiB reserved={reserv:.2f}GiB "
                f"max_alloc={max_alloc:.2f}GiB max_reserved={max_reserv:.2f}GiB"
            )

    @torch.inference_mode()
    def _pipeline_call(
        self,
        image_bcthw: torch.Tensor,
        *,
        steps: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """
        image_bcthw: (1,3,T,H,W), preferably already on GPU and in [-1,1]
        returns: pipeline output tensor (usually B,C,T,Hout,Wout)
        """
        if self.cfg.use_autocast:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self.pipeline(
                    self.cfg.a_prompt,
                    image=image_bcthw,
                    flows_bi=None,
                    generator=generator,
                    num_inference_steps=int(steps),
                    guidance_scale=float(self.cfg.guidance_scale),
                    noise_level=int(self.cfg.noise_level),
                    negative_prompt=str(self.cfg.n_prompt),
                    propagation_steps=[],
                ).images
        else:
            out = self.pipeline(
                self.cfg.a_prompt,
                image=image_bcthw,
                flows_bi=None,
                generator=generator,
                num_inference_steps=int(steps),
                guidance_scale=float(self.cfg.guidance_scale),
                noise_level=int(self.cfg.noise_level),
                negative_prompt=str(self.cfg.n_prompt),
                propagation_steps=[],
            ).images

        return out

    def _patch_hw_for_mode(self, mode: int, h: int, w: int) -> Tuple[int, int]:
        """
        Low-res patch size used for VRAM test per mode.
        Temporal length is the FULL clip length for Variant A.
        """
        if mode == 1:
            return int(h), int(w)
        if mode == 2:
            if w >= h:
                return int(h), int((w + 1) // 2)
            return int((h + 1) // 2), int(w)
        if mode == 3:
            return int((h + 1) // 2), int((w + 1) // 2)
        raise ValueError(f"bad mode: {mode}")

    def _can_run_mode(self, *, mode: int, t: int, h: int, w: int) -> bool:
        """
        Probe whether the WHOLE clip shape can fit VRAM for this spatial mode.
        """
        patch_h, patch_w = self._patch_hw_for_mode(mode, h, w)

        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        iprint(
            f"[uav][fit] try mode={mode} T={int(t)} patch={int(patch_h)}x{int(patch_w)} "
            f"probe_steps={self.cfg.probe_steps}"
        )

        try:
            dummy = torch.zeros((1, 3, int(t), int(patch_h), int(patch_w)), dtype=torch.float16, device=self.device)
            gen = torch.Generator(device=self.device).manual_seed(12345)

            self._log_mem(f"probe-before mode={mode}")
            out = self._pipeline_call(dummy, steps=int(self.cfg.probe_steps), generator=gen)
            if isinstance(out, torch.Tensor):
                _ = tuple(out.shape)
            self._log_mem(f"probe-after mode={mode}")

            del out, dummy, gen
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
            return True

        except RuntimeError as e:
            if _is_oom_error(e):
                iprint(f"[uav][fit] mode={mode} => OOM")
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
                return False
            raise

    def choose_mode(self, *, t: int, h: int, w: int) -> int:
        key = (int(t), int(h), int(w))
        if key in self._mode_cache:
            return int(self._mode_cache[key])

        for mode in (1, 2, 3):
            ok = self._can_run_mode(mode=mode, t=int(t), h=int(h), w=int(w))
            if ok:
                self._mode_cache[key] = int(mode)
                iprint(f"[uav][fit] chosen mode={mode} for clip=T{t}, res={w}x{h}")
                return int(mode)

        raise RuntimeError(
            f"Whole-video inference does not fit even in mode3 (T={t}, H={h}, W={w}). "
            "Variant A keeps a single pipeline call per video and is not arbitrary-length. "
            "Use a shorter clip or implement Variant B (long-video runner)."
        )

    @torch.inference_mode()
    def _infer_mode1(self, frames_u8_tchw: torch.Tensor, *, seed: int) -> torch.Tensor:
        """
        frames_u8_tchw: CPU uint8 (T,3,H,W)
        returns: CPU float16 (T,3,Hout,Wout) in [-1,1]
        """
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        clip_gpu = _u8_tchw_to_bcthw_on_device(frames_u8_tchw, device=self.device, dtype=torch.float16)

        self._log_mem("infer-mode1-before")
        out = self._pipeline_call(clip_gpu, steps=int(self.cfg.inference_steps), generator=gen)
        self._log_mem("infer-mode1-after")

        out_cthw = _as_cthw(out)  # C T H W
        out_tchw = out_cthw.permute(1, 0, 2, 3).contiguous()
        out_cpu = out_tchw.detach().to("cpu", dtype=torch.float16)

        del clip_gpu, out, out_cthw, out_tchw, gen
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
        return out_cpu

    @torch.inference_mode()
    def _infer_stitch(
        self,
        frames_u8_tchw: torch.Tensor,
        *,
        boxes: List[Tuple[int, int, int, int]],
        in_h: int,
        in_w: int,
        seed: int,
    ) -> torch.Tensor:
        """
        Spatial split mode (2 or 3): multiple pipeline calls on crops + stitching on CPU.

        frames_u8_tchw: CPU uint8 (T,3,H,W)
        Returns: CPU (T,3,out_h,out_w) float16 in [-1,1]
        """
        scale = int(self.cfg.scale)
        feather = int(self.cfg.feather_px)

        t = int(frames_u8_tchw.shape[0])
        out_h = int(in_h) * scale
        out_w = int(in_w) * scale

        accum = torch.zeros((t, 3, out_h, out_w), dtype=torch.float32, device="cpu")
        w_accum = torch.zeros((out_h, out_w), dtype=torch.float32, device="cpu")

        # IMPORTANT:
        # Use one generator per whole clip and reuse it across all spatial patches.
        # This is closer to authors' "single generator per clip" behavior than reseeding every patch.
        gen = torch.Generator(device=self.device).manual_seed(int(seed))

        for pidx, (x0, y0, x1, y1) in enumerate(boxes):
            iprint(f"[uav][stitch] patch {pidx + 1}/{len(boxes)}: ({x0},{y0})-({x1},{y1})")

            crop_u8 = frames_u8_tchw[:, :, y0:y1, x0:x1].contiguous()
            crop_gpu = _u8_tchw_to_bcthw_on_device(crop_u8, device=self.device, dtype=torch.float16)

            self._log_mem(f"stitch-before-patch {pidx + 1}")
            out = self._pipeline_call(crop_gpu, steps=int(self.cfg.inference_steps), generator=gen)
            self._log_mem(f"stitch-after-patch {pidx + 1}")

            out_cthw = _as_cthw(out)  # C T H W
            out_tchw = out_cthw.permute(1, 0, 2, 3).contiguous()  # T C H W
            out_cpu = out_tchw.detach().to("cpu", dtype=torch.float32)

            # placement in HR coords
            X0, Y0 = int(x0) * scale, int(y0) * scale
            X1, Y1 = int(x1) * scale, int(y1) * scale

            touch_left = int(x0) == 0
            touch_right = int(x1) == int(in_w)
            touch_top = int(y0) == 0
            touch_bottom = int(y1) == int(in_h)

            w2d = feather_weight_2d(
                height=int(Y1 - Y0),
                width=int(X1 - X0),
                fade=int(feather),
                touch_left=bool(touch_left),
                touch_right=bool(touch_right),
                touch_top=bool(touch_top),
                touch_bottom=bool(touch_bottom),
                device="cpu",
            )  # (ph,pw)

            accum[:, :, Y0:Y1, X0:X1] += out_cpu * w2d.unsqueeze(0).unsqueeze(0)
            w_accum[Y0:Y1, X0:X1] += w2d

            del crop_u8, crop_gpu, out, out_cthw, out_tchw, out_cpu, w2d
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

        out_full = accum / w_accum.clamp_min(1e-6).unsqueeze(0).unsqueeze(0)
        out_full = out_full.clamp(-1.0, 1.0).to(torch.float16)

        del accum, w_accum, gen
        return out_full

    @torch.inference_mode()
    def infer_clip(self, frames_u8_tchw: torch.Tensor, *, preferred_mode: int, seed: int) -> torch.Tensor:
        """
        frames_u8_tchw: CPU uint8 (T,3,H,W)
        returns: CPU float16 (T,3,Hout,Wout) in [-1,1]

        Robustness:
          - try preferred mode first
          - if real inference OOMs, retry with stronger spatial split
        """
        if frames_u8_tchw.ndim != 4:
            raise ValueError("frames_u8_tchw must be (T,3,H,W)")
        t, c, h, w = frames_u8_tchw.shape
        if c != 3:
            raise ValueError(f"Expected C=3, got {c}")
        if preferred_mode not in (1, 2, 3):
            raise ValueError(f"bad preferred_mode: {preferred_mode}")

        modes_to_try = list(range(int(preferred_mode), 4))
        for mode in modes_to_try:
            try:
                iprint(f"[uav][infer] try mode={mode} for full clip T={t} H={h} W={w}")

                if mode == 1:
                    out = self._infer_mode1(frames_u8_tchw, seed=int(seed))
                elif mode == 2:
                    bxs = boxes_mode2(h=int(h), w=int(w))
                    out = self._infer_stitch(
                        frames_u8_tchw,
                        boxes=bxs,
                        in_h=int(h),
                        in_w=int(w),
                        seed=int(seed),
                    )
                else:
                    bxs = boxes_mode3(h=int(h), w=int(w))
                    out = self._infer_stitch(
                        frames_u8_tchw,
                        boxes=bxs,
                        in_h=int(h),
                        in_w=int(w),
                        seed=int(seed),
                    )

                if not torch.isfinite(out).all():
                    raise RuntimeError("Non-finite values (NaN/Inf) in output clip")

                return out

            except RuntimeError as e:
                if _is_oom_error(e):
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()

                    if mode < 3:
                        iprint(f"[uav][infer] OOM in mode={mode}; retrying mode={mode + 1}")
                        continue

                    raise RuntimeError(
                        f"Whole-video inference OOM even in mode3 (T={t}, H={h}, W={w}). "
                        "Variant A does not implement long-video temporal streaming; "
                        "use a shorter clip or Variant B."
                    ) from e

                raise

        raise RuntimeError("Internal error: infer_clip exhausted all modes without returning")

    def process_video(self, *, in_path: Path, out_dir: Path) -> None:
        in_path = Path(in_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "out.mp4"

        iprint(f"[uav] reading video via OpenCV (sequential decode): {in_path}")
        v_u8, fps = _read_video_u8_tchw_cv2(in_path)

        if fps <= 0:
            fps = float(self.cfg.fps_fallback)

        if v_u8.ndim != 4 or v_u8.shape[1] != 3:
            raise RuntimeError(f"Unexpected decoded video shape={tuple(v_u8.shape)} (expected TCHW, C=3)")

        if v_u8.dtype != torch.uint8:
            v_u8 = v_u8.to(torch.float32).clamp_(0, 255).to(torch.uint8)

        v_u8 = v_u8.contiguous().cpu()
        n_frames, _, h, w = v_u8.shape
        iprint(f"[uav] video shape: T={n_frames} H={h} W={w} fps={fps}")

        if n_frames <= 0:
            raise RuntimeError("Empty video (0 frames)")

        if self.cfg.scale != 4:
            iprint(f"[uav][warn] UAV_SCALE={self.cfg.scale} (authors expect x4). Continuing.")

        out_h = int(h) * int(self.cfg.scale)
        out_w = int(w) * int(self.cfg.scale)

        # Choose spatial mode using WHOLE-CLIP probe
        preferred_mode = self.choose_mode(t=int(n_frames), h=int(h), w=int(w))

        t0 = time.time()

        # One whole-video inference call, no external temporal windows.
        out_clip = self.infer_clip(v_u8, preferred_mode=int(preferred_mode), seed=int(self.cfg.seed))
        del v_u8

        if out_clip.ndim != 4 or out_clip.shape[0] != n_frames or out_clip.shape[1] != 3:
            raise RuntimeError(
                f"Unexpected output clip shape={tuple(out_clip.shape)} "
                f"(expected ({n_frames}, 3, {out_h}, {out_w}))"
            )

        writer = FFmpegWriter(
            out_path=out_path,
            fps=float(fps),
            width=int(out_w),
            height=int(out_h),
            crf=int(self.cfg.ffmpeg_crf),
            preset=str(self.cfg.ffmpeg_preset),
        )

        produced = 0
        write_error: Optional[BaseException] = None
        try:
            for i in range(n_frames):
                fr = _frame_chw_to_rgb_u8_numpy(out_clip[i])
                writer.write_rgb_u8(fr)
                produced += 1
        except BaseException as e:
            write_error = e
            raise
        finally:
            if write_error is None:
                writer.close()
            else:
                with contextlib.suppress(Exception):
                    writer.close()

        del out_clip
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()

        if produced != n_frames:
            raise RuntimeError(f"Internal error: produced={produced} frames, expected {n_frames}")

        dur = time.time() - t0
        iprint(f"[uav] saved: {out_path}")
        iprint(f"[uav] done. produced_frames={produced}/{n_frames} time={dur:.1f}s out_fps={produced/max(dur,1e-6):.3f}")


# -----------------------------------------------------------------------------
# orchestrator manifest/status
# -----------------------------------------------------------------------------


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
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


def run_batch(manifest_path: Path, status_out: Path) -> None:
    cfg = UAVConfig.from_env()
    runner = UpscaleAVideoRunner(cfg)

    manifest_path = Path(manifest_path)
    status_out = Path(status_out)
    status_out.parent.mkdir(parents=True, exist_ok=True)

    items = _read_manifest_jsonl(manifest_path)
    iprint(f"[uav] manifest={manifest_path}")
    iprint(f"[uav] status_out={status_out}")
    iprint(
        f"[uav] cfg: steps={cfg.inference_steps} probe_steps={cfg.probe_steps} "
        f"xformers={int(cfg.enable_xformers)} autocast={int(cfg.use_autocast)}"
    )

    with status_out.open("w", encoding="utf-8") as sf:
        for idx, rec in enumerate(items, start=1):
            ih = str(rec.get("input_hash") or "")
            input_type = str(rec.get("input_type") or "").strip().lower()
            in_path = rec.get("input_path")
            out_path = rec.get("output_path")

            if not ih or not in_path or not out_path:
                eprint(f"[uav] bad manifest line #{idx}: missing fields")
                continue

            if input_type != "video":
                iprint(f"[uav] skip ih={ih}: input_type={input_type!r} (expected 'video')")
                sf.write(json.dumps({"input_hash": ih, "status": "skipped"}, ensure_ascii=False) + "\n")
                sf.flush()
                continue

            out_dir = Path(str(out_path)).parent

            iprint(f"[uav] process #{idx}/{len(items)} ih={ih}")
            iprint(f"[uav]   in={in_path}")
            iprint(f"[uav]   out_dir={out_dir}")

            try:
                runner.process_video(in_path=Path(str(in_path)), out_dir=out_dir)
                status = {"input_hash": ih, "status": "success"}
            except Exception as e:
                eprint(f"[uav] ERROR ih={ih}: {e}")
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
                status = {"input_hash": ih, "status": "failed", "error": str(e)}

            sf.write(json.dumps(status, ensure_ascii=False) + "\n")
            sf.flush()


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="batch_uav_v2",
        description="Upscale-A-Video v2 (Variant A): whole-video single-call wrapper, no external temporal batching.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_batch = sub.add_parser("batch", help="Run on orchestrator manifest JSONL and write status JSONL")
    p_batch.add_argument("--manifest", type=str, default=os.getenv("SR_MANIFEST"))
    p_batch.add_argument("--status-out", dest="status_out", type=str, default=os.getenv("SR_STATUS_OUT"))

    args = ap.parse_args(argv)

    if args.cmd != "batch":
        ap.error("Only 'batch' is supported")
    if not args.manifest:
        ap.error("--manifest not provided and SR_MANIFEST is not set")
    if not args.status_out:
        ap.error("--status-out not provided and SR_STATUS_OUT is not set")

    run_batch(Path(args.manifest), Path(args.status_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())