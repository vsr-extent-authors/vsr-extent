#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Minimal DOVE runtime for offline batch inference."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Set allocator knobs before the first CUDA allocation.
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

import numpy as np
import torch
import torch.nn.functional as torch_f
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from safetensors.torch import load_file

from dove_spatial import boxes_mode2, boxes_mode3, feather_weight_2d


def _env_str(name: str, default: str) -> str:
    # Read a string env var with trim and fallback.
    value = os.environ.get(name)
    if value is None:
        return str(default)
    value = str(value).strip()
    return value if value else str(default)


def _env_int(name: str, default: int) -> int:
    # Same for ints. Any invalid value falls back to default.
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return int(default)
    try:
        return int(str(value).strip())
    except Exception:
        return int(default)


def _env_bool(name: str, default: bool) -> bool:
    # Parse bool-ish values in a human-friendly way: 1/true/yes/on.
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _parse_dtype(name: str) -> torch.dtype:
    # Env uses strings, runtime needs a real torch.dtype.
    value = str(name).strip().lower()
    if value == "float16":
        return torch.float16
    if value == "bfloat16":
        return torch.bfloat16
    if value == "float32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {name!r}")


def _is_oom_error(exc: BaseException) -> bool:
    # PyTorch may raise a dedicated OOM type or a generic RuntimeError.
    text = str(exc).lower()
    return ("out of memory" in text) or isinstance(exc, torch.cuda.OutOfMemoryError)


def _align_corners_for_mode(mode: str) -> Optional[bool]:
    # `align_corners` is valid only for selected interpolation modes.
    return False if mode in {"linear", "bilinear", "bicubic", "trilinear"} else None


def _coerce_device(value: object) -> Optional[torch.device]:
    # Treat `meta` as unusable for explicit `.to(...)` calls.
    if value is None:
        return None
    try:
        device = torch.device(value)
    except Exception:
        return None
    return None if device.type == "meta" else device


def _resolve_runtime_device(*, pipe: CogVideoXPipeline, module: torch.nn.Module) -> torch.device:
    """Return the execution device for a pipeline module."""
    for current in [module, *list(module.modules())]:
        hook = getattr(current, "_hf_hook", None)
        exec_device = _coerce_device(getattr(hook, "execution_device", None))
        if exec_device is not None:
            return exec_device

    module_device = _coerce_device(getattr(module, "device", None))
    if module_device is not None:
        return module_device

    pipe_device = _coerce_device(getattr(pipe, "_execution_device", None))
    if pipe_device is not None:
        return pipe_device

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _ensure_min_frames(frames: Sequence[np.ndarray], min_frames: int) -> Tuple[List[np.ndarray], int]:
    """Pad a short clip with copies of the last frame."""
    copied = [np.asarray(frame) for frame in frames]
    original_len = len(copied)
    if original_len <= 0:
        raise ValueError("clip has no frames")
    while len(copied) < int(min_frames):
        copied.append(np.asarray(copied[-1]).copy())
    return copied, original_len


def _frames_to_tensor(frames: Sequence[np.ndarray]) -> torch.Tensor:
    """Convert RGB uint8 frames to a float32 tensor `[F, C, H, W]`."""
    array = np.stack(frames, axis=0)
    if array.ndim != 4 or int(array.shape[-1]) != 3:
        raise ValueError(f"expected RGB frames in FHWC format, got {array.shape}")
    return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().float()


def _pad_video_for_model(video_fchw: torch.Tensor) -> Tuple[torch.Tensor, int, int, int, int, int]:
    """Pad a clip to CogVideoX / DOVE constraints."""
    if video_fchw.ndim != 4:
        raise ValueError(f"expected tensor [F,C,H,W], got {tuple(video_fchw.shape)}")

    frames, _, height, width = video_fchw.shape
    pad_f = 0
    # Pad on the right and bottom so the content origin stays unchanged.
    pad_h = (16 - (int(height) % 16)) % 16
    pad_w = (16 - (int(width) % 16)) % 16

    # Upstream DOVE expects frame counts of the form 8N+1.
    remainder = (int(frames) - 1) % 8
    if remainder != 0:
        pad_f = 8 - remainder
        last_frame = video_fchw[-1:].repeat(pad_f, 1, 1, 1)
        video_fchw = torch.cat([video_fchw, last_frame], dim=0)

    if pad_h > 0 or pad_w > 0:
        video_fchw = torch_f.pad(video_fchw, pad=(0, pad_w, 0, pad_h))

    return video_fchw, pad_f, pad_h, pad_w, int(height), int(width)


def _remove_padding(video_bcfhw: torch.Tensor, *, pad_f: int, pad_h: int, pad_w: int) -> torch.Tensor:
    # Undo model compatibility padding.
    if pad_f > 0:
        video_bcfhw = video_bcfhw[:, :, :-pad_f, :, :]
    if pad_h > 0:
        video_bcfhw = video_bcfhw[:, :, :, :-pad_h, :]
    if pad_w > 0:
        video_bcfhw = video_bcfhw[:, :, :, :, :-pad_w]
    return video_bcfhw


def prepare_rotary_positional_embeddings(
    *,
    height: int,
    width: int,
    num_frames: int,
    transformer_config: Dict,
    vae_scale_factor_spatial: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare 3D rotary embeddings for the CogVideoX transformer."""
    grid_height = height // (vae_scale_factor_spatial * transformer_config.patch_size)
    grid_width = width // (vae_scale_factor_spatial * transformer_config.patch_size)

    if transformer_config.patch_size_t is None:
        base_num_frames = num_frames
    else:
        base_num_frames = (num_frames + transformer_config.patch_size_t - 1) // transformer_config.patch_size_t

    return get_3d_rotary_pos_embed(
        embed_dim=transformer_config.attention_head_dim,
        crops_coords=None,
        grid_size=(grid_height, grid_width),
        temporal_size=base_num_frames,
        grid_type="slice",
        max_size=(grid_height, grid_width),
        device=device,
    )


@dataclass(frozen=True)
class DOVEParams:
    """Typed runtime parameters for the DOVE method."""
    model_path: Path
    prompt_embedding_path: Path
    dtype_name: str
    prompt: str
    scale: int
    upscale_mode: str
    noise_step: int
    sr_noise_step: int
    cpu_offload: bool
    vae_slicing_tiling: bool
    temporal_frames: int
    temporal_overlap: int
    temporal_min_frames: int
    spatial_mode: str
    feather_px: int
    empty_cache: bool
    seed: int
    ffmpeg_crf: int
    ffmpeg_preset: str
    fps_fallback: int

    @staticmethod
    def from_env() -> "DOVEParams":
        # Conservative defaults for cluster runs.
        return DOVEParams(
            model_path=Path(_env_str("DOVE_MODEL_PATH", "/workspace/pretrained_models/DOVE")),
            prompt_embedding_path=Path(
                _env_str(
                    "DOVE_PROMPT_EMBEDDING_PATH",
                    "/workspace/pretrained_models/prompt_embeddings/"
                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors",
                )
            ),
            dtype_name=_env_str("DOVE_DTYPE", "bfloat16"),
            prompt=_env_str("DOVE_PROMPT", ""),
            scale=_env_int("DOVE_SCALE", 4),
            upscale_mode=_env_str("DOVE_UPSCALE_MODE", "bilinear"),
            noise_step=_env_int("DOVE_NOISE_STEP", 0),
            sr_noise_step=_env_int("DOVE_SR_NOISE_STEP", 399),
            cpu_offload=_env_bool("DOVE_CPU_OFFLOAD", True),
            vae_slicing_tiling=_env_bool("DOVE_VAE_SLICING_TILING", True),
            temporal_frames=max(3, _env_int("DOVE_TEMPORAL_FRAMES", 9)),
            temporal_overlap=max(0, _env_int("DOVE_TEMPORAL_OVERLAP", 4)),
            temporal_min_frames=max(3, _env_int("DOVE_TEMPORAL_MIN_FRAMES", 3)),
            spatial_mode=_env_str("DOVE_SPATIAL_MODE", "auto").lower(),
            feather_px=max(0, _env_int("DOVE_FEATHER_PX", 64)),
            empty_cache=_env_bool("DOVE_EMPTY_CACHE", True),
            seed=_env_int("DOVE_SEED", 42),
            ffmpeg_crf=_env_int("DOVE_FFMPEG_CRF", 18),
            ffmpeg_preset=_env_str("DOVE_FFMPEG_PRESET", "slow"),
            fps_fallback=_env_int("DOVE_FPS_FALLBACK", 25),
        )

    @property
    def dtype(self) -> torch.dtype:
        return _parse_dtype(self.dtype_name)

    def candidate_spatial_modes(self) -> List[int]:
        # In `auto`, try 1 -> 2 -> 3 on OOM.
        value = str(self.spatial_mode).strip().lower()
        if value in {"1", "2", "3"}:
            return [int(value)]
        if value != "auto":
            raise ValueError("DOVE_SPATIAL_MODE must be one of: auto, 1, 2, 3")
        return [1, 2, 3]


class DOVERuntime:
    """Hold one DOVE pipeline instance."""

    def __init__(self, params: DOVEParams):
        self.params = params
        self.pipe = self._build_pipeline()
        self.empty_prompt_embedding = self._load_empty_prompt_embedding()

    def _build_pipeline(self) -> CogVideoXPipeline:
        """Load the local diffusers pipeline."""
        torch.manual_seed(int(self.params.seed))

        pipe = CogVideoXPipeline.from_pretrained(
            str(self.params.model_path),
            torch_dtype=self.params.dtype,
            local_files_only=True,
        )
        pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")

        if self.params.cpu_offload:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")

        if self.params.vae_slicing_tiling:
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()

        pipe.transformer.eval()
        pipe.vae.eval()
        pipe.text_encoder.eval()
        return pipe

    def _load_empty_prompt_embedding(self) -> Optional[torch.Tensor]:
        """Load the cached empty-prompt embedding if available."""
        path = Path(self.params.prompt_embedding_path)
        if not path.exists():
            return None
        data = load_file(str(path))
        embedding = data.get("prompt_embedding")
        if embedding is None:
            return None
        # Accept both [seq, hidden] and [1, seq, hidden].
        if embedding.ndim == 2:
            embedding = embedding.unsqueeze(0)
        if embedding.ndim != 3:
            return None
        return embedding.cpu().contiguous()

    @torch.inference_mode()
    def process_video(self, video_bcfhw: torch.Tensor) -> torch.Tensor:
        """Run one DOVE one-step forward pass."""
        pipe = self.pipe
        prompt = self.params.prompt

        # Match the VAE device and dtype.
        vae_device = _resolve_runtime_device(pipe=pipe, module=pipe.vae)
        video_bcfhw = video_bcfhw.to(vae_device, dtype=pipe.vae.dtype)
        latent_dist = pipe.vae.encode(video_bcfhw).latent_dist
        latent = latent_dist.sample() * pipe.vae.config.scaling_factor

        patch_size_t = pipe.transformer.config.patch_size_t
        ncopy = 0
        if patch_size_t is not None:
            # Match the upstream temporal patching rule.
            ncopy = int(latent.shape[2] % patch_size_t)
            if ncopy > 0:
                first_frame = latent[:, :, :1, :, :]
                latent = torch.cat([first_frame.repeat(1, 1, ncopy, 1, 1), latent], dim=2)
                assert int(latent.shape[2]) % int(patch_size_t) == 0

        batch_size, _, num_frames, height, width = latent.shape
        if batch_size != 1:
            raise ValueError(f"DOVE wrapper expects batch_size=1, got {batch_size}")

        if prompt == "" and self.empty_prompt_embedding is not None:
            # Fast path: empty prompt and precomputed embedding.
            prompt_embedding = self.empty_prompt_embedding.to(latent.device, dtype=latent.dtype)
            if int(prompt_embedding.shape[0]) != batch_size:
                prompt_embedding = prompt_embedding.repeat(batch_size, 1, 1)
        else:
            # Fallback path: tokenizer + text encoder.
            token_ids = pipe.tokenizer(
                prompt,
                padding="max_length",
                max_length=pipe.transformer.config.max_text_seq_length,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            ).input_ids
            prompt_embedding = pipe.text_encoder(token_ids.to(latent.device))[0]
            _, seq_len, _ = prompt_embedding.shape
            prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(dtype=latent.dtype)

        # VAE uses [B, C, F, H, W], transformer expects [B, F, C, H, W].
        latent = latent.permute(0, 2, 1, 3, 4)

        if int(self.params.noise_step) != 0:
            # Usually zero in DOVE, but kept for upstream compatibility.
            noise = torch.randn_like(latent)
            noise_steps = torch.full(
                (batch_size,),
                fill_value=int(self.params.noise_step),
                dtype=torch.long,
                device=latent.device,
            )
            latent = pipe.scheduler.add_noise(latent, noise, noise_steps)

        timesteps = torch.full(
            (batch_size,),
            fill_value=int(self.params.sr_noise_step),
            dtype=torch.long,
            device=latent.device,
        )

        vae_scale_factor_spatial = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
        transformer_config = pipe.transformer.config
        rotary_emb = None
        if pipe.transformer.config.use_rotary_positional_embeddings:
            # Rotary embeddings depend on the current latent grid size.
            rotary_emb = prepare_rotary_positional_embeddings(
                height=height * vae_scale_factor_spatial,
                width=width * vae_scale_factor_spatial,
                num_frames=num_frames,
                transformer_config=transformer_config,
                vae_scale_factor_spatial=vae_scale_factor_spatial,
                device=latent.device,
            )

        # One transformer call instead of many diffusion steps.
        predicted_noise = pipe.transformer(
            hidden_states=latent,
            encoder_hidden_states=prompt_embedding,
            timestep=timesteps,
            image_rotary_emb=rotary_emb,
            return_dict=False,
        )[0]

        # Convert the transformer output to the final latent.
        latent_generate = pipe.scheduler.get_velocity(predicted_noise, latent, timesteps)
        if patch_size_t is not None and ncopy > 0:
            # Remove the prepended frames.
            latent_generate = latent_generate[:, ncopy:, :, :, :]

        video_generate = pipe.decode_latents(latent_generate)
        return (video_generate * 0.5 + 0.5).clamp(0.0, 1.0)

    @torch.inference_mode()
    def _infer_crop_rgb_frames(self, frames_rgb: Sequence[np.ndarray]) -> torch.Tensor:
        """Run one spatial crop through DOVE."""
        frames_rgb, original_len = _ensure_min_frames(frames_rgb, self.params.temporal_min_frames)
        video_fchw = _frames_to_tensor(frames_rgb)
        video_fchw, pad_f, pad_h, pad_w, original_h, original_w = _pad_video_for_model(video_fchw)

        # DOVE first upsamples with plain interpolation, then refines with diffusion.
        up_h = int(video_fchw.shape[2]) * int(self.params.scale)
        up_w = int(video_fchw.shape[3]) * int(self.params.scale)

        align_corners = _align_corners_for_mode(self.params.upscale_mode)
        interp_kwargs = {"mode": self.params.upscale_mode}
        if align_corners is not None:
            interp_kwargs["align_corners"] = align_corners

        video_fchw = torch_f.interpolate(video_fchw, size=(up_h, up_w), **interp_kwargs)
        # CogVideoX VAE expects input in [-1, 1].
        video_fchw = video_fchw / 255.0 * 2.0 - 1.0
        video_bcfhw = video_fchw.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()

        generated = self.process_video(video_bcfhw)
        generated = _remove_padding(
            generated,
            pad_f=pad_f,
            pad_h=pad_h * int(self.params.scale),
            pad_w=pad_w * int(self.params.scale),
        )
        # Remove padding first, then trim back to the original HR crop shape.
        generated = generated[:, :, :original_len, : original_h * int(self.params.scale), : original_w * int(self.params.scale)]
        return generated[0].permute(1, 0, 2, 3).detach().cpu().float().contiguous()

    def _clip_boxes(self, mode: int, *, height: int, width: int) -> List[Tuple[int, int, int, int]]:
        # Map the spatial fallback mode to LR crop boxes.
        if int(mode) == 1:
            return [(0, 0, int(width), int(height))]
        if int(mode) == 2:
            return boxes_mode2(h=height, w=width)
        if int(mode) == 3:
            return boxes_mode3(h=height, w=width)
        raise ValueError(f"unsupported spatial mode: {mode}")

    def _infer_clip_with_mode(self, frames_rgb: Sequence[np.ndarray], mode: int) -> torch.Tensor:
        """Run one temporal chunk with a fixed spatial mode."""
        if not frames_rgb:
            raise ValueError("clip has no frames")

        height, width = frames_rgb[0].shape[:2]
        scale = int(self.params.scale)
        out_h = height * scale
        out_w = width * scale

        boxes = self._clip_boxes(mode, height=height, width=width)
        if len(boxes) == 1:
            return self._infer_crop_rgb_frames(frames_rgb)

        # Stitch on CPU in float32.
        accum = torch.zeros((len(frames_rgb), 3, out_h, out_w), dtype=torch.float32)
        weight = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32)

        for x0, y0, x1, y1 in boxes:
            # Each crop is processed as an independent small clip.
            crop_frames = [frame[y0:y1, x0:x1, :] for frame in frames_rgb]
            out_crop = self._infer_crop_rgb_frames(crop_frames)

            y0_hr = int(y0) * scale
            y1_hr = int(y1) * scale
            x0_hr = int(x0) * scale
            x1_hr = int(x1) * scale

            # Feather weights reduce seams between internal tile boundaries.
            feather = feather_weight_2d(
                height=y1_hr - y0_hr,
                width=x1_hr - x0_hr,
                fade=int(self.params.feather_px),
                touch_left=(x0 == 0),
                touch_right=(x1 == width),
                touch_top=(y0 == 0),
                touch_bottom=(y1 == height),
                device="cpu",
            )
            accum[:, :, y0_hr:y1_hr, x0_hr:x1_hr] += out_crop * feather[None, None, :, :]
            weight[:, :, y0_hr:y1_hr, x0_hr:x1_hr] += feather[None, None, :, :]

            if self.params.empty_cache:
                # Cache cleanup can reduce cumulative fragmentation.
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

        # Normalize by accumulated weights.
        weight = weight.clamp_min_(1e-6)
        return (accum / weight).contiguous()

    def infer_clip(self, frames_rgb: Sequence[np.ndarray], mode_hint: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """Infer one chunk, optionally retrying spatial modes on OOM."""
        modes: Iterable[int]
        if mode_hint is not None:
            modes = [int(mode_hint)]
        else:
            modes = self.params.candidate_spatial_modes()

        last_exc: Optional[BaseException] = None
        for mode in modes:
            try:
                out = self._infer_clip_with_mode(frames_rgb, int(mode))
                return out, int(mode)
            except Exception as exc:
                last_exc = exc
                if not _is_oom_error(exc):
                    # Non-OOM failures are logical or I/O errors. Do not retry modes.
                    raise
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
                continue

        if last_exc is None:
            raise RuntimeError("no spatial mode attempt was made")
        raise RuntimeError(f"DOVE inference failed for all spatial modes: {last_exc}") from last_exc
