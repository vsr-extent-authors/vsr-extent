import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

# Lowercase only; checks are case-insensitive
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg")


def _is_video_file(path: str) -> bool:
    try:
        return Path(path).suffix.lower() in VIDEO_EXTENSIONS
    except Exception:
        return str(path).lower().endswith(VIDEO_EXTENSIONS)


def read_frame_from_videos(frame_root):
    """
    Read frames from:
      - video file -> torchvision.io.read_video (RGB, TCHW)
      - folder of images -> cv2.imread (RGB), stacked to TCHW

    Returns:
      frames: torch.Tensor (T, C, H, W)
      fps: float or None
      size: (H, W) tuple (best-effort; legacy code mostly doesn't use it)
      video_name: str (basename without extension for video file)
    """
    frame_root = str(frame_root)

    if _is_video_file(frame_root):  # video file path
        bn = os.path.basename(frame_root)
        video_name = bn[: -len(Path(bn).suffix)] if Path(bn).suffix else bn

        frames, _, info = torchvision.io.read_video(
            filename=frame_root,
            pts_unit="sec",
            output_format="TCHW",  # RGB
        )
        fps = float(info.get("video_fps") or 0.0)
    else:
        video_name = os.path.basename(frame_root.rstrip("/"))
        frames_list = []
        fr_lst = sorted(os.listdir(frame_root))
        for fr in fr_lst:
            p = os.path.join(frame_root, fr)
            ext = Path(p).suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            img_bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            img_rgb = img_bgr[..., [2, 1, 0]]  # BGR -> RGB
            frames_list.append(img_rgb)

        fps = None
        if not frames_list:
            frames = torch.empty((0, 3, 0, 0), dtype=torch.uint8)
        else:
            frames = torch.from_numpy(np.asarray(frames_list, dtype=np.uint8)).permute(0, 3, 1, 2).contiguous()

    # best-effort size
    if isinstance(frames, torch.Tensor) and frames.ndim == 4 and frames.shape[0] > 0:
        size = (int(frames.shape[2]), int(frames.shape[3]))
    else:
        size = (0, 0)

    return frames, fps, size, video_name


def get_video_paths(input_root):
    video_paths = []
    for root, _, files in os.walk(input_root):
        for file in files:
            if Path(file).suffix.lower() in VIDEO_EXTENSIONS:
                video_paths.append(os.path.join(root, file))
    return sorted(video_paths)


def str_to_list(value):
    return list(map(int, value.split(",")))