#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""DOVE batch wrapper for the SR orchestrator."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# When executed as `/usr/local/bin/batch`, helper modules live in `/workspace`.
# Add both locations explicitly.
THIS_FILE = Path(__file__).resolve()
for extra_path in (THIS_FILE.parent, Path("/workspace")):
    extra = str(extra_path)
    if extra not in sys.path:
        sys.path.insert(0, extra)

import torch

from dove_runtime import DOVEParams, DOVERuntime
from dove_videoio import FFmpegWriter, chw_float_to_rgb_u8, open_video_capture, read_next_frame_rgb


def eprint(*args: object) -> None:
    # Flush error logs immediately so they are visible in container logs.
    print(*args, file=sys.stderr, flush=True)


def iprint(*args: object) -> None:
    # Same for regular informational logs.
    print(*args, file=sys.stdout, flush=True)


def _ensure_parent(path: Path) -> None:
    # The output path may be nested.
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _read_manifest_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read manifest JSONL line by line."""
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


def _write_frames_to_ffmpeg(writer: FFmpegWriter, clip_fchw: torch.Tensor) -> None:
    """Write a clip `[F, C, H, W]` in `[0, 1]` frame by frame."""
    if clip_fchw.ndim != 4:
        raise ValueError(f"ожидался клип в формате [F,C,H,W], получено {tuple(clip_fchw.shape)}")
    for idx in range(int(clip_fchw.shape[0])):
        writer.write_rgb_u8(chw_float_to_rgb_u8(clip_fchw[idx]))


def process_one_video(
    *,
    in_path: Path,
    out_path: Path,
    runtime: DOVERuntime,
    params: DOVEParams,
) -> None:
    """Process one video with streaming chunked inference."""
    in_path = Path(in_path)
    out_path = Path(out_path)
    _ensure_parent(out_path)

    cap, fps, first = open_video_capture(in_path)
    # Create the writer after the output size is known.
    writer: Optional[FFmpegWriter] = None

    try:
        if fps <= 0:
            # Fall back if OpenCV reports an invalid FPS.
            fps = float(params.fps_fallback)

        in_h, in_w = first.shape[:2]
        out_h = int(in_h) * int(params.scale)
        out_w = int(in_w) * int(params.scale)

        req_t = max(int(params.temporal_min_frames), int(params.temporal_frames))
        req_o = max(0, int(params.temporal_overlap))
        if req_o >= req_t:
            # Overlap must stay smaller than the chunk.
            req_o = max(0, req_t - 1)

        # In `auto`, lock the first successful mode for the whole video.
        fixed_spatial_modes = params.candidate_spatial_modes()
        locked_mode: Optional[int] = fixed_spatial_modes[0] if len(fixed_spatial_modes) == 1 else None

        iprint(
            f"[dove] video={in_path} fps={fps:.6f} in={in_w}x{in_h} out={out_w}x{out_h} "
            f"T={req_t} O={req_o} spatial={params.spatial_mode}"
        )

        writer = FFmpegWriter(
            out_path=out_path,
            fps=fps,
            width=out_w,
            height=out_h,
            crf=params.ffmpeg_crf,
            preset=params.ffmpeg_preset,
        )

        frames_buf: List[Any] = [first]
        prev_overlap_out: Optional[torch.Tensor] = None
        first_chunk = True
        eof = False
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
            d = len(frames_buf)
            iprint(f"[dove] chunk={chunk_idx} frames={d} eof={int(eof)} mode={locked_mode or 'auto'}")

            out_clip, mode_used = runtime.infer_clip(frames_buf, mode_hint=locked_mode)
            if locked_mode is None:
                # Keep the first successful auto mode for the rest of the video.
                locked_mode = int(mode_used)
                iprint(f"[dove] locked spatial mode={locked_mode} for {in_path.name}")

            if first_chunk:
                if eof:
                    # The whole video fits into one chunk.
                    _write_frames_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                    break

                if req_o == 0 or d <= req_o:
                    # With no overlap, or when the chunk is too short, keep it as tail.
                    prev_overlap_out = out_clip
                else:
                    # Write the non-overlapping head and keep the tail.
                    head = out_clip[: d - req_o]
                    tail = out_clip[d - req_o :]
                    _write_frames_to_ffmpeg(writer, head)
                    total_written += int(head.shape[0])
                    prev_overlap_out = tail

                first_chunk = False
            else:
                if eof:
                    # Final chunk: close the previous tail and write the rest.
                    if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
                        overlap = min(req_o, int(prev_overlap_out.shape[0]), int(out_clip.shape[0]))
                        if overlap > 0:
                            # Blend the seam with a simple average.
                            blended = 0.5 * (prev_overlap_out[:overlap] + out_clip[:overlap])
                            _write_frames_to_ffmpeg(writer, blended)
                            total_written += int(blended.shape[0])

                            rest = out_clip[overlap:]
                            if int(rest.shape[0]) > 0:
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

                if req_o == 0:
                    # With no overlap, chunks can be written directly.
                    _write_frames_to_ffmpeg(writer, out_clip)
                    total_written += int(out_clip.shape[0])
                    prev_overlap_out = None
                else:
                    # Write the blended seam, then the middle, then keep the tail.
                    overlap = 0
                    if prev_overlap_out is not None:
                        overlap = min(req_o, int(prev_overlap_out.shape[0]), int(out_clip.shape[0]))

                    if overlap > 0 and prev_overlap_out is not None:
                        blended = 0.5 * (prev_overlap_out[:overlap] + out_clip[:overlap])
                        _write_frames_to_ffmpeg(writer, blended)
                        total_written += int(blended.shape[0])

                    if d > req_o:
                        mid_start = int(req_o)
                        mid_end = int(d - req_o)
                        if mid_end > mid_start:
                            mid = out_clip[mid_start:mid_end]
                            _write_frames_to_ffmpeg(writer, mid)
                            total_written += int(mid.shape[0])
                        prev_overlap_out = out_clip[d - req_o :]
                    else:
                        prev_overlap_out = out_clip

            if eof:
                break

            # Keep only the overlap tail for the next iteration.
            frames_buf = frames_buf[-req_o:] if req_o > 0 else []
            if params.empty_cache:
                # Periodic cache cleanup can reduce cumulative fragmentation.
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

        if prev_overlap_out is not None and prev_overlap_out.numel() > 0:
            # Final safety flush for any unconsumed tail.
            _write_frames_to_ffmpeg(writer, prev_overlap_out)
            total_written += int(prev_overlap_out.shape[0])

        writer.close()
        writer = None
        iprint(f"[dove] wrote {total_written} frames -> {out_path}")

    except Exception:
        # Best-effort cleanup on failure.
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


def run_batch(manifest_path: Path, status_out: Path) -> None:
    """Process one manifest with a single shared model instance."""
    params = DOVEParams.from_env()
    if not torch.cuda.is_available():
        raise RuntimeError("DOVE требует CUDA (GPU). В этом запуске контейнера GPU недоступна.")
    if not params.model_path.exists():
        raise RuntimeError(f"путь к модели DOVE не существует: {params.model_path}")

    with contextlib.suppress(Exception):
        torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]

    iprint(f"[dove] model={params.model_path}")
    iprint(f"[dove] prompt_embedding={params.prompt_embedding_path}")
    iprint(
        f"[dove] dtype={params.dtype_name} cpu_offload={int(params.cpu_offload)} "
        f"vae_st={int(params.vae_slicing_tiling)} spatial={params.spatial_mode}"
    )
    iprint(
        f"[dove] temporal_frames={params.temporal_frames} temporal_overlap={params.temporal_overlap} "
        f"min_frames={params.temporal_min_frames}"
    )
    iprint(f"[dove] ffmpeg={shutil.which(os.environ.get('FFMPEG_BIN', 'ffmpeg')) or 'NOT_IN_PATH'}")

    # One model instance for the whole manifest.
    runtime = DOVERuntime(params)

    manifest_path = Path(manifest_path)
    status_out = Path(status_out)
    _ensure_parent(status_out)

    items = _read_manifest_jsonl(manifest_path)
    if not items:
        iprint(f"[dove] manifest is empty: {manifest_path}")
        status_out.write_text("", encoding="utf-8")
        return

    with status_out.open("w", encoding="utf-8") as status_file:
        for idx, rec in enumerate(items, start=1):
            # The orchestrator expects one status line per input_hash.
            input_hash = str(rec.get("input_hash") or "")
            input_type = str(rec.get("input_type") or "").lower()
            input_path = rec.get("input_path")
            output_path = rec.get("output_path")

            if not input_hash or not input_path or not output_path:
                eprint(f"[dove] некорректная строка manifest #{idx}: нет input_hash/input_path/output_path")
                continue

            if input_type != "video":
                iprint(f"[dove] пропуск ih={input_hash}: input_type={input_type!r} (ожидался 'video')")
                status_file.write(json.dumps({"input_hash": input_hash, "status": "skipped"}, ensure_ascii=False) + "\n")
                status_file.flush()
                continue

            iprint(f"[dove] process #{idx}/{len(items)} ih={input_hash} in={input_path} -> out={output_path}")
            try:
                process_one_video(
                    in_path=Path(str(input_path)),
                    out_path=Path(str(output_path)),
                    runtime=runtime,
                    params=params,
                )
                status_file.write(json.dumps({"input_hash": input_hash, "status": "success"}, ensure_ascii=False) + "\n")
                status_file.flush()
            except Exception as exc:
                # One failed video must not abort the whole manifest.
                eprint(f"[dove] ERROR ih={input_hash}: {exc}")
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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="batch",
        description="Пакетная обертка DOVE для SR-оркестратора (манифест/статусы).",
    )
    # Keep compatibility with both container entrypoint styles.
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
        help="Путь к JSONL-манифесту (или переменная окружения SR_MANIFEST).",
    )
    parser.add_argument(
        "--status-out",
        dest="status_out",
        type=str,
        default=os.getenv("SR_STATUS_OUT"),
        help="Путь к JSONL-файлу статусов (или переменная окружения SR_STATUS_OUT).",
    )

    args = parser.parse_args(argv)
    if args.command not in (None, "batch"):
        parser.error(f"неизвестная команда: {args.command!r} (ожидалось 'batch')")
    if not args.manifest:
        parser.error("--manifest не передан и SR_MANIFEST не задан")
    if not args.status_out:
        parser.error("--status-out не передан и SR_STATUS_OUT не задан")

    run_batch(Path(args.manifest), Path(args.status_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
