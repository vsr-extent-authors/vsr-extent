#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import random
import shlex
import subprocess
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path


VIDEO_EXTS = {".mkv", ".mp4", ".mov", ".avi", ".webm", ".m4v"}
INT_MAX = 2_147_483_647

# Degradation params
SIGMA_MIN, SIGMA_MAX = 0.2, 3.0
SCALE_MIN, SCALE_MAX = 0.5, 1.5
NOISE_MIN, NOISE_MAX = 0.02, 0.15

SCALE_FLAGS = ["bicubic", "bilinear", "area"]

P_SKIP_BLUR_2 = 0.20
P_APPLY_UNSHARP = 0.40
P_GRAY_NOISE = 0.40
P_SWAP_STAGES = 0.50


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def deterministic_seed(seed_base: int, relpath: str) -> int:
    value = zlib.crc32(f"{seed_base}:{relpath}".encode("utf-8")) & 0x7FFFFFFF
    return value if value != 0 else 1


def list_videos(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")

    videos = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        raise RuntimeError(f"No videos found under: {root}")
    return videos


def ffprobe_size(path: Path) -> tuple[int, int]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        str(path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    s = res.stdout.strip()
    if "x" not in s:
        raise RuntimeError(f"Cannot parse width/height from ffprobe output for {path}: {s!r}")
    w_str, h_str = s.split("x", 1)
    return int(w_str), int(h_str)


def compute_lr_size(src_w: int, src_h: int, downscale_factor: int) -> tuple[int, int]:
    if downscale_factor <= 1:
        raise ValueError(f"downscale_factor must be > 1, got {downscale_factor}")

    if src_w % downscale_factor != 0 or src_h % downscale_factor != 0:
        raise ValueError(
            f"Source size {src_w}x{src_h} is not exactly divisible by x{downscale_factor}"
        )

    lr_w = src_w // downscale_factor
    lr_h = src_h // downscale_factor

    if lr_w <= 0 or lr_h <= 0:
        raise ValueError(f"Invalid final size after /{downscale_factor}: {lr_w}x{lr_h}")

    return lr_w, lr_h


def rand_sigma(rng: random.Random) -> str:
    return f"{rng.uniform(SIGMA_MIN, SIGMA_MAX):.2f}"


def rand_scale_filter(rng: random.Random) -> str:
    factor = rng.uniform(SCALE_MIN, SCALE_MAX)
    factor_s = f"{factor:.4f}"
    mode = rng.choice(SCALE_FLAGS)

    return (
        "scale="
        f"w='max(2,trunc(iw*{factor_s}/2)*2)':"
        f"h='max(2,trunc(ih*{factor_s}/2)*2)':"
        f"flags={mode}"
    )


def rand_noise_strength(rng: random.Random) -> int:
    strength = int(round(100.0 * rng.uniform(NOISE_MIN, NOISE_MAX)))
    return max(1, min(100, strength))


def rand_unsharp(rng: random.Random) -> str:
    amount = round(rng.uniform(1.5, 3.0), 2)
    size = rng.choice([3, 5, 7])
    return (
        "unsharp="
        f"luma_msize_x={size}:"
        f"luma_msize_y={size}:"
        f"luma_amount={amount}"
    )


def rand_noise_filter(rng: random.Random, gray: bool) -> str:
    strength = rand_noise_strength(rng)

    if gray:
        seed = rng.randint(0, INT_MAX)
        return f"noise=alls={strength}:all_seed={seed}"

    seeds = [rng.randint(0, INT_MAX) for _ in range(3)]
    return (
        "noise="
        f"c0s={strength}:c1s={strength}:c2s={strength}:"
        f"c0_seed={seeds[0]}:c1_seed={seeds[1]}:c2_seed={seeds[2]}"
    )


def make_stage(rng: random.Random) -> dict:
    blur = f"gblur=sigma={rand_sigma(rng)}"
    scale = rand_scale_filter(rng)
    gray = rng.random() < P_GRAY_NOISE
    noise = rand_noise_filter(rng, gray=gray)
    unsharp = rand_unsharp(rng) if rng.random() < P_APPLY_UNSHARP else None

    return {
        "blur": blur,
        "scale": scale,
        "noise": noise,
        "unsharp": unsharp,
    }


def build_filtergraph(rng: random.Random, final_w: int, final_h: int) -> str:
    stages = [make_stage(rng), make_stage(rng)]

    if rng.random() < P_SWAP_STAGES:
        stages.reverse()

    if rng.random() < P_SKIP_BLUR_2:
        stages[1]["blur"] = None

    filters: list[str] = []

    filters.append("format=gbrp")

    for stage in stages:
        if stage["blur"] is not None:
            filters.append(stage["blur"])
        filters.append(stage["scale"])
        filters.append(stage["noise"])
        if stage["unsharp"] is not None:
            filters.append(stage["unsharp"])

    filters.append(f"scale={final_w}:{final_h}:flags=lanczos")
    filters.append("setsar=1")
    filters.append("format=rgb24")

    return ",".join(filters)


def build_ffmpeg_cmd(
    src: Path,
    dst: Path,
    vf: str,
    x264rgb_preset: str,
    ffmpeg_threads: int,
) -> list[str]:
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        "-i", str(src),
        "-map", "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf", vf,
        "-c:v", "libx264rgb",
        "-qp", "0",
        "-preset", x264rgb_preset,
        "-pix_fmt", "rgb24",
        "-threads", str(ffmpeg_threads),
        "-map_metadata", "-1",
        str(dst),
    ]


def capture_output_text(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        parts = []
        if out:
            parts.append(out)
        if err:
            parts.append(err)
        if not parts:
            parts.append(f"[no output, exit_code={res.returncode}]")
        return "\n".join(parts)
    except Exception as e:
        return f"[failed to run {shlex.join(cmd)}: {e}]"


def write_environment(output_root: Path) -> None:
    blocks = [
        f"$ {shlex.join([sys.executable, '--version'])}\n{capture_output_text([sys.executable, '--version'])}",
        f"$ ffmpeg -version\n{capture_output_text(['ffmpeg', '-version'])}",
        f"$ ffprobe -version\n{capture_output_text(['ffprobe', '-version'])}",
        f"$ uname -a\n{capture_output_text(['uname', '-a'])}",
    ]
    (output_root / "ENVIRONMENT.txt").write_text(
        "\n\n".join(blocks) + "\n",
        encoding="utf-8",
    )


def write_commands_files(output_root: Path, records: list[dict]) -> None:
    commands = [r["command"] for r in records if r.get("command")]
    (output_root / "COMMANDS.txt").write_text(
        "\n".join(commands) + ("\n" if commands else ""),
        encoding="utf-8",
    )

    failed_commands = [
        r["command"]
        for r in records
        if r.get("status") == "failed" and r.get("command")
    ]
    (output_root / "FAILED_COMMANDS.txt").write_text(
        "\n".join(failed_commands) + ("\n" if failed_commands else ""),
        encoding="utf-8",
    )


def process_one(
    src: Path,
    input_root: Path,
    output_root: Path,
    seed_base: int,
    downscale_factor: int,
    x264rgb_preset: str,
    ffmpeg_threads: int,
    overwrite: bool,
    skip_existing: bool,
    dry_run: bool,
) -> dict:
    relpath = src.relative_to(input_root).as_posix()
    dst = output_root / relpath
    dst.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "relpath": relpath,
        "src": str(src),
        "dst": str(dst),
        "seed": None,
        "gt_width": None,
        "gt_height": None,
        "lr_width": None,
        "lr_height": None,
        "downscale_factor": downscale_factor,
        "x264rgb_preset": x264rgb_preset,
        "qp": 0,
        "ffmpeg_threads": ffmpeg_threads,
        "filtergraph": None,
        "command": None,
        "status": None,
        "error": None,
        "processed_at_utc": utc_now_iso(),
    }

    try:
        seed = deterministic_seed(seed_base, relpath)
        src_w, src_h = ffprobe_size(src)
        lr_w, lr_h = compute_lr_size(src_w, src_h, downscale_factor)

        rng = random.Random(seed)
        vf = build_filtergraph(rng, lr_w, lr_h)
        cmd = build_ffmpeg_cmd(
            src=src,
            dst=dst,
            vf=vf,
            x264rgb_preset=x264rgb_preset,
            ffmpeg_threads=ffmpeg_threads,
        )
        cmd_str = shlex.join(cmd)

        record.update({
            "seed": seed,
            "gt_width": src_w,
            "gt_height": src_h,
            "lr_width": lr_w,
            "lr_height": lr_h,
            "filtergraph": vf,
            "command": cmd_str,
        })

        if dst.exists():
            if overwrite:
                logging.info("[OVERWRITE] %s", relpath)
            elif skip_existing:
                logging.info("[SKIP] %s", relpath)
                record["status"] = "skipped"
                return record
            else:
                raise FileExistsError(
                    f"Output already exists: {dst}\n"
                    f"Use --overwrite or --skip-existing"
                )

        logging.info("[RUN] %s", relpath)
        logging.debug(cmd_str)

        if dry_run:
            print(cmd_str)
            record["status"] = "dry-run"
            return record

        try:
            subprocess.run(cmd, check=True)
        except Exception:
            try:
                if dst.exists():
                    dst.unlink()
            except Exception:
                pass
            raise

        record["status"] = "ok"
        return record

    except Exception as e:
        logging.error("[FAIL] %s: %s", relpath, e)
        record["status"] = "failed"
        record["error"] = str(e)
        return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate HARD LR x4 videos from GT videos, preserving lossless RGB output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--input", required=True, type=Path, help="Input directory with GT videos")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for HARD LR videos")
    parser.add_argument("--seed-base", type=int, default=20260411, help="Base integer for deterministic per-file seeds")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel ffmpeg processes")
    parser.add_argument("--ffmpeg-threads", type=int, default=2, help="Threads per ffmpeg process")
    parser.add_argument("--downscale-factor", type=int, default=4, help="Final GT->LR scale factor")
    parser.add_argument("--x264rgb-preset", type=str, default="slow", help="Preset for libx264rgb lossless output")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--skip-existing", action="store_true", help="Skip outputs that already exist")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only, do not run ffmpeg")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 2

    if args.ffmpeg_threads < 1:
        print("--ffmpeg-threads must be >= 1", file=sys.stderr)
        return 2

    if args.downscale_factor <= 1:
        print("--downscale-factor must be > 1", file=sys.stderr)
        return 2

    if args.overwrite and args.skip_existing:
        print("Use only one of --overwrite / --skip-existing", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    try:
        videos = list_videos(args.input)
    except Exception as e:
        logging.error("%s", e)
        return 1

    args.output.mkdir(parents=True, exist_ok=True)

    logging.info("Input dir        : %s", args.input)
    logging.info("Output dir       : %s", args.output)
    logging.info("Videos           : %d", len(videos))
    logging.info("Seed base        : %d", args.seed_base)
    logging.info("Jobs             : %d", args.jobs)
    logging.info("ffmpeg threads   : %d", args.ffmpeg_threads)
    logging.info("Downscale factor : x%d", args.downscale_factor)
    logging.info("x264rgb preset   : %s", args.x264rgb_preset)

    records: list[dict] = []

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        future_map = {
            executor.submit(
                process_one,
                src,
                args.input,
                args.output,
                args.seed_base,
                args.downscale_factor,
                args.x264rgb_preset,
                args.ffmpeg_threads,
                args.overwrite,
                args.skip_existing,
                args.dry_run,
            ): src
            for src in videos
        }

        for future in cf.as_completed(future_map):
            records.append(future.result())

    records.sort(key=lambda x: x["relpath"])
    failures = [r for r in records if r["status"] == "failed"]

    manifest = {
        "generated_at_utc": utc_now_iso(),
        "config": {
            "input_dir": str(args.input),
            "output_dir": str(args.output),
            "seed_base": args.seed_base,
            "jobs": args.jobs,
            "ffmpeg_threads": args.ffmpeg_threads,
            "downscale_factor": args.downscale_factor,
            "x264rgb_preset": args.x264rgb_preset,
            "overwrite": args.overwrite,
            "skip_existing": args.skip_existing,
            "dry_run": args.dry_run,
            "pipeline": {
                "sigma_range": [SIGMA_MIN, SIGMA_MAX],
                "scale_range": [SCALE_MIN, SCALE_MAX],
                "noise_range": [NOISE_MIN, NOISE_MAX],
                "scale_flags": SCALE_FLAGS,
                "p_skip_blur_2": P_SKIP_BLUR_2,
                "p_apply_unsharp": P_APPLY_UNSHARP,
                "p_gray_noise": P_GRAY_NOISE,
                "p_swap_stages": P_SWAP_STAGES,
                "final_resize": "GT/x4",
                "output_codec": "libx264rgb -qp 0",
                "output_pix_fmt": "rgb24",
                "no_yuv_conversion": True,
                "no_lossy_compression_artifacts": True,
            },
        },
        "summary": {
            "total_inputs": len(videos),
            "ok": sum(1 for r in records if r["status"] == "ok"),
            "skipped": sum(1 for r in records if r["status"] == "skipped"),
            "dry_run": sum(1 for r in records if r["status"] == "dry-run"),
            "failed": len(failures),
        },
        "clips": records,
        "failures": failures,
    }

    manifest_path = args.output / "HARD_MANIFEST.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    logging.info("Manifest written: %s", manifest_path)

    write_commands_files(args.output, records)
    write_environment(args.output)

    if failures:
        failures_path = args.output / "HARD_FAILURES.json"
        with failures_path.open("w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)
        logging.error("Failures: %d", len(failures))
        logging.error("Failures written: %s", failures_path)
        return 3

    logging.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())