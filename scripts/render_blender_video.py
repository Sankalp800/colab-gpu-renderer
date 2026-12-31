#!/usr/bin/env python3
"""Render a Blender 3D scene to PNG frames, then encode to MP4 using NVENC (or CPU fallback)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.ffmpeg_runner import run_ffmpeg_with_progress
from src.gpu_detect import select_encoder
from src.logger import setup_logger
from src.renderer import build_encoder_args, build_output_args


def find_blender(explicit: str | None = None) -> str:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"Blender binary not found: {explicit}")
    found = shutil.which("blender")
    if found:
        return found
    raise FileNotFoundError(
        "Blender executable not found on PATH. Install Blender 4.2+ or pass --blender-bin /path/to/blender."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Blender 3D scene + encode with NVENC/CPU fallback.")
    parser.add_argument("--scene", type=Path, default=Path("scenes/snowy_train_scene.py"))
    parser.add_argument("--frames-dir", type=Path, default=Path("output/snowy_train_frames"))
    parser.add_argument("--output", type=Path, default=Path("output/snowy_train.mp4"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--bitrate", type=str, default="10M")
    parser.add_argument("--format", dest="output_format", type=str, default="mp4", choices=["mp4", "mov", "mkv"])
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--codec", dest="codec_family", type=str, default="h264", choices=["h264", "hevc"])
    parser.add_argument("--blender-bin", type=str, default=None)
    parser.add_argument("--keep-frames", action="store_true", help="Keep rendered PNG frames after encoding.")
    args = parser.parse_args()

    logger = setup_logger(level="INFO", log_dir=Path("logs"), log_to_file=True)

    try:
        blender_bin = find_blender(args.blender_bin)
        scene_path = args.scene.resolve()
        if not scene_path.exists():
            raise FileNotFoundError(f"Scene script not found: {scene_path}")

        frames_dir = args.frames_dir
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

        blender_cmd = [
            blender_bin,
            "--background",
            "--python",
            str(scene_path),
            "--",
            "--output-dir",
            str(frames_dir),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--fps",
            str(args.fps),
            "--duration",
            str(args.duration),
            "--samples",
            str(args.samples),
            "--device",
            args.mode,
        ]
        logger.info("Starting Blender Cycles render: %s", " ".join(blender_cmd))
        proc = subprocess.run(blender_cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender failed with exit code {proc.returncode}")

        png_files = sorted(frames_dir.glob("frame_*.png"))
        if not png_files:
            raise FileNotFoundError(f"No PNG frames rendered in {frames_dir}")
        logger.info("Rendered %d frames to %s", len(png_files), frames_dir)

        cfg = load_config(
            overrides={
                "width": args.width,
                "height": args.height,
                "fps": float(args.fps),
                "bitrate": args.bitrate,
                "output_format": args.output_format,
                "mode": args.mode,
                "codec_family": args.codec_family,
                "fade_in_sec": 0.4,
                "fade_out_sec": 0.5,
            }
        )
        selection = select_encoder(mode=cfg.encoding.mode, codec_family=cfg.encoding.codec_family, logger=logger)
        out_path = args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)

        vf_parts = [f"format={cfg.video.pixel_format}"]
        if args.duration > 1.2:
            vf_parts.insert(0, f"fade=t=out:st={args.duration - 0.5:.3f}:d=0.5")
            vf_parts.insert(0, "fade=t=in:st=0:d=0.4")

        def _build_encode(sel):
            return [
                sel.ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(args.fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-vf",
                ",".join(vf_parts),
                *build_encoder_args(cfg, sel),
                *build_output_args(cfg, out_path),
            ]

        try:
            elapsed = run_ffmpeg_with_progress(_build_encode(selection), args.duration, logger, description="Encoding MP4")
        except RuntimeError:
            if selection.is_gpu and cfg.encoding.mode == "auto":
                logger.warning("NVENC encode failed; retrying with CPU fallback.")
                selection = select_encoder(mode="cpu", codec_family=cfg.encoding.codec_family, logger=logger)
                elapsed = run_ffmpeg_with_progress(
                    _build_encode(selection), args.duration, logger, description="Encoding MP4 (CPU)"
                )
            else:
                raise

        size_mb = out_path.stat().st_size / (1024 * 1024)
        logger.info("------------------------------------------------------------")
        logger.info("3D Animation complete!")
        logger.info("  Output   : %s (%.2f MB)", out_path, size_mb)
        logger.info("  Encoder  : %s [%s]", selection.codec, "GPU (NVENC)" if selection.is_gpu else "CPU")
        logger.info("  Encode   : %.2fs", elapsed)
        logger.info("------------------------------------------------------------")

        if not args.keep_frames:
            shutil.rmtree(frames_dir, ignore_errors=True)
        return 0
    except Exception as exc:
        logger.error("Failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
