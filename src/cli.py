"""Command-line interface for colab-gpu-renderer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .config import load_config
from .gpu_detect import select_encoder
from .logger import setup_logger
from .renderer import render_concat_directory, render_demo_video, render_single_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render.py",
        description="GPU-accelerated FFmpeg video renderer with automatic NVIDIA NVENC detection and CPU fallback.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/render_config.yaml"),
        help="Path to YAML render configuration file (default: config/render_config.yaml).",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input",
        type=Path,
        help="Path to a single input video file to render.",
    )
    source.add_argument(
        "--input-dir",
        type=Path,
        help="Directory of video clips to normalize and concatenate.",
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Generate a synthetic test video to benchmark GPU/CPU encoding.",
    )
    source.add_argument(
        "--check-gpu",
        action="store_true",
        help="Only check nvidia-smi, FFmpeg, and NVENC availability, then exit.",
    )

    parser.add_argument("--demo-duration", type=float, default=5.0, help="Duration in seconds for --demo (default: 5.0).")
    parser.add_argument("--output", type=Path, default=None, help="Output file path (extension adjusted to match --format).")

    # Easy overrides for resolution, FPS, bitrate, and output format
    parser.add_argument("--width", type=int, default=None, help="Output video width in pixels (even number).")
    parser.add_argument("--height", type=int, default=None, help="Output video height in pixels (even number).")
    parser.add_argument("--fps", type=float, default=None, help="Output frames per second.")
    parser.add_argument("--bitrate", type=str, default=None, help='Target video bitrate (e.g. "8M", "12M", "5000k").')
    parser.add_argument("--maxrate", type=str, default=None, help='Max video bitrate (e.g. "12M").')
    parser.add_argument("--bufsize", type=str, default=None, help='Rate-control buffer size (e.g. "16M").')
    parser.add_argument("--format", dest="output_format", type=str, default=None, choices=["mp4", "mov", "mkv"], help="Output container format.")
    parser.add_argument("--scale-mode", type=str, default=None, choices=["pad", "crop", "stretch"], help="Aspect-ratio handling mode.")
    parser.add_argument("--fade-in", dest="fade_in_sec", type=float, default=None, help="Fade-in duration in seconds.")
    parser.add_argument("--fade-out", dest="fade_out_sec", type=float, default=None, help="Fade-out duration in seconds.")

    # Encoding overrides
    parser.add_argument("--mode", type=str, default=None, choices=["auto", "gpu", "cpu"], help="Encoding mode: auto (default), gpu, or cpu.")
    parser.add_argument("--codec", dest="codec_family", type=str, default=None, choices=["h264", "hevc"], help="Codec family: h264 or hevc.")
    parser.add_argument("--rate-control", type=str, default=None, choices=["vbr", "cq"], help="Rate control mode: vbr or cq.")
    parser.add_argument("--cq", type=int, default=None, help="Constant quality value when --rate-control cq.")
    parser.add_argument("--nvenc-preset", type=str, default=None, help="NVENC preset (p1..p7).")
    parser.add_argument("--cpu-preset", type=str, default=None, help="CPU x264/x265 preset (e.g. fast, medium, slow).")
    parser.add_argument("--log-level", type=str, default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging verbosity.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides = {
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "bitrate": args.bitrate,
        "maxrate": args.maxrate,
        "bufsize": args.bufsize,
        "output_format": args.output_format,
        "scale_mode": args.scale_mode,
        "fade_in_sec": args.fade_in_sec,
        "fade_out_sec": args.fade_out_sec,
        "mode": args.mode,
        "codec_family": args.codec_family,
        "rate_control": args.rate_control,
        "cq": args.cq,
        "nvenc_preset": args.nvenc_preset,
        "cpu_preset": args.cpu_preset,
        "log_level": args.log_level,
    }

    try:
        cfg_path = args.config if args.config.exists() else None
        if args.config != Path("config/render_config.yaml") and cfg_path is None:
            raise FileNotFoundError(f"Config file not found: {args.config}")
        cfg = load_config(config_path=cfg_path, overrides=overrides)
        logger = setup_logger(
            level=cfg.logging.level,
            log_dir=Path(cfg.paths.logs_dir),
            log_to_file=cfg.logging.log_to_file,
        )

        if args.check_gpu:
            sel = select_encoder(mode=cfg.encoding.mode, codec_family=cfg.encoding.codec_family, logger=logger)
            print(f"\nEncoder selected : {sel.codec}")
            print(f"Hardware accel   : {'YES (NVIDIA NVENC)' if sel.is_gpu else 'NO (CPU fallback)'}")
            print(f"GPU detected     : {sel.gpu_info.name or 'None'}")
            print(f"Reason           : {sel.reason}")
            return 0

        if args.demo:
            render_demo_video(args.output, cfg, logger, duration_sec=args.demo_duration)
            return 0

        if args.input:
            render_single_video(args.input, args.output, cfg, logger)
            return 0

        target_dir = args.input_dir or Path(cfg.paths.input_dir)
        render_concat_directory(target_dir, args.output, cfg, logger)
        return 0

    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
