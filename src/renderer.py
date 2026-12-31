"""Core video rendering pipeline supporting single files, concatenation, and demo generation."""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import List, Optional

from .config import RenderConfig
from .ffmpeg_runner import (
    RenderResult,
    get_media_duration,
    has_audio_stream,
    run_ffmpeg_with_progress,
)
from .gpu_detect import EncoderSelection, select_encoder

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}


def build_scale_filter(cfg: RenderConfig) -> str:
    """Build FFmpeg video scaling filter according to configured scale_mode."""
    w, h = cfg.video.width, cfg.video.height
    mode = cfg.video.scale_mode
    if mode == "pad":
        return (
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={cfg.video.pad_color},"
            f"setsar=1"
        )
    if mode == "crop":
        return (
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},"
            f"setsar=1"
        )
    return f"scale={w}:{h},setsar=1"


def build_video_filters(cfg: RenderConfig, duration_sec: Optional[float] = None) -> str:
    """Assemble full video filter graph string."""
    filters = [build_scale_filter(cfg), f"fps={cfg.video.fps}"]
    if cfg.video.fade_in_sec > 0:
        filters.append(f"fade=t=in:st=0:d={cfg.video.fade_in_sec}")
    if cfg.video.fade_out_sec > 0 and duration_sec and duration_sec > cfg.video.fade_out_sec:
        st = max(0.0, duration_sec - cfg.video.fade_out_sec)
        filters.append(f"fade=t=out:st={st:.3f}:d={cfg.video.fade_out_sec}")
    filters.append(f"format={cfg.video.pixel_format}")
    return ",".join(filters)


def build_encoder_args(cfg: RenderConfig, selection: EncoderSelection) -> List[str]:
    """Return FFmpeg video encoder and rate-control flags for the selected codec."""
    args: List[str] = ["-c:v", selection.codec]

    if selection.is_gpu:
        args.extend(["-preset", cfg.encoding.nvenc_preset])
        if cfg.encoding.rate_control == "cq":
            args.extend(["-rc", "vbr", "-cq", str(cfg.encoding.cq), "-b:v", "0"])
        else:
            args.extend(
                [
                    "-rc",
                    "vbr",
                    "-b:v",
                    cfg.video.bitrate,
                    "-maxrate",
                    cfg.video.maxrate,
                    "-bufsize",
                    cfg.video.bufsize,
                ]
            )
    else:
        args.extend(["-preset", cfg.encoding.cpu_preset])
        if cfg.encoding.rate_control == "cq":
            args.extend(["-crf", str(cfg.encoding.cq)])
        else:
            args.extend(
                [
                    "-b:v",
                    cfg.video.bitrate,
                    "-maxrate",
                    cfg.video.maxrate,
                    "-bufsize",
                    cfg.video.bufsize,
                ]
            )

    args.extend(["-pix_fmt", cfg.video.pixel_format])
    return args


def build_output_args(cfg: RenderConfig, output_path: Path) -> List[str]:
    """Return container/muxing flags for the output file."""
    args: List[str] = []
    if cfg.encoding.faststart and output_path.suffix.lower() in {".mp4", ".mov"}:
        args.extend(["-movflags", "+faststart"])
    args.append(str(output_path))
    return args


def _resolve_output_path(cfg: RenderConfig, output_path: Optional[Path], default_stem: Optional[str] = None) -> Path:
    ext = f".{cfg.video.output_format.lower().lstrip('.')}"
    if output_path is not None:
        out = Path(output_path)
        if out.suffix.lower() != ext:
            out = out.with_suffix(ext)
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    out_dir = Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = default_stem or cfg.paths.default_output_name
    return out_dir / f"{stem}{ext}"


def _log_summary(result: RenderResult, logger: logging.Logger) -> None:
    size_mb = result.file_size_bytes / (1024 * 1024)
    accel = "GPU (NVENC)" if result.is_gpu else "CPU"
    logger.info("------------------------------------------------------------")
    logger.info("Render complete!")
    logger.info("  Output   : %s", result.output_path)
    logger.info("  Encoder  : %s [%s]", result.codec, accel)
    logger.info("  Size     : %.2f MB", size_mb)
    if result.duration_sec is not None:
        speed = result.duration_sec / max(result.elapsed_sec, 0.001)
        logger.info("  Duration : %.2fs (rendered in %.2fs, %.2fx realtime)", result.duration_sec, result.elapsed_sec, speed)
    else:
        logger.info("  Elapsed  : %.2fs", result.elapsed_sec)
    logger.info("------------------------------------------------------------")


def _run_with_cpu_fallback(
    build_cmd_fn,
    cfg: RenderConfig,
    selection: EncoderSelection,
    expected_duration: Optional[float],
    output_path: Path,
    logger: logging.Logger,
    description: str,
) -> tuple[EncoderSelection, float]:
    """Execute render command; if auto mode NVENC fails mid-run, retry on CPU."""
    cmd = build_cmd_fn(selection)
    try:
        elapsed = run_ffmpeg_with_progress(cmd, expected_duration, logger, description=description)
        return selection, elapsed
    except RuntimeError:
        if selection.is_gpu and cfg.encoding.mode == "auto":
            logger.warning("NVENC render failed at runtime; retrying with CPU fallback.")
            cpu_selection = select_encoder(mode="cpu", codec_family=cfg.encoding.codec_family, logger=logger)
            cpu_cmd = build_cmd_fn(cpu_selection)
            elapsed = run_ffmpeg_with_progress(cpu_cmd, expected_duration, logger, description=f"{description} (CPU)")
            return cpu_selection, elapsed
        raise


def render_single_video(
    input_path: Path,
    output_path: Optional[Path],
    cfg: RenderConfig,
    logger: logging.Logger,
) -> RenderResult:
    """Transcode and standardize a single video file."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    out_path = _resolve_output_path(cfg, output_path, default_stem=f"{input_path.stem}_rendered")
    selection = select_encoder(mode=cfg.encoding.mode, codec_family=cfg.encoding.codec_family, logger=logger)
    duration = get_media_duration(selection.ffprobe_path, input_path)
    audio_present = has_audio_stream(selection.ffprobe_path, input_path)

    logger.info(
        "Rendering single video: %s -> %s (%dx%d @ %s fps, %s, %s)",
        input_path.name,
        out_path.name,
        cfg.video.width,
        cfg.video.height,
        cfg.video.fps,
        cfg.video.bitrate,
        cfg.video.output_format.upper(),
    )

    vf = build_video_filters(cfg, duration_sec=duration)

    def _build(sel: EncoderSelection) -> List[str]:
        cmd = [sel.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        cmd.append("-y" if cfg.encoding.overwrite else "-n")
        cmd.extend(["-i", str(input_path)])
        cmd.extend(["-vf", vf])
        cmd.extend(build_encoder_args(cfg, sel))
        if audio_present:
            cmd.extend(
                [
                    "-c:a",
                    cfg.audio.codec,
                    "-b:a",
                    cfg.audio.bitrate,
                    "-ar",
                    str(cfg.audio.sample_rate),
                    "-ac",
                    str(cfg.audio.channels),
                ]
            )
        else:
            cmd.append("-an")
        cmd.extend(build_output_args(cfg, out_path))
        return cmd

    final_sel, elapsed = _run_with_cpu_fallback(
        _build, cfg, selection, duration, out_path, logger, description=f"Rendering {input_path.name}"
    )

    final_dur = get_media_duration(final_sel.ffprobe_path, out_path) or duration
    result = RenderResult(
        output_path=out_path,
        codec=final_sel.codec,
        is_gpu=final_sel.is_gpu,
        elapsed_sec=elapsed,
        file_size_bytes=out_path.stat().st_size if out_path.exists() else 0,
        duration_sec=final_dur,
    )
    _log_summary(result, logger)
    return result


def collect_input_videos(input_dir: Path) -> List[Path]:
    """Return sorted list of supported video files inside input_dir."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    clips = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTS]
    return sorted(clips, key=lambda p: p.name.lower())


def render_concat_directory(
    input_dir: Path,
    output_path: Optional[Path],
    cfg: RenderConfig,
    logger: logging.Logger,
) -> RenderResult:
    """Normalize and concatenate all video clips in input_dir into one output file."""
    clips = collect_input_videos(input_dir)
    if not clips:
        raise FileNotFoundError(
            f"No supported video files ({', '.join(sorted(SUPPORTED_VIDEO_EXTS))}) found in {input_dir}."
        )
    if len(clips) == 1:
        logger.info("Only one clip found in %s; rendering directly.", input_dir)
        return render_single_video(clips[0], output_path, cfg, logger)

    out_path = _resolve_output_path(cfg, output_path, default_stem=cfg.paths.default_output_name)
    selection = select_encoder(mode=cfg.encoding.mode, codec_family=cfg.encoding.codec_family, logger=logger)

    logger.info("Concatenating %d clips from %s -> %s", len(clips), input_dir, out_path)

    total_duration = 0.0
    durations: List[Optional[float]] = []
    audio_flags: List[bool] = []
    for clip in clips:
        d = get_media_duration(selection.ffprobe_path, clip)
        durations.append(d)
        if d is not None:
            total_duration += d
        audio_flags.append(has_audio_stream(selection.ffprobe_path, clip))

    expected_duration = total_duration if total_duration > 0 else None
    scale_filter = build_scale_filter(cfg)
    has_any_audio = any(audio_flags)

    # Use filter_complex concat so mixed resolutions, FPS, and missing audio streams work safely.
    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    for idx, has_aud in enumerate(audio_flags):
        filter_parts.append(
            f"[{idx}:v]{scale_filter},fps={cfg.video.fps},format={cfg.video.pixel_format}[v{idx}]"
        )
        if has_any_audio:
            if has_aud:
                filter_parts.append(
                    f"[{idx}:a]aresample={cfg.audio.sample_rate},aformat=sample_fmts=fltp:"
                    f"channel_layouts={'stereo' if cfg.audio.channels == 2 else 'mono'}[a{idx}]"
                )
            else:
                dur = durations[idx] if durations[idx] is not None else 1.0
                filter_parts.append(
                    f"anullsrc=channel_layout={'stereo' if cfg.audio.channels == 2 else 'mono'}:"
                    f"sample_rate={cfg.audio.sample_rate}:d={dur:.3f}[a{idx}]"
                )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    if has_any_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a=1[outv][outa]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a=0[outv]")

    if cfg.video.fade_in_sec > 0 or (cfg.video.fade_out_sec > 0 and expected_duration):
        post_filters = []
        if cfg.video.fade_in_sec > 0:
            post_filters.append(f"fade=t=in:st=0:d={cfg.video.fade_in_sec}")
        if cfg.video.fade_out_sec > 0 and expected_duration and expected_duration > cfg.video.fade_out_sec:
            st = max(0.0, expected_duration - cfg.video.fade_out_sec)
            post_filters.append(f"fade=t=out:st={st:.3f}:d={cfg.video.fade_out_sec}")
        filter_parts.append(f"[outv]{','.join(post_filters)}[finalv]")
        video_map = "[finalv]"
    else:
        video_map = "[outv]"

    filter_complex = ";".join(filter_parts)

    def _build(sel: EncoderSelection) -> List[str]:
        cmd = [sel.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        cmd.append("-y" if cfg.encoding.overwrite else "-n")
        for clip in clips:
            cmd.extend(["-i", str(clip)])
        cmd.extend(["-filter_complex", filter_complex, "-map", video_map])
        cmd.extend(build_encoder_args(cfg, sel))
        if has_any_audio:
            cmd.extend(
                [
                    "-map",
                    "[outa]",
                    "-c:a",
                    cfg.audio.codec,
                    "-b:a",
                    cfg.audio.bitrate,
                    "-ar",
                    str(cfg.audio.sample_rate),
                    "-ac",
                    str(cfg.audio.channels),
                ]
            )
        else:
            cmd.append("-an")
        cmd.extend(build_output_args(cfg, out_path))
        return cmd

    final_sel, elapsed = _run_with_cpu_fallback(
        _build, cfg, selection, expected_duration, out_path, logger, description=f"Concatenating {len(clips)} clips"
    )

    final_dur = get_media_duration(final_sel.ffprobe_path, out_path) or expected_duration
    result = RenderResult(
        output_path=out_path,
        codec=final_sel.codec,
        is_gpu=final_sel.is_gpu,
        elapsed_sec=elapsed,
        file_size_bytes=out_path.stat().st_size if out_path.exists() else 0,
        duration_sec=final_dur,
    )
    _log_summary(result, logger)
    return result


def render_demo_video(
    output_path: Optional[Path],
    cfg: RenderConfig,
    logger: logging.Logger,
    duration_sec: float = 5.0,
) -> RenderResult:
    """Generate a procedural test video (color bars + tone) to benchmark GPU/CPU encoding."""
    if duration_sec <= 0:
        raise ValueError(f"Demo duration must be > 0, got {duration_sec}.")

    out_path = _resolve_output_path(cfg, output_path, default_stem="demo_gpu_test")
    selection = select_encoder(mode=cfg.encoding.mode, codec_family=cfg.encoding.codec_family, logger=logger)

    logger.info(
        "Generating %.1fs demo video -> %s (%dx%d @ %s fps, %s, %s)",
        duration_sec,
        out_path.name,
        cfg.video.width,
        cfg.video.height,
        cfg.video.fps,
        cfg.video.bitrate,
        cfg.video.output_format.upper(),
    )

    # Smooth animated test source with audio tone so both video & audio paths are verified.
    w, h = cfg.video.width, cfg.video.height
    fps = cfg.video.fps
    video_src = f"testsrc2=size={w}x{h}:rate={fps}:duration={duration_sec}"
    audio_src = f"sine=frequency=440:sample_rate={cfg.audio.sample_rate}:duration={duration_sec}"

    vf = build_video_filters(cfg, duration_sec=duration_sec)

    def _build(sel: EncoderSelection) -> List[str]:
        cmd = [sel.ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        cmd.append("-y" if cfg.encoding.overwrite else "-n")
        cmd.extend(["-f", "lavfi", "-i", video_src])
        cmd.extend(["-f", "lavfi", "-i", audio_src])
        cmd.extend(["-vf", vf])
        cmd.extend(build_encoder_args(cfg, sel))
        cmd.extend(
            [
                "-c:a",
                cfg.audio.codec,
                "-b:a",
                cfg.audio.bitrate,
                "-ar",
                str(cfg.audio.sample_rate),
                "-ac",
                str(cfg.audio.channels),
                "-shortest",
            ]
        )
        cmd.extend(build_output_args(cfg, out_path))
        return cmd

    final_sel, elapsed = _run_with_cpu_fallback(
        _build, cfg, selection, duration_sec, out_path, logger, description="Rendering demo video"
    )

    final_dur = get_media_duration(final_sel.ffprobe_path, out_path) or duration_sec
    result = RenderResult(
        output_path=out_path,
        codec=final_sel.codec,
        is_gpu=final_sel.is_gpu,
        elapsed_sec=elapsed,
        file_size_bytes=out_path.stat().st_size if out_path.exists() else 0,
        duration_sec=final_dur,
    )
    _log_summary(result, logger)
    return result
