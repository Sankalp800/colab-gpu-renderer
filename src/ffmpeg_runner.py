"""FFmpeg execution engine with progress bar, error capture, and ffprobe helpers."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm


@dataclass
class RenderResult:
    output_path: Path
    codec: str
    is_gpu: bool
    elapsed_sec: float
    file_size_bytes: int
    duration_sec: Optional[float]


def probe_media_info(ffprobe_path: Optional[str], media_path: Path) -> Dict:
    """Return parsed ffprobe JSON metadata for a media file."""
    if not ffprobe_path or not media_path.exists():
        return {}
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode == 0 and proc.stdout:
            return json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    return {}


def get_media_duration(ffprobe_path: Optional[str], media_path: Path) -> Optional[float]:
    """Return duration in seconds via ffprobe, or None if unavailable."""
    info = probe_media_info(ffprobe_path, media_path)
    raw_duration = (info.get("format") or {}).get("duration")
    if raw_duration is None:
        return None
    try:
        return float(raw_duration)
    except (TypeError, ValueError):
        return None


def has_audio_stream(ffprobe_path: Optional[str], media_path: Path) -> bool:
    """Return True if the media file contains at least one audio stream."""
    info = probe_media_info(ffprobe_path, media_path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def run_ffmpeg_with_progress(
    cmd: List[str],
    expected_duration_sec: Optional[float],
    logger: logging.Logger,
    description: str = "Rendering",
) -> float:
    """Run an FFmpeg command using -progress pipe:1 and display a tqdm bar.

    Returns elapsed wall-clock time in seconds. Raises RuntimeError on failure.
    """
    full_cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    logger.debug("FFmpeg command: %s", " ".join(full_cmd))

    start = time.perf_counter()
    stderr_lines: List[str] = []

    use_known_total = expected_duration_sec is not None and expected_duration_sec > 0
    total_sec = round(expected_duration_sec, 2) if use_known_total else None

    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    import threading

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            stripped = line.rstrip()
            if stripped:
                stderr_lines.append(stripped)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    last_sec = 0.0
    try:
        with tqdm(
            total=total_sec,
            unit="s",
            desc=description,
            dynamic_ncols=True,
            bar_format="{l_bar}{bar}| {n:.1f}/{total:.1f}s [{elapsed}<{remaining}, {rate_fmt}]"
            if use_known_total
            else "{desc}: {n:.1f}s rendered [{elapsed}]",
        ) as pbar:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    if key in ("out_time_us", "out_time_ms"):
                        try:
                            cur_sec = int(value) / 1_000_000.0
                        except ValueError:
                            continue
                        if cur_sec > last_sec:
                            delta = cur_sec - last_sec
                            if total_sec is not None and last_sec + delta > total_sec:
                                delta = max(0.0, total_sec - last_sec)
                            if delta > 0:
                                pbar.update(delta)
                                last_sec += delta
                    elif key == "progress" and value == "end":
                        if total_sec is not None and last_sec < total_sec:
                            pbar.update(total_sec - last_sec)
                        break

        return_code = proc.wait()
        stderr_thread.join(timeout=5)
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        logger.warning("Render interrupted by user.")
        raise

    elapsed = time.perf_counter() - start
    if return_code != 0:
        tail = "\n".join(stderr_lines[-20:])
        logger.error("FFmpeg exited with code %d.\n%s", return_code, tail)
        raise RuntimeError(f"FFmpeg failed (exit code {return_code}):\n{tail}")

    return elapsed
