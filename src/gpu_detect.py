"""GPU, nvidia-smi, FFmpeg, and NVENC encoder detection with safe CPU fallback."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPUInfo:
    available: bool
    name: Optional[str] = None
    memory_total_mb: Optional[int] = None
    driver_version: Optional[str] = None
    raw_output: str = ""


@dataclass
class EncoderSelection:
    codec: str
    is_gpu: bool
    codec_family: str
    gpu_info: GPUInfo
    ffmpeg_path: str
    ffprobe_path: Optional[str]
    reason: str


def find_ffmpeg() -> str:
    """Return path to ffmpeg executable or raise FileNotFoundError."""
    path = shutil.which("ffmpeg")
    if not path:
        raise FileNotFoundError(
            "FFmpeg executable not found on PATH. Install FFmpeg "
            "(Windows: winget install Gyan.FFmpeg | Colab/Ubuntu: apt-get install -y ffmpeg)."
        )
    return path


def find_ffprobe() -> Optional[str]:
    """Return path to ffprobe executable if available."""
    return shutil.which("ffprobe")


def detect_nvidia_gpu(logger: Optional[logging.Logger] = None) -> GPUInfo:
    """Query nvidia-smi to detect an available NVIDIA GPU."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        if logger:
            logger.info("nvidia-smi not found on PATH; assuming no NVIDIA GPU.")
        return GPUInfo(available=False, raw_output="nvidia-smi not found")

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if logger:
            logger.warning("Failed to run nvidia-smi: %s", exc)
        return GPUInfo(available=False, raw_output=str(exc))

    output = (proc.stdout or "").strip()
    if proc.returncode != 0 or not output:
        err = (proc.stderr or output or "unknown error").strip()
        if logger:
            logger.info("nvidia-smi reported no usable GPU: %s", err)
        return GPUInfo(available=False, raw_output=err)

    first_line = output.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    name = parts[0] if len(parts) > 0 else "NVIDIA GPU"
    memory_mb: Optional[int] = None
    if len(parts) > 1:
        try:
            memory_mb = int(float(parts[1]))
        except ValueError:
            memory_mb = None
    driver = parts[2] if len(parts) > 2 else None

    if logger:
        mem_str = f"{memory_mb} MiB" if memory_mb is not None else "unknown VRAM"
        drv_str = f"driver {driver}" if driver else "unknown driver"
        logger.info("Detected GPU: %s (%s, %s)", name, mem_str, drv_str)

    return GPUInfo(
        available=True,
        name=name,
        memory_total_mb=memory_mb,
        driver_version=driver,
        raw_output=output,
    )


def ffmpeg_lists_encoder(ffmpeg_path: str, encoder_name: str) -> bool:
    """Check whether FFmpeg was compiled with the given encoder."""
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return encoder_name in (proc.stdout or "")
    except (OSError, subprocess.TimeoutExpired):
        return False


def test_nvenc_encoder(ffmpeg_path: str, encoder_name: str, logger: Optional[logging.Logger] = None) -> tuple[bool, str]:
    """Run a tiny synthetic encode to verify NVENC actually works at runtime."""
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        encoder_name,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)

    if proc.returncode == 0:
        return True, "NVENC runtime probe succeeded."

    detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
    if logger:
        logger.warning("NVENC runtime probe failed for %s: %s", encoder_name, detail)
    return False, detail


def select_encoder(
    mode: str = "auto",
    codec_family: str = "h264",
    logger: Optional[logging.Logger] = None,
) -> EncoderSelection:
    """Choose NVENC GPU encoder when supported, otherwise fall back to CPU."""
    ffmpeg_path = find_ffmpeg()
    ffprobe_path = find_ffprobe()
    gpu_info = detect_nvidia_gpu(logger=logger)

    nvenc_codec = "hevc_nvenc" if codec_family == "hevc" else "h264_nvenc"
    cpu_codec = "libx265" if codec_family == "hevc" else "libx264"

    if mode == "cpu":
        reason = "CPU encoding explicitly requested (--mode cpu)."
        if logger:
            logger.info("Selected encoder: %s (%s)", cpu_codec, reason)
        return EncoderSelection(cpu_codec, False, codec_family, gpu_info, ffmpeg_path, ffprobe_path, reason)

    if not gpu_info.available:
        if mode == "gpu":
            raise RuntimeError("GPU encoding requested (--mode gpu), but no NVIDIA GPU was detected.")
        reason = "No NVIDIA GPU detected; falling back to CPU encoding."
        if logger:
            logger.warning("Selected encoder: %s (%s)", cpu_codec, reason)
        return EncoderSelection(cpu_codec, False, codec_family, gpu_info, ffmpeg_path, ffprobe_path, reason)

    if not ffmpeg_lists_encoder(ffmpeg_path, nvenc_codec):
        if mode == "gpu":
            raise RuntimeError(f"GPU encoding requested, but FFmpeg does not include '{nvenc_codec}'.")
        reason = f"FFmpeg does not list '{nvenc_codec}'; falling back to CPU encoding."
        if logger:
            logger.warning("Selected encoder: %s (%s)", cpu_codec, reason)
        return EncoderSelection(cpu_codec, False, codec_family, gpu_info, ffmpeg_path, ffprobe_path, reason)

    ok, detail = test_nvenc_encoder(ffmpeg_path, nvenc_codec, logger=logger)
    if ok:
        reason = f"Using NVIDIA NVENC hardware encoding on {gpu_info.name}."
        if logger:
            logger.info("Selected encoder: %s (%s)", nvenc_codec, reason)
        return EncoderSelection(nvenc_codec, True, codec_family, gpu_info, ffmpeg_path, ffprobe_path, reason)

    if mode == "gpu":
        raise RuntimeError(f"GPU encoding requested, but NVENC probe failed for '{nvenc_codec}': {detail}")

    reason = f"NVENC probe failed ({detail}); falling back to CPU encoding."
    if logger:
        logger.warning("Selected encoder: %s (%s)", cpu_codec, reason)
    return EncoderSelection(cpu_codec, False, codec_family, gpu_info, ffmpeg_path, ffprobe_path, reason)
