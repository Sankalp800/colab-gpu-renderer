"""YAML configuration loader with dataclass validation and CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


VALID_FORMATS = {"mp4", "mov", "mkv"}
VALID_SCALE_MODES = {"pad", "crop", "stretch"}
VALID_ENCODING_MODES = {"auto", "gpu", "cpu"}
VALID_CODEC_FAMILIES = {"h264", "hevc"}
VALID_RATE_CONTROLS = {"vbr", "cq"}


@dataclass
class VideoSettings:
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    bitrate: str = "8M"
    maxrate: str = "12M"
    bufsize: str = "16M"
    output_format: str = "mp4"
    pixel_format: str = "yuv420p"
    scale_mode: str = "pad"
    pad_color: str = "black"
    fade_in_sec: float = 0.0
    fade_out_sec: float = 0.0


@dataclass
class AudioSettings:
    codec: str = "aac"
    bitrate: str = "192k"
    sample_rate: int = 48000
    channels: int = 2


@dataclass
class EncodingSettings:
    mode: str = "auto"
    codec_family: str = "h264"
    nvenc_preset: str = "p4"
    cpu_preset: str = "medium"
    rate_control: str = "vbr"
    cq: int = 23
    faststart: bool = True
    overwrite: bool = True


@dataclass
class PathSettings:
    input_dir: str = "input"
    output_dir: str = "output"
    logs_dir: str = "logs"
    default_output_name: str = "rendered_output"


@dataclass
class LoggingSettings:
    level: str = "INFO"
    log_to_file: bool = True


@dataclass
class RenderConfig:
    video: VideoSettings = field(default_factory=VideoSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    encoding: EncodingSettings = field(default_factory=EncodingSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)

    def validate(self) -> None:
        if self.video.width <= 0 or self.video.height <= 0:
            raise ValueError(f"Resolution must be positive, got {self.video.width}x{self.video.height}.")
        if self.video.width % 2 != 0 or self.video.height % 2 != 0:
            raise ValueError(
                f"Resolution must use even dimensions for {self.video.pixel_format}, "
                f"got {self.video.width}x{self.video.height}."
            )
        if self.video.fps <= 0:
            raise ValueError(f"FPS must be > 0, got {self.video.fps}.")
        fmt = self.video.output_format.lower().lstrip(".")
        if fmt not in VALID_FORMATS:
            raise ValueError(f"Unsupported output_format '{fmt}'. Choose from {sorted(VALID_FORMATS)}.")
        self.video.output_format = fmt
        if self.video.scale_mode not in VALID_SCALE_MODES:
            raise ValueError(f"Unsupported scale_mode '{self.video.scale_mode}'. Choose from {sorted(VALID_SCALE_MODES)}.")
        if self.encoding.mode not in VALID_ENCODING_MODES:
            raise ValueError(f"Unsupported encoding.mode '{self.encoding.mode}'. Choose from {sorted(VALID_ENCODING_MODES)}.")
        if self.encoding.codec_family not in VALID_CODEC_FAMILIES:
            raise ValueError(
                f"Unsupported encoding.codec_family '{self.encoding.codec_family}'. "
                f"Choose from {sorted(VALID_CODEC_FAMILIES)}."
            )
        if self.encoding.rate_control not in VALID_RATE_CONTROLS:
            raise ValueError(
                f"Unsupported encoding.rate_control '{self.encoding.rate_control}'. "
                f"Choose from {sorted(VALID_RATE_CONTROLS)}."
            )


def _merge_section(dc_obj: Any, data: Optional[Dict[str, Any]]) -> None:
    if not data:
        return
    for key, value in data.items():
        if hasattr(dc_obj, key) and value is not None:
            setattr(dc_obj, key, value)


def load_config(config_path: Optional[Path] = None, overrides: Optional[Dict[str, Any]] = None) -> RenderConfig:
    """Load config from YAML and apply optional flat CLI overrides."""
    cfg = RenderConfig()

    if config_path is not None:
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Configuration file must be a YAML mapping: {config_path}")
        _merge_section(cfg.video, raw.get("video"))
        _merge_section(cfg.audio, raw.get("audio"))
        _merge_section(cfg.encoding, raw.get("encoding"))
        _merge_section(cfg.paths, raw.get("paths"))
        _merge_section(cfg.logging, raw.get("logging"))

    if overrides:
        mapping = {
            "width": (cfg.video, "width"),
            "height": (cfg.video, "height"),
            "fps": (cfg.video, "fps"),
            "bitrate": (cfg.video, "bitrate"),
            "maxrate": (cfg.video, "maxrate"),
            "bufsize": (cfg.video, "bufsize"),
            "output_format": (cfg.video, "output_format"),
            "scale_mode": (cfg.video, "scale_mode"),
            "fade_in_sec": (cfg.video, "fade_in_sec"),
            "fade_out_sec": (cfg.video, "fade_out_sec"),
            "mode": (cfg.encoding, "mode"),
            "codec_family": (cfg.encoding, "codec_family"),
            "nvenc_preset": (cfg.encoding, "nvenc_preset"),
            "cpu_preset": (cfg.encoding, "cpu_preset"),
            "rate_control": (cfg.encoding, "rate_control"),
            "cq": (cfg.encoding, "cq"),
            "overwrite": (cfg.encoding, "overwrite"),
            "log_level": (cfg.logging, "level"),
        }
        for key, value in overrides.items():
            if value is not None and key in mapping:
                target, attr = mapping[key]
                setattr(target, attr, value)

    cfg.validate()
    return cfg
