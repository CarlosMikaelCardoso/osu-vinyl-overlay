"""Configuration models and danser environment discovery."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

DockSide = Literal["right", "left"]
ResultsMode = Literal["keep", "cut"]

DEFAULT_DANSER_DIR = Path.home() / "Aplicativos" / "danser-0.11.0-linux"


@dataclass(frozen=True)
class VideoInfo:
    """Video stream metadata obtained from ffprobe."""

    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool = True

    @property
    def total_frames(self) -> int:
        return max(1, int(round(self.duration * self.fps)))


@dataclass(frozen=True)
class BeatmapStats:
    """Beatmap difficulty details shown in the intro and compact gameplay badge."""

    difficulty: str = ""
    mapper: str = ""
    stars: float | None = None
    bpm_min: float | None = None
    bpm_max: float | None = None
    ar: float | None = None
    cs: float | None = None
    od: float | None = None
    hp: float | None = None
    mods: tuple[str, ...] = ()

    def format_bpm(self, speed_multiplier: float = 1.0) -> str | None:
        if self.bpm_max is None or self.bpm_max <= 0.0:
            return None
        hi = round(self.bpm_max * speed_multiplier)
        lo = round((self.bpm_min or self.bpm_max) * speed_multiplier)
        if lo <= 0 or abs(hi - lo) <= 1:
            return f"{hi} BPM"
        return f"{lo}-{hi} BPM"


@dataclass(frozen=True)
class TrackMetadata:
    """Resolved song metadata used to render the vinyl overlay."""

    title: str
    artist: str
    cover_path: Path | None = None
    beatmap_dir: Path | None = None
    clean_audio_path: Path | None = None
    stats: BeatmapStats | None = None


@dataclass(frozen=True)
class OverlayConfig:
    """User-configurable parameters controlling layout, motion, and encoding."""

    dock_side: DockSide = "right"
    intro_duration: float = 4.0
    transition_duration: float = 1.15
    bar_count: int = 68
    pulse_strength: float = 1.0
    vinyl_rpm: float = 28.0
    preview_seconds: float | None = None
    crf: int = 18
    preset: str = "medium"
    encoder: str = "libx264"
    accent_color: tuple[int, int, int] | None = None
    use_clean_audio: bool = False
    trim_start: float | None = None
    auto_trim: bool = True
    trim_lead_in: float = 0.15
    mute_audio: bool = False
    audio_filter: str | None = None
    fade_in: float = 0.8
    fade_out: float = 1.2
    results_mode: ResultsMode = "keep"
    show_piano_keys: bool = True
    show_map_stats: bool = True
    replay_path: Path | None = None
    replay_offset: float | None = None
    replays_dir: Path | None = None
    lyrics_source: str | None = None
    lyrics_offset: float = 0.0


def _discover_danser_general_dir(key: str, danser_dir: Path = DEFAULT_DANSER_DIR) -> Path | None:
    """Read a directory path from danser's settings/default.json General section."""
    settings_path = danser_dir / "settings" / "default.json"
    if not settings_path.is_file():
        return None

    try:
        with settings_path.open("r", encoding="utf-8") as handle:
            settings = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None

    raw_dir = settings.get("General", {}).get(key)
    if not isinstance(raw_dir, str) or not raw_dir.strip():
        return None

    resolved = Path(raw_dir).expanduser()
    return resolved if resolved.is_dir() else None


def discover_osu_songs_dir(danser_dir: Path = DEFAULT_DANSER_DIR) -> Path | None:
    """Read OsuSongsDir from danser's default.json if available."""
    return _discover_danser_general_dir("OsuSongsDir", danser_dir)


def discover_osu_replays_dir(danser_dir: Path = DEFAULT_DANSER_DIR) -> Path | None:
    """Read OsuReplaysDir from danser's default.json if available."""
    return _discover_danser_general_dir("OsuReplaysDir", danser_dir)


def discover_results_screen_seconds(danser_dir: Path = DEFAULT_DANSER_DIR) -> float:
    """Estimate danser's trailing results-screen duration (seconds) from default.json."""
    settings_path = danser_dir / "settings" / "default.json"
    if not settings_path.is_file():
        return 6.0

    try:
        with settings_path.open("r", encoding="utf-8") as handle:
            settings = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return 6.0

    gameplay = settings.get("Gameplay", {})
    if not gameplay.get("ShowResultsScreen", True):
        return 0.0

    raw_time = gameplay.get("ResultsScreenTime", 5.0)
    try:
        screen_time = max(0.0, float(raw_time))
    except (TypeError, ValueError):
        screen_time = 5.0
    # danser adds ~1.0s transition/outro around ResultsScreenTime.
    return screen_time + 1.0 if screen_time > 0.0 else 0.0


def default_output_path(video_path: Path, preview_seconds: float | None = None) -> Path:
    """Return the default output path inside the sibling edited/ folder."""
    edited_dir = video_path.parent / "edited"
    suffix = f"_preview_{int(preview_seconds)}s" if preview_seconds else "_overlay"
    return edited_dir / f"{video_path.stem}{suffix}.mp4"
