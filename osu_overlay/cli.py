"""Command-line interface for generating osu! vinyl & spectrum overlays."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .audio import AUDIO_FILTER_PRESETS
from .beatmap import resolve_track_metadata
from .config import (
    OverlayConfig,
    default_output_path,
    discover_osu_songs_dir,
)
from .pipeline import render_overlay_video


def parse_trim_start(value: str) -> float | None:
    """Parse --trim-start accepting 'auto' or non-negative seconds."""
    cleaned = value.strip().lower()
    if cleaned == "auto":
        return None
    try:
        seconds = float(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected 'auto' or seconds, got: {value!r}") from exc
    if seconds < 0.0:
        raise argparse.ArgumentTypeError("--trim-start cannot be negative")
    return seconds


def parse_hex_color(value: str) -> tuple[int, int, int]:
    """Parse a #RRGGBB hex string into an (R, G, B) tuple."""
    cleaned = value.strip().lstrip("#")
    if len(cleaned) != 6:
        raise argparse.ArgumentTypeError(f"Expected #RRGGBB hex color, got: {value!r}")
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid hex color: {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="osu-overlay",
        description="Render a reusable vinyl intro, bass pulse, and audio spectrum overlay on osu! danser videos.",
    )
    parser.add_argument("video", type=Path, help="Path to the danser exported .mp4 video.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .mp4 path (default: <video_dir>/edited/<name>_overlay.mp4).",
    )
    parser.add_argument("--title", type=str, default=None, help="Override song title.")
    parser.add_argument("--artist", type=str, default=None, help="Override song artist.")
    parser.add_argument("--cover", type=Path, default=None, help="Override album cover image path.")
    parser.add_argument("--beatmap", type=Path, default=None, help="Explicit beatmap folder containing .osu and cover.")
    parser.add_argument(
        "--songs-dir",
        type=Path,
        default=None,
        help="osu! Songs directory (auto-read from danser settings by default).",
    )
    parser.add_argument(
        "--side",
        choices=("right", "left"),
        default="right",
        help="Edge where the vinyl docks after the intro (default: right).",
    )
    parser.add_argument(
        "--intro",
        type=float,
        default=4.0,
        help="Seconds to keep the vinyl centered before sliding aside (default: 4.0).",
    )
    parser.add_argument(
        "--transition",
        type=float,
        default=1.15,
        help="Slide transition duration in seconds (default: 1.15).",
    )
    parser.add_argument("--bars", type=int, default=68, help="Number of spectrum bars (default: 68).")
    parser.add_argument(
        "--pulse",
        type=float,
        default=1.0,
        help="Music-reactive bass pulse strength; 0 disables pulses (default: 1.0).",
    )
    parser.add_argument("--rpm", type=float, default=28.0, help="Vinyl spin speed in RPM (default: 28.0).")
    parser.add_argument("--color", type=parse_hex_color, default=None, help="Custom accent color (#RRGGBB).")
    parser.add_argument(
        "--trim-start",
        type=parse_trim_start,
        default=None,
        help="Cut silent danser lead-in: 'auto' (default) or fixed seconds like 3.0 (0 disables).",
    )
    parser.add_argument(
        "--clean-audio",
        action="store_true",
        help="Analyze the beatmap's original audio (without hitsounds) when available.",
    )
    presets_list = ", ".join(AUDIO_FILTER_PRESETS)
    parser.add_argument(
        "--audio-filter",
        type=str,
        default=None,
        help=f"Apply an aesthetic audio filter preset ({presets_list}) or custom FFmpeg -af graph.",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Keep spectrum/pulses synced to the song, but export the final video without audio.",
    )
    parser.add_argument(
        "--fade-in",
        type=float,
        default=0.8,
        help="Fade-in duration in seconds at start of video/audio; 0 disables (default: 0.8).",
    )
    parser.add_argument(
        "--fade-out",
        type=float,
        default=1.2,
        help="Fade-out duration in seconds at end of video/audio; 0 disables (default: 1.2).",
    )
    parser.add_argument(
        "--results",
        choices=("keep", "cut"),
        default="keep",
        help="Results screen handling: 'keep' fades overlay out before results; 'cut' fades video out before results and removes it (default: keep).",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Explicit .osr replay file for the Z/X piano key roll (auto-discovered by default).",
    )
    parser.add_argument(
        "--replay-offset",
        type=float,
        default=None,
        help="Manual song start offset in seconds for syncing the .osr replay.",
    )
    parser.add_argument(
        "--replays-dir",
        type=Path,
        default=None,
        help="osu! replays directory (auto-read from danser settings by default).",
    )
    parser.add_argument(
        "--no-piano",
        action="store_true",
        help="Disable the Z/X piano key roll widget.",
    )
    parser.add_argument(
        "--no-map-stats",
        action="store_true",
        help="Disable beatmap stats (BPM, ★, AR/CS/OD) in the intro and compact gameplay badge.",
    )
    parser.add_argument(
        "--lyrics",
        nargs="?",
        const="auto",
        default=None,
        metavar="PATH_OR_AUTO",
        help="Enable minimalist dynamic lyrics above the bars (auto-fetches from LRCLIB, or pass a .lrc/.srt path).",
    )
    parser.add_argument(
        "--lyrics-offset",
        type=float,
        default=0.0,
        help="Fine-tune lyrics timing in seconds (positive delays, negative advances; default: 0.0).",
    )
    parser.add_argument(
        "--preview",
        type=float,
        default=None,
        help="Render only the first N seconds for quick visual preview.",
    )
    parser.add_argument("--crf", type=int, default=18, help="libx264 CRF quality (lower=better, default: 18).")
    parser.add_argument("--preset", type=str, default="medium", help="libx264 speed preset (default: medium).")
    parser.add_argument("--encoder", type=str, default="libx264", help="FFmpeg video encoder (default: libx264).")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        print(f"Error: video file not found: {video_path}", file=sys.stderr)
        return 2

    songs_dir = args.songs_dir.expanduser() if args.songs_dir else discover_osu_songs_dir()
    beatmap_dir = args.beatmap.expanduser() if args.beatmap else None
    cover_override = args.cover.expanduser() if args.cover else None

    metadata = resolve_track_metadata(
        video_path=video_path,
        songs_dir=songs_dir,
        beatmap_dir=beatmap_dir,
        title_override=args.title,
        artist_override=args.artist,
        cover_override=cover_override,
    )

    config = OverlayConfig(
        dock_side=args.side,
        intro_duration=args.intro,
        transition_duration=args.transition,
        bar_count=max(8, args.bars),
        pulse_strength=max(0.0, args.pulse),
        vinyl_rpm=args.rpm,
        preview_seconds=args.preview,
        crf=args.crf,
        preset=args.preset,
        encoder=args.encoder,
        accent_color=args.color,
        use_clean_audio=args.clean_audio,
        trim_start=args.trim_start,
        auto_trim=(args.trim_start is None),
        mute_audio=args.mute,
        audio_filter=args.audio_filter,
        fade_in=max(0.0, args.fade_in),
        fade_out=max(0.0, args.fade_out),
        results_mode=args.results,
        show_piano_keys=not args.no_piano,
        show_map_stats=not args.no_map_stats,
        replay_path=args.replay.expanduser() if args.replay else None,
        replay_offset=args.replay_offset,
        replays_dir=args.replays_dir.expanduser() if args.replays_dir else None,
        lyrics_source=args.lyrics,
        lyrics_offset=args.lyrics_offset,
    )

    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else default_output_path(video_path, preview_seconds=args.preview)
    )

    render_overlay_video(
        video_path=video_path,
        output_path=output_path,
        metadata=metadata,
        config=config,
        verbose=not args.quiet,
    )
    return 0
