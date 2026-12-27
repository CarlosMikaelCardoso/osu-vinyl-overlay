"""FFprobe video inspection and FFmpeg streaming overlay compositing pipeline."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .audio import (
    align_clean_audio,
    analyze_audio_frames,
    detect_audio_start_seconds,
    extract_mono_pcm,
    resolve_audio_filter,
)
from .beatmap import enrich_metadata_stats
from .config import (
    OverlayConfig,
    TrackMetadata,
    VideoInfo,
    discover_osu_replays_dir,
    discover_results_screen_seconds,
)
from .lyrics import load_synced_lyrics
from .renderer import OverlayRenderer
from .replay import (
    estimate_song_offset_seconds,
    find_matching_replay,
    load_synced_key_track,
    parse_osr_header,
)


def probe_video(video_path: Path) -> VideoInfo:
    """Inspect resolution, framerate, duration, and audio presence with ffprobe."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {result.stderr.strip()}")

    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {video_path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "60/1")
    duration = float(payload.get("format", {}).get("duration") or 0.0)
    if duration <= 0.0:
        raise RuntimeError(f"Could not determine duration for {video_path}")

    return VideoInfo(
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        fps=fps,
        duration=duration,
        has_audio=has_audio,
    )


def _parse_fps(raw_rate: str) -> float:
    try:
        value = float(Fraction(raw_rate))
        return value if value > 0.0 else 60.0
    except (ValueError, ZeroDivisionError):
        return 60.0


def render_overlay_video(
    video_path: Path,
    output_path: Path,
    metadata: TrackMetadata,
    config: OverlayConfig,
    *,
    verbose: bool = True,
) -> Path:
    """Analyze audio, render pycairo overlay frames, and composite onto the video."""
    info = probe_video(video_path)
    trim_start = _resolve_trim_start(video_path, info, config)
    remaining_duration = max(0.5, info.duration - trim_start)
    effective_duration = (
        min(remaining_duration, config.preview_seconds) if config.preview_seconds else remaining_duration
    )

    results_start_rel = _resolve_results_start_rel(video_path, info, trim_start, effective_duration)
    overlay_fade_end: float | None = None
    cut_end = False
    if results_start_rel is not None and results_start_rel > 2.0:
        if config.results_mode == "cut" and results_start_rel < effective_duration:
            effective_duration = results_start_rel
            cut_end = True
        elif config.results_mode == "keep" and results_start_rel < effective_duration:
            overlay_fade_end = results_start_rel

    total_frames = max(1, int(round(effective_duration * info.fps)))

    if verbose:
        trim_label = f", trim_start={trim_start:.2f}s" if trim_start > 0.0 else ""
        results_label = ""
        if results_start_rel is not None:
            action = "cut" if cut_end else "overlay fade-out"
            results_label = f", results={action}@{results_start_rel:.2f}s"
        _log(
            f"Input: {video_path.name} ({info.width}x{info.height} @ {info.fps:.2f}fps, "
            f"{effective_duration:.1f}s / {total_frames} frames{trim_label}{results_label})"
        )
        cover_label = metadata.cover_path.name if metadata.cover_path else "fallback gradient"
        audio_mode = "muted" if config.mute_audio else (config.audio_filter or "original")
        _log(f"Track: {metadata.artist} - {metadata.title} | Cover: {cover_label} | Audio: {audio_mode}")

    t0 = time.monotonic()
    video_pcm = extract_mono_pcm(video_path, start_time=trim_start, duration=effective_duration)
    pcm = _prepare_analysis_pcm(
        video_pcm,
        metadata,
        config,
        duration=effective_duration,
        verbose=verbose,
    )
    features = analyze_audio_frames(
        pcm,
        fps=info.fps,
        total_frames=total_frames,
        bar_count=config.bar_count,
    )
    if verbose:
        _log(f"Audio analyzed in {time.monotonic() - t0:.2f}s (bars={config.bar_count}, pulse={config.pulse_strength:.2f})")

    replays_dir = config.replays_dir or discover_osu_replays_dir()
    matched_replay = config.replay_path or find_matching_replay(video_path, replays_dir)
    replay_header = parse_osr_header(matched_replay) if matched_replay is not None else None
    enriched_metadata = enrich_metadata_stats(
        metadata,
        beatmap_md5=replay_header.beatmap_md5 if replay_header else None,
        mods=replay_header.mods if replay_header else (),
        speed_multiplier=replay_header.speed_multiplier if replay_header else 1.0,
    )
    if verbose and enriched_metadata.stats is not None:
        st = enriched_metadata.stats
        bits = [b for b in (st.difficulty, f"★{st.stars:.2f}" if st.stars else None, st.format_bpm()) if b]
        if bits:
            _log(f"Map stats: {' | '.join(bits)}")

    key_track = None
    if config.show_piano_keys:
        key_track = load_synced_key_track(
            video_path,
            video_pcm,
            clean_audio_path=enriched_metadata.clean_audio_path,
            replays_dir=replays_dir,
            replay_override=matched_replay,
            replay_offset_override=config.replay_offset,
        )
        if verbose and key_track is not None:
            rname = key_track.replay_path.name if key_track.replay_path else "custom"
            _log(
                f"Piano Z/X loaded: {rname} "
                f"(sync={key_track.song_start_seconds:.2f}s, speed={key_track.speed_multiplier:.2f}x, "
                f"Z={len(key_track.z_intervals)}, X={len(key_track.x_intervals)})"
            )
        elif verbose:
            _log("Piano Z/X: no matching .osr replay found (pass --replay to enable)")

    lyric_track = None
    if config.lyrics_source:
        if key_track is not None:
            song_start = key_track.song_start_seconds
            speed_mult = key_track.speed_multiplier
        else:
            speed_mult = replay_header.speed_multiplier if replay_header else 1.0
            song_start = (
                config.replay_offset
                if config.replay_offset is not None
                else estimate_song_offset_seconds(
                    video_pcm,
                    enriched_metadata.clean_audio_path,
                    speed_multiplier=speed_mult,
                )
            )

        lyric_track = load_synced_lyrics(
            config.lyrics_source,
            enriched_metadata,
            song_start_seconds=song_start,
            speed_multiplier=speed_mult,
            lyrics_offset=config.lyrics_offset,
        )
        if verbose and lyric_track is not None:
            _log(
                f"Lyrics loaded: {lyric_track.source_label} "
                f"({len(lyric_track.lines)} lines, sync={song_start:.2f}s)"
            )
        elif verbose:
            _log("Lyrics: no synced lyrics found (continuing without lyrics)")

    renderer = OverlayRenderer(
        width=info.width,
        height=info.height,
        metadata=enriched_metadata,
        config=config,
        fps=info.fps,
        key_track=key_track,
        lyric_track=lyric_track,
        overlay_fade_end=overlay_fade_end,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    trim_duration = config.preview_seconds is not None or cut_end
    cmd = _build_ffmpeg_command(
        video_path,
        temp_output,
        info,
        config,
        trim_start,
        effective_duration,
        limit_duration=trim_duration,
    )

    render_start = time.monotonic()
    stderr_text = ""
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            assert proc.stdin is not None
            try:
                _stream_frames(proc.stdin, renderer, features.bars, features.pulse, info.fps, verbose=verbose)
            except BrokenPipeError:
                pass
            finally:
                proc.stdin.close()

            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            return_code = proc.wait()

        if return_code != 0:
            raise RuntimeError(f"FFmpeg encoding failed (exit {return_code}): {stderr_text}")

        temp_output.replace(output_path)
    except Exception:
        temp_output.unlink(missing_ok=True)
        raise

    if verbose:
        elapsed = time.monotonic() - render_start
        speed = total_frames / max(1e-3, elapsed)
        _log(f"Done in {elapsed:.1f}s ({speed:.1f} fps) -> {output_path}")

    return output_path


def detect_results_screen_start(video_path: Path, info: VideoInfo) -> float | None:
    """Detect the timestamp (seconds) where danser's ranking/results screen appears."""
    configured_tail = discover_results_screen_seconds()
    if configured_tail <= 0.0 or info.duration <= configured_tail + 3.0:
        return None

    scan_window = min(info.duration, configured_tail + 4.0)
    scan_start = max(0.0, info.duration - scan_window)
    scan_fps = 5.0
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{scan_start:.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={scan_fps},scale=160:90",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0 or not result.stdout:
        return None

    frame_bytes = 160 * 90
    count = len(result.stdout) // frame_bytes
    if count < 4:
        return None

    frames = np.frombuffer(result.stdout[: count * frame_bytes], dtype=np.uint8).reshape(count, 90, 160).astype(
        np.float32
    )
    diffs = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2))

    # Restrict peak search around the configured danser ResultsScreenTime window.
    expected = info.duration - configured_tail
    lo_idx = max(0, int(round((expected - 2.5 - scan_start) * scan_fps)) - 1)
    hi_idx = min(len(diffs), int(round((expected + 2.5 - scan_start) * scan_fps)) + 1)
    if hi_idx <= lo_idx:
        return None

    local_peak = lo_idx + int(np.argmax(diffs[lo_idx:hi_idx]))
    if float(diffs[local_peak]) < 10.0:
        return None

    return round(scan_start + (local_peak + 1) / scan_fps, 3)


def _resolve_results_start_rel(
    video_path: Path,
    info: VideoInfo,
    trim_start: float,
    effective_duration: float,
) -> float | None:
    clip_end_abs = trim_start + effective_duration
    if clip_end_abs < info.duration - 10.0:
        return None
    detected_abs = detect_results_screen_start(video_path, info)
    if detected_abs is None:
        return None
    rel = detected_abs - trim_start
    return rel if 0.5 < rel < effective_duration else None


def _resolve_trim_start(video_path: Path, info: VideoInfo, config: OverlayConfig) -> float:
    max_safe_trim = max(0.0, info.duration - 1.0)
    if config.trim_start is not None:
        return min(max_safe_trim, max(0.0, config.trim_start))
    if not config.auto_trim or not info.has_audio:
        return 0.0
    detected = detect_audio_start_seconds(video_path, lead_in=config.trim_lead_in)
    return min(max_safe_trim, max(0.0, detected))


def _prepare_analysis_pcm(
    video_pcm,
    metadata: TrackMetadata,
    config: OverlayConfig,
    *,
    duration: float,
    verbose: bool,
):
    if not config.use_clean_audio or metadata.clean_audio_path is None:
        return video_pcm

    if verbose:
        _log(f"Using clean beatmap audio for spectrum: {metadata.clean_audio_path.name}")
    clean_pcm = extract_mono_pcm(metadata.clean_audio_path, duration=duration + 10.0)
    return align_clean_audio(video_pcm, clean_pcm)


def _stream_frames(
    pipe,
    renderer: OverlayRenderer,
    bars,
    pulse,
    fps: float,
    *,
    verbose: bool,
) -> None:
    total = len(pulse)
    last_report = time.monotonic()
    start_time = last_report

    for frame_idx in range(total):
        timestamp = frame_idx / fps
        frame_bytes = renderer.render_frame(timestamp, bars[frame_idx], float(pulse[frame_idx]))
        pipe.write(frame_bytes)

        now = time.monotonic()
        if verbose and (now - last_report >= 1.5 or frame_idx + 1 == total):
            pct = 100.0 * (frame_idx + 1) / total
            rate = (frame_idx + 1) / max(1e-3, now - start_time)
            eta = (total - frame_idx - 1) / max(1e-3, rate)
            _log(f"Rendering: {frame_idx + 1}/{total} ({pct:5.1f}%) | {rate:5.1f} fps | ETA {eta:4.1f}s")
            last_report = now


def _build_video_filter_graph(config: OverlayConfig, effective_duration: float) -> str:
    chain = ["[0:v][1:v]overlay=shortest=1:format=auto:alpha=premultiplied"]
    fade_in = min(max(0.0, config.fade_in), effective_duration * 0.45)
    fade_out = min(max(0.0, config.fade_out), effective_duration * 0.45)

    if fade_in > 0.01:
        chain.append(f"fade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0.01:
        fade_out_start = max(0.0, effective_duration - fade_out)
        chain.append(f"fade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}")

    return ",".join(chain) + "[outv]"


def _build_audio_filter_graph(config: OverlayConfig, effective_duration: float) -> str | None:
    filters: list[str] = []
    custom_filter = resolve_audio_filter(config.audio_filter)
    if custom_filter is not None:
        filters.append(custom_filter)

    fade_in = min(max(0.0, config.fade_in), effective_duration * 0.45)
    fade_out = min(max(0.0, config.fade_out), effective_duration * 0.45)
    if fade_in > 0.01:
        filters.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0.01:
        fade_out_start = max(0.0, effective_duration - fade_out)
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}")

    return ",".join(filters) if filters else None


def _build_ffmpeg_command(
    video_path: Path,
    output_path: Path,
    info: VideoInfo,
    config: OverlayConfig,
    trim_start: float,
    effective_duration: float,
    *,
    limit_duration: bool = False,
) -> list[str]:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if trim_start > 0.0:
        cmd.extend(["-ss", f"{trim_start:.3f}"])
    if limit_duration or config.preview_seconds is not None:
        cmd.extend(["-t", f"{effective_duration:.3f}"])
    cmd.extend(["-i", str(video_path)])

    video_graph = _build_video_filter_graph(config, effective_duration)
    cmd.extend(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            f"{info.width}x{info.height}",
            "-r",
            f"{info.fps:.6f}",
            "-i",
            "pipe:0",
            "-filter_complex",
            video_graph,
            "-map",
            "[outv]",
        ]
    )

    audio_filter = _build_audio_filter_graph(config, effective_duration)
    if not info.has_audio or config.mute_audio:
        cmd.append("-an")
    elif audio_filter is not None:
        cmd.extend(["-map", "0:a?", "-af", audio_filter, "-c:a", "aac", "-b:a", "192k"])
    elif trim_start > 0.0:
        cmd.extend(["-map", "0:a?", "-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.extend(["-map", "0:a?", "-c:a", "copy"])

    cmd.extend(["-c:v", config.encoder])
    if config.encoder == "libx264":
        cmd.extend(["-preset", config.preset, "-crf", str(config.crf), "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-pix_fmt", "yuv420p"])

    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


def _log(message: str) -> None:
    print(f"[osu-overlay] {message}", file=sys.stderr, flush=True)
