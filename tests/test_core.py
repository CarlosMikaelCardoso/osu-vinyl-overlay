"""Unit tests for beatmap discovery, audio analysis, layout math, and rendering."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from osu_overlay.audio import (
    AUDIO_FILTER_PRESETS,
    align_clean_audio,
    analyze_audio_frames,
    find_audio_onset_seconds,
    resolve_audio_filter,
)
from osu_overlay.cli import build_parser, parse_trim_start
from osu_overlay.beatmap import (
    find_matching_beatmap_dir,
    parse_osu_file,
    split_artist_title,
)
from osu_overlay.config import BeatmapStats, OverlayConfig, TrackMetadata, VideoInfo
from osu_overlay.lyrics import LyricLine, LyricTrack, load_synced_lyrics, parse_lrc, parse_srt
from osu_overlay.pipeline import _build_ffmpeg_command
from osu_overlay.renderer import OverlayRenderer, compute_frame_layout
from osu_overlay.replay import KeyPressTrack, format_mods, parse_osr_key_intervals


class BeatmapTests(unittest.TestCase):
    def test_split_artist_title_strips_beatmap_prefix(self) -> None:
        artist, title = split_artist_title("BeatMap - xi - FREEDOM DiVE")
        self.assertEqual(artist, "xi")
        self.assertEqual(title, "FREEDOM DiVE")

    def test_parse_osu_file_extracts_metadata_and_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "309867 Pierce The Veil - The First Punch"
            folder.mkdir()
            (folder / "bg.jpg").write_bytes(b"fake-jpg")
            (folder / "track.mp3").write_bytes(b"fake-mp3")
            osu_file = folder / "map.osu"
            osu_file.write_text(
                "[General]\nAudioFilename: track.mp3\n\n"
                "[Metadata]\nTitle:The First Punch\nArtist:Pierce The Veil\nCreator:Milan-\nVersion:pishi's Extra\n\n"
                "[Difficulty]\nHPDrainRate:7\nCircleSize:4.2\nOverallDifficulty:8.6\nApproachRate:9.2\n\n"
                '[Events]\n0,0,"bg.jpg",0,0\n\n'
                "[TimingPoints]\n0,315.789473684211,4,2,1,50,1,0\n1000,-100,4,2,1,50,0,0\n",
                encoding="utf-8",
            )

            meta = parse_osu_file(osu_file)
            self.assertEqual(meta.title, "The First Punch")
            self.assertEqual(meta.artist, "Pierce The Veil")
            self.assertEqual(meta.cover_path, folder / "bg.jpg")
            self.assertEqual(meta.clean_audio_path, folder / "track.mp3")
            self.assertIsNotNone(meta.stats)
            assert meta.stats is not None
            self.assertEqual(meta.stats.difficulty, "pishi's Extra")
            self.assertEqual(meta.stats.mapper, "Milan-")
            self.assertEqual(meta.stats.format_bpm(), "190 BPM")
            self.assertAlmostEqual(meta.stats.ar or 0.0, 9.2, places=2)
            self.assertAlmostEqual(meta.stats.cs or 0.0, 4.2, places=2)
            self.assertAlmostEqual(meta.stats.od or 0.0, 8.6, places=2)

    def test_format_mods_and_bpm_formatting(self) -> None:
        self.assertEqual(format_mods((1 << 3) | (1 << 6)), ("HD", "DT"))
        self.assertEqual(format_mods((1 << 6) | (1 << 9)), ("NC",))
        st = BeatmapStats(bpm_min=135.0, bpm_max=520.0)
        self.assertEqual(st.format_bpm(), "135-520 BPM")
        st_const = BeatmapStats(bpm_min=190.0, bpm_max=190.2)
        self.assertEqual(st_const.format_bpm(), "190 BPM")

    def test_find_matching_beatmap_dir_matches_folder_with_numeric_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            songs = Path(tmp)
            target = songs / "309867 Pierce The Veil - The First Punch"
            target.mkdir()
            (songs / "999999 Completely Different Artist - Other Song").mkdir()

            match = find_matching_beatmap_dir(
                Path("/videos/Pierce The Veil - The First Punch.mp4"),
                songs,
            )
            self.assertEqual(match, target)


class AudioAnalysisTests(unittest.TestCase):
    def test_analyze_audio_frames_detects_bass_pulses_and_spectrum(self) -> None:
        sr = 44100
        duration = 2.0
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

        # 80 Hz kick bursts every 0.5s + 2 kHz tone.
        envelope = np.exp(-((t % 0.5) * 18.0)).astype(np.float32)
        pcm = (0.8 * envelope * np.sin(2.0 * np.pi * 80.0 * t) + 0.25 * np.sin(2.0 * np.pi * 2000.0 * t)).astype(
            np.float32
        )

        features = analyze_audio_frames(pcm, sample_rate=sr, fps=60.0, total_frames=120, bar_count=32)
        self.assertEqual(features.bars.shape, (120, 32))
        self.assertEqual(features.pulse.shape, (120,))
        self.assertGreater(float(features.bars.max()), 0.5)
        self.assertGreater(float(features.pulse.max()), 0.4)
        self.assertGreaterEqual(float(features.bars.min()), 0.0)
        self.assertLessEqual(float(features.bars.max()), 1.0)

    def test_align_clean_audio_recovers_positive_offset(self) -> None:
        sr = 44100
        clean = np.zeros(sr * 2, dtype=np.float32)
        clean[sr // 4 : sr // 4 + 2000] = 1.0

        shift = int(0.30 * sr)
        ref = np.zeros(sr * 2, dtype=np.float32)
        ref[shift : shift + clean.size - shift] = clean[: clean.size - shift]

        aligned = align_clean_audio(ref, clean, sample_rate=sr)
        peak_ref = int(np.argmax(np.abs(ref)))
        peak_aligned = int(np.argmax(np.abs(aligned)))
        self.assertLess(abs(peak_ref - peak_aligned), sr // 25)

    def test_find_audio_onset_seconds_trims_leading_silence(self) -> None:
        sr = 44100
        pcm = np.zeros(sr * 5, dtype=np.float32)
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        pcm[sr * 3 :] = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)

        trim = find_audio_onset_seconds(pcm, sample_rate=sr, lead_in=0.15)
        self.assertAlmostEqual(trim, 2.85, delta=0.05)

    def test_parse_trim_start_accepts_auto_and_numbers(self) -> None:
        self.assertIsNone(parse_trim_start("auto"))
        self.assertEqual(parse_trim_start("3.0"), 3.0)
        self.assertEqual(parse_trim_start("0"), 0.0)

    def test_resolve_audio_filter_presets_and_custom(self) -> None:
        self.assertIsNone(resolve_audio_filter(None))
        self.assertIsNone(resolve_audio_filter("   "))
        self.assertEqual(resolve_audio_filter("VINYL"), AUDIO_FILTER_PRESETS["vinyl"])
        self.assertEqual(resolve_audio_filter("lowpass=f=3000"), "lowpass=f=3000")

    def test_ffmpeg_command_supports_mute_and_audio_filter(self) -> None:
        info = VideoInfo(width=1920, height=1080, fps=60.0, duration=30.0, has_audio=True)
        muted_cmd = _build_ffmpeg_command(
            Path("/tmp/in.mp4"),
            Path("/tmp/out.mp4"),
            info,
            OverlayConfig(mute_audio=True, audio_filter="vinyl"),
            trim_start=2.5,
            effective_duration=10.0,
        )
        self.assertIn("-an", muted_cmd)
        self.assertNotIn("-af", muted_cmd)

        filtered_cmd = _build_ffmpeg_command(
            Path("/tmp/in.mp4"),
            Path("/tmp/out.mp4"),
            info,
            OverlayConfig(audio_filter="vinyl"),
            trim_start=0.0,
            effective_duration=10.0,
        )
        self.assertIn("-af", filtered_cmd)
        af_idx = filtered_cmd.index("-af")
        self.assertIn(AUDIO_FILTER_PRESETS["vinyl"], filtered_cmd[af_idx + 1])
        self.assertIn("afade=t=in", filtered_cmd[af_idx + 1])
        self.assertIn("afade=t=out", filtered_cmd[af_idx + 1])
        self.assertIn("aac", filtered_cmd)
        fc_idx = filtered_cmd.index("-filter_complex")
        self.assertIn("fade=t=in", filtered_cmd[fc_idx + 1])
        self.assertIn("fade=t=out", filtered_cmd[fc_idx + 1])

    def test_parse_osr_key_intervals_extracts_z_and_x(self) -> None:
        import lzma
        import struct

        stream = b"100|0|0|5,80|0|0|0,50|0|0|10,60|0|0|0,-12345|0|0|0"
        compressed = lzma.compress(stream, format=lzma.FORMAT_ALONE)
        payload = bytearray()
        payload.append(0)  # mode
        payload.extend(struct.pack("<I", 20240101))
        payload.extend(b"\x00\x00\x00")  # empty md5, player, replay md5
        payload.extend(b"\x00" * 12)  # hit counts
        payload.extend(struct.pack("<IHB", 1000, 50, 0))
        payload.extend(struct.pack("<I", 0))  # nomod
        payload.append(0)  # empty lifebar
        payload.extend(struct.pack("<Q", 0))
        payload.extend(struct.pack("<I", len(compressed)))
        payload.extend(compressed)

        with tempfile.TemporaryDirectory() as tmp:
            osr = Path(tmp) / "test.osr"
            osr.write_bytes(payload)
            z_iv, x_iv, speed = parse_osr_key_intervals(osr)
            self.assertEqual(speed, 1.0)
            self.assertEqual(len(z_iv), 1)
            self.assertEqual(len(x_iv), 1)
            self.assertAlmostEqual(z_iv[0][0], 0.10, places=3)
            self.assertAlmostEqual(z_iv[0][1], 0.18, places=3)
            self.assertAlmostEqual(x_iv[0][0], 0.23, places=3)
            self.assertAlmostEqual(x_iv[0][1], 0.29, places=3)


class RendererTests(unittest.TestCase):
    def test_layout_transitions_from_center_to_right_edge(self) -> None:
        cfg = OverlayConfig(dock_side="right", intro_duration=4.0, transition_duration=1.0)
        intro = compute_frame_layout(2.0, 1920, 1080, cfg)
        docked = compute_frame_layout(6.0, 1920, 1080, cfg)

        self.assertGreater(intro.scrim_alpha, 0.95)
        self.assertGreater(intro.title_alpha, 0.95)
        self.assertGreater(intro.vinyl_cx, intro.cover_cx)  # Vinyl peeks right in intro

        self.assertAlmostEqual(docked.scrim_alpha, 0.0, places=3)
        self.assertAlmostEqual(docked.title_alpha, 0.0, places=3)
        self.assertGreater(docked.cover_cx, 1800.0)
        self.assertLess(docked.vinyl_cx, docked.cover_cx)  # Vinyl peeks left when docked right

    def test_renderer_outputs_expected_bgra_buffer_size(self) -> None:
        cfg = OverlayConfig(bar_count=32)
        meta = TrackMetadata(title="The First Punch", artist="Pierce The Veil")
        track = KeyPressTrack(z_intervals=((5.8, 6.1),), x_intervals=((6.0, 6.2),))
        renderer = OverlayRenderer(640, 360, meta, cfg, fps=60.0, key_track=track)

        bars = np.linspace(0.1, 0.9, 32, dtype=np.float32)
        buf = renderer.render_frame(6.05, bars, 0.65)
        self.assertEqual(len(buf), 640 * 360 * 4)
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(360, 640, 4)
        self.assertGreater(int(arr.max()), 0)
        # Verify corner light pulses illuminate all four corners dynamically.
        for cy, cx in ((2, 2), (2, 637), (357, 2), (357, 637)):
            self.assertGreater(int(arr[cy, cx, 3]), 0)

    def test_renderer_overlay_fades_out_completely_at_results_screen(self) -> None:
        cfg = OverlayConfig(bar_count=32, fade_out=1.2)
        meta = TrackMetadata(title="Galaxy Collapse", artist="Kurokotei")
        renderer = OverlayRenderer(320, 180, meta, cfg, fps=60.0, overlay_fade_end=20.0)
        bars = np.full(32, 0.8, dtype=np.float32)

        for _ in range(5):
            renderer.render_frame(17.9, bars, 0.8)
        before = np.frombuffer(renderer.render_frame(18.0, bars, 0.8), dtype=np.uint8).copy()
        mid = np.frombuffer(renderer.render_frame(19.5, bars, 0.8), dtype=np.uint8).copy()
        after = np.frombuffer(renderer.render_frame(20.1, bars, 0.8), dtype=np.uint8).copy()

        self.assertGreater(int(before.max()), 150)
        self.assertLess(float(mid.mean()), float(before.mean()) * 0.65)
        self.assertEqual(int(after.max()), 0)

    def test_ffmpeg_command_limits_duration_when_cutting_results(self) -> None:
        info = VideoInfo(width=1920, height=1080, fps=60.0, duration=90.0, has_audio=True)
        cmd = _build_ffmpeg_command(
            Path("/tmp/in.mp4"),
            Path("/tmp/out.mp4"),
            info,
            OverlayConfig(results_mode="cut"),
            trim_start=2.8,
            effective_duration=81.2,
            limit_duration=True,
        )
        self.assertIn("-t", cmd)
        self.assertEqual(cmd[cmd.index("-t") + 1], "81.200")


class LyricsTests(unittest.TestCase):
    def test_parse_lrc_handles_multi_timestamps_and_blank_end_markers(self) -> None:
        raw = (
            "[00:05.00][00:20.00] First line\n"
            "[00:08.50] \n"
            "[00:12.25] <00:12.25>Second <00:13.00>line\n"
        )
        lines = parse_lrc(raw)
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0].text, "First line")
        self.assertAlmostEqual(lines[0].start, 5.0, places=2)
        self.assertAlmostEqual(lines[0].end, 8.5, places=2)
        self.assertEqual(lines[1].text, "Second line")
        self.assertEqual(lines[2].text, "First line")
        self.assertAlmostEqual(lines[2].start, 20.0, places=2)

    def test_parse_srt_extracts_timed_lines(self) -> None:
        raw = "1\n00:00:04,500 --> 00:00:07,250\n<i>Hello</i>\nworld\n"
        lines = parse_srt(raw)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].text, "Hello world")
        self.assertAlmostEqual(lines[0].start, 4.5, places=2)
        self.assertAlmostEqual(lines[0].end, 7.25, places=2)

    def test_load_synced_lyrics_aligns_song_start_and_speed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lrc_path = Path(tmp) / "song.lrc"
            lrc_path.write_text("[01:00.00] Chorus drop\n[01:06.00] \n", encoding="utf-8")
            track = load_synced_lyrics(
                str(lrc_path),
                TrackMetadata(title="Song", artist="Artist"),
                song_start_seconds=54.0,
                speed_multiplier=1.5,
                lyrics_offset=0.5,
            )
            self.assertIsNotNone(track)
            assert track is not None
            self.assertEqual(len(track.lines), 1)
            self.assertAlmostEqual(track.lines[0].start, 4.5, places=2)
            self.assertAlmostEqual(track.lines[0].end, 8.5, places=2)

    def test_cli_lyrics_flag_is_opt_in_and_supports_auto_or_path(self) -> None:
        parser = build_parser()
        default_args = parser.parse_args(["video.mp4"])
        auto_args = parser.parse_args(["video.mp4", "--lyrics"])
        file_args = parser.parse_args(["video.mp4", "--lyrics", "song.lrc", "--lyrics-offset", "-0.4"])

        self.assertIsNone(default_args.lyrics)
        self.assertEqual(auto_args.lyrics, "auto")
        self.assertEqual(file_args.lyrics, "song.lrc")
        self.assertAlmostEqual(file_args.lyrics_offset, -0.4, places=3)

    def test_renderer_draws_active_lyric_line_above_bars(self) -> None:
        cfg = OverlayConfig(bar_count=32, pulse_strength=0.0)
        meta = TrackMetadata(title="Test", artist="Artist")
        lyrics = LyricTrack(lines=(LyricLine(start=6.0, end=9.0, text="Where you from, fool?"),))
        bars = np.zeros(32, dtype=np.float32)

        without_lyrics = OverlayRenderer(640, 360, meta, cfg, fps=60.0)
        with_lyrics = OverlayRenderer(640, 360, meta, cfg, fps=60.0, lyric_track=lyrics)

        arr_plain = np.frombuffer(without_lyrics.render_frame(7.5, bars, 0.0), dtype=np.uint8).reshape(360, 640, 4)
        arr_lyric = np.frombuffer(with_lyrics.render_frame(7.5, bars, 0.0), dtype=np.uint8).reshape(360, 640, 4)
        # Region right above bars (~y=280..325 in 360p) must contain rendered lyric pixels.
        self.assertGreater(int(arr_lyric[285:325, 160:480, 3].sum()), int(arr_plain[285:325, 160:480, 3].sum()))

    def test_renderer_draws_docked_difficulty_only_above_vinyl(self) -> None:
        cfg = OverlayConfig(bar_count=32, pulse_strength=0.0, show_map_stats=True)
        stats = BeatmapStats(difficulty="pishi's Extra", mapper="Milan-", stars=5.72, bpm_min=190.0, bpm_max=190.0, ar=9.2, cs=4.2, od=8.6, mods=("HD",))
        meta = TrackMetadata(title="The First Punch", artist="Pierce The Veil", stats=stats)
        bars = np.zeros(32, dtype=np.float32)

        with_stats = OverlayRenderer(640, 360, meta, cfg, fps=60.0)
        without_stats = OverlayRenderer(640, 360, meta, OverlayConfig(bar_count=32, pulse_strength=0.0, show_map_stats=False), fps=60.0)

        arr_with = np.frombuffer(with_stats.render_frame(7.5, bars, 0.0), dtype=np.uint8).reshape(360, 640, 4)
        arr_without = np.frombuffer(without_stats.render_frame(7.5, bars, 0.0), dtype=np.uint8).reshape(360, 640, 4)
        # Top-center band must remain completely empty during gameplay.
        self.assertEqual(int(arr_with[0:30, 180:460, 3].sum()), 0)
        # Right-wall band directly above docked vinyl must show the difficulty card.
        self.assertGreater(int(arr_with[105:140, 520:638, 3].sum()), int(arr_without[105:140, 520:638, 3].sum()))


if __name__ == "__main__":
    unittest.main()
