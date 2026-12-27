"""osu! .osr replay parser, discovery, and audio-based timeline synchronization."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import lzma
from pathlib import Path
import re
import struct

import numpy as np

from .audio import DEFAULT_SAMPLE_RATE, extract_mono_pcm
from .beatmap import normalize_query
from .config import DEFAULT_DANSER_DIR

_MOD_DT = 1 << 6   # DoubleTime (also set for Nightcore)
_MOD_HT = 1 << 8   # HalfTime
_KEY_K1_MASK = (1 << 0) | (1 << 2)  # M1 | K1
_KEY_K2_MASK = (1 << 1) | (1 << 3)  # M2 | K2

_DISPLAY_MOD_FLAGS: tuple[tuple[int, str], ...] = (
    (1 << 0, "NF"),
    (1 << 1, "EZ"),
    (1 << 3, "HD"),
    (1 << 4, "HR"),
    (1 << 5, "SD"),
    (1 << 9, "NC"),
    (1 << 6, "DT"),
    (1 << 8, "HT"),
    (1 << 10, "FL"),
    (1 << 14, "PF"),
)

_DANSER_REPLAY_RE = re.compile(r"-replay\s+(.+?\.osr)\b")
_DANSER_OUT_RE = re.compile(r"-out\s+(.+?)(?:\s+-[a-zA-Z]|\])")
_DANSER_START_RE = re.compile(r"-start\s+([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class ReplayHeader:
    """Lightweight metadata parsed from an .osr replay header."""

    beatmap_md5: str
    mods_mask: int
    mods: tuple[str, ...]
    speed_multiplier: float


@dataclass(frozen=True)
class KeyPressTrack:
    """Press intervals (in video-relative seconds) for Z (K1) and X (K2)."""

    z_intervals: tuple[tuple[float, float], ...]
    x_intervals: tuple[tuple[float, float], ...]
    replay_path: Path | None = None
    song_start_seconds: float = 0.0
    speed_multiplier: float = 1.0


def format_mods(mods_mask: int) -> tuple[str, ...]:
    """Decode osu! mod bitmask into concise display labels (e.g. ('HD', 'DT'))."""
    labels: list[str] = []
    has_nc = bool(mods_mask & (1 << 9))
    has_pf = bool(mods_mask & (1 << 14))
    for bit, name in _DISPLAY_MOD_FLAGS:
        if not (mods_mask & bit):
            continue
        if name == "DT" and has_nc:
            continue
        if name == "SD" and has_pf:
            continue
        labels.append(name)
    return tuple(labels)


def parse_osr_header(osr_path: Path) -> ReplayHeader | None:
    """Read beatmap MD5 hash, active mods, and speed multiplier from an .osr header."""
    try:
        data = osr_path.read_bytes()
        pos = 1 + 4
        beatmap_md5, pos = _read_osu_string(data, pos)
        _, pos = _read_osu_string(data, pos)
        _, pos = _read_osu_string(data, pos)
        pos += 12 + 4 + 2 + 1
        mods = struct.unpack_from("<I", data, pos)[0]
    except (OSError, struct.error, IndexError):
        return None

    speed = 1.5 if (mods & _MOD_DT) else (0.75 if (mods & _MOD_HT) else 1.0)
    return ReplayHeader(
        beatmap_md5=beatmap_md5.strip().lower(),
        mods_mask=mods,
        mods=format_mods(mods),
        speed_multiplier=speed,
    )


def parse_osr_key_intervals(osr_path: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]], float]:
    """Parse an osu! .osr file into raw (z_intervals, x_intervals, speed_multiplier) in replay seconds."""
    data = osr_path.read_bytes()
    pos = 1 + 4  # mode (byte) + version (uint32)
    _, pos = _read_osu_string(data, pos)  # beatmap md5
    _, pos = _read_osu_string(data, pos)  # player name
    _, pos = _read_osu_string(data, pos)  # replay md5
    pos += 12  # hit counts (6x uint16)
    pos += 4 + 2 + 1  # score + max_combo + perfect
    mods = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    _, pos = _read_osu_string(data, pos)  # lifebar graph
    pos += 8  # timestamp
    compressed_len = struct.unpack_from("<I", data, pos)[0]
    pos += 4

    speed = 1.5 if (mods & _MOD_DT) else (0.75 if (mods & _MOD_HT) else 1.0)
    if compressed_len <= 0 or pos + compressed_len > len(data):
        return ([], [], speed)

    raw_stream = lzma.decompress(data[pos : pos + compressed_len]).decode("ascii", errors="ignore")
    z_intervals: list[tuple[float, float]] = []
    x_intervals: list[tuple[float, float]] = []

    current_ms = 0
    z_start_ms: int | None = None
    x_start_ms: int | None = None

    for token in raw_stream.split(","):
        if "|" not in token:
            continue
        parts = token.split("|")
        if len(parts) < 4:
            continue
        try:
            delta_ms = int(parts[0])
            keys = int(parts[3])
        except ValueError:
            continue
        if delta_ms == -12345:
            continue

        current_ms += delta_ms
        z_down = bool(keys & _KEY_K1_MASK)
        x_down = bool(keys & _KEY_K2_MASK)

        if z_down and z_start_ms is None:
            z_start_ms = current_ms
        elif not z_down and z_start_ms is not None:
            z_intervals.append((z_start_ms / 1000.0, max(z_start_ms + 18, current_ms) / 1000.0))
            z_start_ms = None

        if x_down and x_start_ms is None:
            x_start_ms = current_ms
        elif not x_down and x_start_ms is not None:
            x_intervals.append((x_start_ms / 1000.0, max(x_start_ms + 18, current_ms) / 1000.0))
            x_start_ms = None

    if z_start_ms is not None:
        z_intervals.append((z_start_ms / 1000.0, (current_ms + 40) / 1000.0))
    if x_start_ms is not None:
        x_intervals.append((x_start_ms / 1000.0, (current_ms + 40) / 1000.0))

    return (z_intervals, x_intervals, speed)


def _read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return (result, pos)
        shift += 7
    return (result, pos)


def _read_osu_string(data: bytes, pos: int) -> tuple[str, int]:
    if pos >= len(data):
        return ("", pos)
    indicator = data[pos]
    pos += 1
    if indicator == 0x00:
        return ("", pos)
    length, pos = _read_uleb128(data, pos)
    text = data[pos : pos + length].decode("utf-8", errors="replace")
    return (text, pos + length)


def find_matching_replay(
    video_path: Path,
    replays_dir: Path | None,
    danser_dir: Path = DEFAULT_DANSER_DIR,
) -> Path | None:
    """Find the .osr replay matching a danser export via danser.log or fuzzy match."""
    from_log = _replay_from_danser_log(video_path, danser_dir)
    if from_log is not None:
        return from_log

    if replays_dir is None or not replays_dir.is_dir():
        return None

    query = normalize_query(video_path.stem)
    if not query or query.startswith("danser "):
        return None
    query_tokens = set(query.split())

    best_score = 0.0
    best_path: Path | None = None
    best_mtime = 0.0

    for candidate in replays_dir.glob("*.osr"):
        if not candidate.is_file():
            continue
        score = _score_replay_name(query, query_tokens, candidate.stem)
        mtime = candidate.stat().st_mtime
        if score > best_score + 0.02 or (abs(score - best_score) <= 0.02 and mtime > best_mtime):
            best_score = score
            best_path = candidate
            best_mtime = mtime

    return best_path if best_score >= 0.56 else None


def _info_from_danser_log(video_path: Path, danser_dir: Path) -> tuple[Path | None, float | None]:
    log_path = danser_dir / "danser.log"
    if not log_path.is_file():
        return (None, None)

    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return (None, None)

    out_match = _DANSER_OUT_RE.search(text)
    replay_match = _DANSER_REPLAY_RE.search(text)
    if not out_match or not replay_match:
        return (None, None)

    logged_out = out_match.group(1).strip().strip('"')
    if normalize_query(logged_out) != normalize_query(video_path.stem):
        return (None, None)

    candidate = Path(replay_match.group(1).strip().strip('"')).expanduser()
    start_match = _DANSER_START_RE.search(text)
    start_hint = float(start_match.group(1)) if start_match else None
    return (candidate if candidate.is_file() else None, start_hint)


def _replay_from_danser_log(video_path: Path, danser_dir: Path) -> Path | None:
    replay_path, _ = _info_from_danser_log(video_path, danser_dir)
    return replay_path


def _score_replay_name(query: str, query_tokens: set[str], replay_stem: str) -> float:
    cleaned = replay_stem
    if " playing " in cleaned:
        cleaned = cleaned.split(" playing ", maxsplit=1)[1]
    normalized = normalize_query(cleaned)
    if not normalized:
        return 0.0

    cand_tokens = set(normalized.split())
    overlap = len(query_tokens & cand_tokens) / max(1, len(query_tokens))
    seq = SequenceMatcher(None, query, normalized[: max(len(query) + 12, 1)]).ratio()
    return 0.65 * overlap + 0.35 * seq


def estimate_song_offset_seconds(
    video_pcm: np.ndarray,
    clean_audio_path: Path | None,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    speed_multiplier: float = 1.0,
    start_hint_seconds: float | None = None,
) -> float:
    """Estimate where the trimmed video starts inside the beatmap's original song (in song seconds)."""
    if clean_audio_path is None or not clean_audio_path.is_file() or video_pcm.size < sample_rate:
        return 0.0

    full_pcm = extract_mono_pcm(clean_audio_path, sample_rate=sample_rate)
    if full_pcm.size < sample_rate:
        return 0.0

    # Multi-band spectral correlation resists false matches on repeating beats/choruses.
    clip = video_pcm[: min(video_pcm.size, sample_rate * 20)]
    env_rate = 50.0  # 20 ms hop
    clip_hop = max(64, int(round(sample_rate / env_rate)))
    full_hop = max(64, int(round((sample_rate * speed_multiplier) / env_rate)))

    clip_bands = _multiband_fingerprint(clip, clip_hop, sample_rate)
    full_bands = _multiband_fingerprint(full_pcm, full_hop, sample_rate)
    if clip_bands.shape[0] < 25 or full_bands.shape[0] < clip_bands.shape[0]:
        return 0.0

    n_fft = 1 << int(np.ceil(np.log2(full_bands.shape[0] + clip_bands.shape[0])))
    total_corr = np.zeros(full_bands.shape[0], dtype=np.float64)
    for band_idx in range(clip_bands.shape[1]):
        corr = np.fft.irfft(
            np.fft.rfft(full_bands[:, band_idx], n=n_fft)
            * np.conj(np.fft.rfft(clip_bands[:, band_idx], n=n_fft)),
            n=n_fft,
        )
        total_corr += corr[: full_bands.shape[0]]

    # When danser.log provides -start, narrow search to a +/-6s window around it.
    valid_len = max(1, full_bands.shape[0] - clip_bands.shape[0] + 1)
    if start_hint_seconds is not None and start_hint_seconds >= 0.0:
        center = int(round((start_hint_seconds / speed_multiplier) * env_rate))
        radius = int(round(6.0 * env_rate))
        lo = max(0, center - radius)
        hi = min(valid_len, center + radius + 1)
        if hi > lo:
            best_idx = lo + int(np.argmax(total_corr[lo:hi]))
            return (best_idx / env_rate) * speed_multiplier

    best_idx = int(np.argmax(total_corr[:valid_len]))
    return (best_idx / env_rate) * speed_multiplier


def _multiband_fingerprint(pcm: np.ndarray, hop: int, sample_rate: int) -> np.ndarray:
    n_frames = pcm.size // hop
    if n_frames <= 0:
        return np.zeros((0, 4), dtype=np.float32)

    frames = pcm[: n_frames * hop].reshape(n_frames, hop) * np.hanning(hop).astype(np.float32)
    mags = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    freqs = np.fft.rfftfreq(hop, d=1.0 / sample_rate)

    edges = ((40.0, 220.0), (220.0, 800.0), (800.0, 2600.0), (2600.0, 9000.0))
    bands = np.zeros((n_frames, len(edges)), dtype=np.float32)
    for idx, (lo_hz, hi_hz) in enumerate(edges):
        mask = (freqs >= lo_hz) & (freqs < hi_hz)
        if not np.any(mask):
            continue
        col = np.log1p(mags[:, mask].mean(axis=1) * 12.0)
        std = float(col.std())
        bands[:, idx] = (col - float(col.mean())) / (std + 1e-6)
    return bands


def load_synced_key_track(
    video_path: Path,
    video_pcm: np.ndarray,
    *,
    clean_audio_path: Path | None,
    replays_dir: Path | None = None,
    replay_override: Path | None = None,
    replay_offset_override: float | None = None,
    danser_dir: Path = DEFAULT_DANSER_DIR,
) -> KeyPressTrack | None:
    """Discover, parse, and align an osu! .osr replay's Z/X taps to the trimmed video timeline."""
    logged_replay, start_hint = _info_from_danser_log(video_path, danser_dir)
    replay_path = replay_override or logged_replay or find_matching_replay(video_path, replays_dir, danser_dir)
    if replay_path is None or not replay_path.is_file():
        return None

    try:
        raw_z, raw_x, speed = parse_osr_key_intervals(replay_path)
    except (OSError, lzma.LZMAError, struct.error, IndexError):
        return None

    if not raw_z and not raw_x:
        return None

    song_start = (
        replay_offset_override
        if replay_offset_override is not None
        else estimate_song_offset_seconds(
            video_pcm,
            clean_audio_path,
            speed_multiplier=speed,
            start_hint_seconds=start_hint,
        )
    )

    z_shifted = tuple(
        ((start - song_start) / speed, (end - song_start) / speed)
        for start, end in raw_z
        if (end - song_start) / speed >= -2.0
    )
    x_shifted = tuple(
        ((start - song_start) / speed, (end - song_start) / speed)
        for start, end in raw_x
        if (end - song_start) / speed >= -2.0
    )

    return KeyPressTrack(
        z_intervals=z_shifted,
        x_intervals=x_shifted,
        replay_path=replay_path,
        song_start_seconds=song_start,
        speed_multiplier=speed,
    )
