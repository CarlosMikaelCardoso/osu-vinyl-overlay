"""Synced lyrics (.lrc / .srt) parsing, LRCLIB auto-fetching, and video timeline alignment."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request

from .beatmap import normalize_query
from .config import TrackMetadata

_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_INLINE_WORD_TIME_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
_SRT_RANGE_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_TITLE_SUFFIX_RE = re.compile(
    r"\s*[\(\[](?:tv\s*size|cut\s*ver\.?|short\s*ver\.?|full\s*ver\.?|nightcore[^)\]]*|sped\s*up|remix|v\.?i\.?p\.?|feat\.?[^)\]]*)[\)\]]",
    re.IGNORECASE,
)
_LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "osu-vinyl-overlay" / "lyrics"


@dataclass(frozen=True)
class LyricLine:
    """One timed lyric cue in video-relative seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class LyricTrack:
    """Ordered synced lyrics aligned to the trimmed output video."""

    lines: tuple[LyricLine, ...]
    source_label: str = ""


def parse_lrc(content: str, *, max_line_duration: float = 7.5) -> list[LyricLine]:
    """Parse LRC synced lyrics, respecting multi-timestamps and blank end-markers."""
    events: list[tuple[float, str]] = []
    offset_sec = 0.0

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("[offset:") and line.endswith("]"):
            try:
                offset_sec = int(line[8:-1].strip()) / 1000.0
            except ValueError:
                pass
            continue

        matches = list(_LRC_TIME_RE.finditer(line))
        if not matches:
            continue

        text = _INLINE_WORD_TIME_RE.sub("", line[matches[-1].end() :]).strip()
        for match in matches:
            ts = _lrc_match_to_seconds(match) - offset_sec
            events.append((max(0.0, ts), text))

    events.sort(key=lambda item: item[0])
    result: list[LyricLine] = []
    for idx, (start, text) in enumerate(events):
        if not text:
            continue
        next_start = events[idx + 1][0] if idx + 1 < len(events) else (start + 4.5)
        end = min(start + max_line_duration, max(start + 0.6, next_start))
        result.append(LyricLine(start=start, end=end, text=text))
    return result


def _lrc_match_to_seconds(match: re.Match[str]) -> float:
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    frac_raw = match.group(3) or "0"
    frac = int(frac_raw) / (10 ** len(frac_raw))
    return minutes * 60.0 + seconds + frac


def parse_srt(content: str) -> list[LyricLine]:
    """Parse standard .srt subtitle cues into single-line LyricLine objects."""
    blocks = re.split(r"\r?\n\r?\n+", content.strip())
    result: list[LyricLine] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        range_idx = next((i for i, ln in enumerate(lines) if _SRT_RANGE_RE.search(ln)), None)
        if range_idx is None:
            continue

        match = _SRT_RANGE_RE.search(lines[range_idx])
        if not match:
            continue

        start = _srt_tuple_to_seconds(match.groups()[:4])
        end = _srt_tuple_to_seconds(match.groups()[4:])
        text = " ".join(lines[range_idx + 1 :]).strip()
        text = re.sub(r"<[^>]+>", "", text).strip()
        if text and end > start:
            result.append(LyricLine(start=start, end=end, text=text))

    result.sort(key=lambda item: item.start)
    return result


def _srt_tuple_to_seconds(parts: tuple[str, ...]) -> float:
    hours, minutes, seconds, millis = (int(p) for p in parts)
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def load_lyrics_file(path: Path) -> list[LyricLine]:
    """Load synced lyrics from a local .lrc or .srt file."""
    content = path.read_text(encoding="utf-8-sig", errors="ignore")
    if path.suffix.lower() == ".srt":
        return parse_srt(content)
    return parse_lrc(content)


def find_local_lyrics_file(beatmap_dir: Path | None) -> Path | None:
    """Return an existing .lrc or .srt file inside the beatmap directory if present."""
    if beatmap_dir is None or not beatmap_dir.is_dir():
        return None
    for ext in ("*.lrc", "*.srt"):
        matches = sorted(beatmap_dir.glob(ext))
        if matches:
            return matches[0]
    return None


def fetch_lrclib_synced_lrc(
    artist: str,
    title: str,
    *,
    cache_dir: Path = _DEFAULT_CACHE_DIR,
    timeout: float = 8.0,
) -> tuple[str | None, str]:
    """Fetch synced LRC lyrics from lrclib.net with local disk caching."""
    clean_title = _TITLE_SUFFIX_RE.sub("", title).strip() or title.strip()
    clean_artist = artist.strip()
    if not clean_title:
        return (None, "")

    cache_key = hashlib.sha1(f"{clean_artist.lower()}::{clean_title.lower()}".encode("utf-8")).hexdigest()[:16]
    cache_path = cache_dir / f"{cache_key}.lrc"
    if cache_path.is_file():
        cached = cache_path.read_text(encoding="utf-8", errors="ignore")
        if cached.strip():
            return (cached, f"LRCLIB cache ({clean_artist} - {clean_title})")

    queries = []
    if clean_artist:
        queries.append({"artist_name": clean_artist, "track_name": clean_title})
    queries.append({"q": f"{clean_artist} {clean_title}".strip()})

    for params in queries:
        results = _query_lrclib(params, timeout=timeout)
        best = _pick_best_lrclib_match(results, clean_artist, clean_title)
        if best is not None:
            synced = best["syncedLyrics"]
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(synced, encoding="utf-8")
            matched_label = f"LRCLIB ({best.get('artistName', clean_artist)} - {best.get('trackName', clean_title)})"
            return (synced, matched_label)

    return (None, "")


def _query_lrclib(params: dict[str, str], *, timeout: float) -> list[dict]:
    url = f"{_LRCLIB_SEARCH_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "osu-vinyl-overlay/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError):
        return []
    return payload if isinstance(payload, list) else []


def _pick_best_lrclib_match(results: list[dict], artist: str, title: str) -> dict | None:
    target_title = normalize_query(title)
    target_artist = normalize_query(artist)
    target_title_tokens = set(target_title.split())
    target_artist_tokens = set(target_artist.split())

    best_score = 0.0
    best_item: dict | None = None

    for item in results:
        synced = item.get("syncedLyrics")
        if not isinstance(synced, str) or not synced.strip():
            continue

        cand_title = normalize_query(str(item.get("trackName") or ""))
        cand_artist = normalize_query(str(item.get("artistName") or ""))
        title_overlap = len(target_title_tokens & set(cand_title.split())) / max(1, len(target_title_tokens))
        artist_overlap = (
            len(target_artist_tokens & set(cand_artist.split())) / max(1, len(target_artist_tokens))
            if target_artist_tokens
            else 0.5
        )
        score = 0.65 * title_overlap + 0.35 * artist_overlap
        if score > best_score:
            best_score = score
            best_item = item

    return best_item if best_score >= 0.45 else None


def load_synced_lyrics(
    lyrics_source: str | None,
    metadata: TrackMetadata,
    *,
    song_start_seconds: float = 0.0,
    speed_multiplier: float = 1.0,
    lyrics_offset: float = 0.0,
) -> LyricTrack | None:
    """Resolve, load, and align synced lyrics to the output video's timeline."""
    if not lyrics_source:
        return None

    raw_lines: list[LyricLine] = []
    source_label = ""

    if lyrics_source.strip().lower() != "auto":
        explicit_path = Path(lyrics_source).expanduser()
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Lyrics file not found: {explicit_path}")
        raw_lines = load_lyrics_file(explicit_path)
        source_label = explicit_path.name
    else:
        local_file = find_local_lyrics_file(metadata.beatmap_dir)
        if local_file is not None:
            raw_lines = load_lyrics_file(local_file)
            source_label = local_file.name
        else:
            synced_lrc, source_label = fetch_lrclib_synced_lrc(metadata.artist, metadata.title)
            if synced_lrc:
                raw_lines = parse_lrc(synced_lrc)

    if not raw_lines:
        return None

    speed = max(0.25, speed_multiplier)
    aligned: list[LyricLine] = []
    for line in raw_lines:
        start = (line.start - song_start_seconds) / speed + lyrics_offset
        end = (line.end - song_start_seconds) / speed + lyrics_offset
        if end <= 0.0:
            continue
        aligned.append(LyricLine(start=max(0.0, start), end=end, text=line.text))

    if not aligned:
        return None
    return LyricTrack(lines=tuple(aligned), source_label=source_label)
