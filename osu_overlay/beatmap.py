"""Beatmap discovery and .osu metadata extraction."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
import re
import sqlite3

from .config import DEFAULT_DANSER_DIR, BeatmapStats, TrackMetadata

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BEATMAP_PREFIX_RE = re.compile(r"^(?:beatmap\s*-\s*)", re.IGNORECASE)
_LEADING_ID_RE = re.compile(r"^\d+\s+")
_BACKGROUND_EVENT_RE = re.compile(r'^0\s*,\s*0\s*,\s*"([^"]+)"')
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def normalize_query(text: str) -> str:
    """Normalize a track or folder name for fuzzy matching."""
    cleaned = _BEATMAP_PREFIX_RE.sub("", text.strip())
    cleaned = _LEADING_ID_RE.sub("", cleaned)
    return _NON_ALNUM_RE.sub(" ", cleaned.lower()).strip()


def split_artist_title(stem: str) -> tuple[str, str]:
    """Infer (artist, title) from a danser export filename stem."""
    cleaned = _BEATMAP_PREFIX_RE.sub("", stem.strip())
    if " - " not in cleaned:
        return ("", cleaned or "Unknown Track")

    artist, title = cleaned.split(" - ", maxsplit=1)
    return (artist.strip(), title.strip() or cleaned)


def parse_osu_file(osu_path: Path) -> TrackMetadata:
    """Extract Title, Artist, background image, audio path, and beatmap stats from a .osu file."""
    metadata_fields: dict[str, str] = {}
    general_fields: dict[str, str] = {}
    difficulty_fields: dict[str, str] = {}
    bpms: list[float] = []
    background_rel: str | None = None
    section = ""

    with osu_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("//"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                continue
            if section in ("Metadata", "General", "Difficulty") and ":" in line:
                key, value = line.split(":", maxsplit=1)
                target = (
                    metadata_fields
                    if section == "Metadata"
                    else (general_fields if section == "General" else difficulty_fields)
                )
                target[key.strip()] = value.strip()
            elif section == "Events" and background_rel is None:
                match = _BACKGROUND_EVENT_RE.match(line)
                if match:
                    background_rel = match.group(1)
            elif section == "TimingPoints":
                bpm = _parse_timing_point_bpm(line)
                if bpm is not None:
                    bpms.append(bpm)

    beatmap_dir = osu_path.parent
    cover_path = _resolve_cover_file(beatmap_dir, background_rel)
    audio_name = general_fields.get("AudioFilename", "")
    clean_audio = beatmap_dir / audio_name if audio_name else None
    if clean_audio is not None and not clean_audio.is_file():
        clean_audio = None

    title = metadata_fields.get("Title") or osu_path.stem
    artist = metadata_fields.get("Artist") or ""
    od = _safe_float(difficulty_fields.get("OverallDifficulty"))
    ar = _safe_float(difficulty_fields.get("ApproachRate"))
    stats = BeatmapStats(
        difficulty=metadata_fields.get("Version", ""),
        mapper=metadata_fields.get("Creator", ""),
        bpm_min=min(bpms) if bpms else None,
        bpm_max=max(bpms) if bpms else None,
        ar=ar if ar is not None else od,
        cs=_safe_float(difficulty_fields.get("CircleSize")),
        od=od,
        hp=_safe_float(difficulty_fields.get("HPDrainRate")),
    )
    return TrackMetadata(
        title=title,
        artist=artist,
        cover_path=cover_path,
        beatmap_dir=beatmap_dir,
        clean_audio_path=clean_audio,
        stats=stats,
    )


def _safe_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_timing_point_bpm(line: str) -> float | None:
    parts = line.split(",")
    if len(parts) < 2:
        return None
    beat_length = _safe_float(parts[1])
    if beat_length is None or beat_length <= 0.0:
        return None
    if len(parts) >= 7 and parts[6].strip() == "0":
        return None
    bpm = 60000.0 / beat_length
    return bpm if 20.0 <= bpm <= 1200.0 else None


def lookup_stats_in_danser_db(
    *,
    beatmap_md5: str | None = None,
    beatmap_dir: Path | None = None,
    danser_dir: Path = DEFAULT_DANSER_DIR,
) -> BeatmapStats | None:
    """Query danser.db (read-only) for exact precomputed star rating, BPM, and diff stats."""
    db_path = danser_dir / "danser.db"
    if not db_path.is_file():
        return None

    row = None
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            cur = conn.cursor()
            if beatmap_md5:
                row = cur.execute(
                    "SELECT version, creator, stars, bpmMin, bpmMax, ar, cs, od, hpdrain "
                    "FROM beatmaps WHERE lower(md5) = ? LIMIT 1",
                    (beatmap_md5.lower(),),
                ).fetchone()
            if row is None and beatmap_dir is not None:
                row = cur.execute(
                    "SELECT version, creator, stars, bpmMin, bpmMax, ar, cs, od, hpdrain "
                    "FROM beatmaps WHERE dir = ? ORDER BY stars DESC LIMIT 1",
                    (beatmap_dir.name,),
                ).fetchone()
    except sqlite3.Error:
        return None

    if row is None:
        return None

    version, creator, stars, bpm_min, bpm_max, ar, cs, od, hp = row
    valid_stars = float(stars) if (stars is not None and float(stars) > 0.0) else None
    return BeatmapStats(
        difficulty=str(version or ""),
        mapper=str(creator or ""),
        stars=valid_stars,
        bpm_min=float(bpm_min) if bpm_min else None,
        bpm_max=float(bpm_max) if bpm_max else None,
        ar=float(ar) if ar is not None else None,
        cs=float(cs) if cs is not None else None,
        od=float(od) if od is not None else None,
        hp=float(hp) if hp is not None else None,
    )


def enrich_metadata_stats(
    metadata: TrackMetadata,
    *,
    beatmap_md5: str | None = None,
    mods: tuple[str, ...] = (),
    speed_multiplier: float = 1.0,
    danser_dir: Path = DEFAULT_DANSER_DIR,
) -> TrackMetadata:
    """Attach exact difficulty stats from danser.db (or existing .osu stats) and replay mods."""
    db_stats = lookup_stats_in_danser_db(
        beatmap_md5=beatmap_md5,
        beatmap_dir=metadata.beatmap_dir,
        danser_dir=danser_dir,
    )
    base = db_stats or metadata.stats
    if base is None:
        return metadata

    adjusted_min = (base.bpm_min * speed_multiplier) if base.bpm_min else None
    adjusted_max = (base.bpm_max * speed_multiplier) if base.bpm_max else None
    merged = BeatmapStats(
        difficulty=base.difficulty or (metadata.stats.difficulty if metadata.stats else ""),
        mapper=base.mapper or (metadata.stats.mapper if metadata.stats else ""),
        stars=base.stars,
        bpm_min=adjusted_min,
        bpm_max=adjusted_max,
        ar=base.ar,
        cs=base.cs,
        od=base.od,
        hp=base.hp,
        mods=mods or base.mods,
    )
    return TrackMetadata(
        title=metadata.title,
        artist=metadata.artist,
        cover_path=metadata.cover_path,
        beatmap_dir=metadata.beatmap_dir,
        clean_audio_path=metadata.clean_audio_path,
        stats=merged,
    )


def _resolve_cover_file(beatmap_dir: Path, background_rel: str | None) -> Path | None:
    if background_rel:
        candidate = beatmap_dir / background_rel.replace("\\", "/")
        if candidate.is_file():
            return candidate

    images = [
        path
        for path in sorted(beatmap_dir.iterdir())
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    if not images:
        return None
    return max(images, key=lambda item: item.stat().st_size)


def find_matching_beatmap_dir(video_path: Path, songs_dir: Path | None) -> Path | None:
    """Find the closest matching osu! Songs folder for an exported video filename."""
    if songs_dir is None or not songs_dir.is_dir():
        return None

    query = normalize_query(video_path.stem)
    if not query or query.startswith("danser "):
        return None

    query_tokens = set(query.split())
    best_score = 0.0
    best_dir: Path | None = None

    for candidate in songs_dir.iterdir():
        if not candidate.is_dir():
            continue
        score = _score_folder_match(query, query_tokens, candidate.name)
        if score > best_score:
            best_score = score
            best_dir = candidate

    return best_dir if best_score >= 0.62 else None


def _score_folder_match(query: str, query_tokens: set[str], folder_name: str) -> float:
    normalized = normalize_query(folder_name)
    if not normalized:
        return 0.0
    if normalized == query:
        return 1.0

    seq_ratio = SequenceMatcher(None, query, normalized).ratio()
    folder_tokens = set(normalized.split())
    overlap = len(query_tokens & folder_tokens) / max(1, len(query_tokens))
    return 0.55 * seq_ratio + 0.45 * overlap


def resolve_track_metadata(
    video_path: Path,
    songs_dir: Path | None = None,
    beatmap_dir: Path | None = None,
    title_override: str | None = None,
    artist_override: str | None = None,
    cover_override: Path | None = None,
    audio_override: Path | None = None,
) -> TrackMetadata:
    """Resolve song title, artist, cover art, and optional clean audio."""
    resolved_dir = beatmap_dir or find_matching_beatmap_dir(video_path, songs_dir)
    base = _metadata_from_dir(resolved_dir) if resolved_dir else None

    if base is None:
        inferred_artist, inferred_title = split_artist_title(video_path.stem)
        base = TrackMetadata(title=inferred_title, artist=inferred_artist)

    return TrackMetadata(
        title=title_override if title_override is not None else base.title,
        artist=artist_override if artist_override is not None else base.artist,
        cover_path=cover_override if cover_override is not None else base.cover_path,
        beatmap_dir=resolved_dir or base.beatmap_dir,
        clean_audio_path=audio_override if audio_override is not None else base.clean_audio_path,
        stats=base.stats,
    )


def _metadata_from_dir(beatmap_dir: Path) -> TrackMetadata | None:
    if not beatmap_dir.is_dir():
        return None
    osu_files = sorted(beatmap_dir.glob("*.osu"))
    if not osu_files:
        return None
    return parse_osu_file(osu_files[0])
