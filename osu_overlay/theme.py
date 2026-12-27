"""Cover artwork processing, color extraction, and typography helpers."""

from __future__ import annotations

import colorsys
import math
from pathlib import Path

import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BeatmapStats

DEFAULT_ACCENT_RGB = (255, 92, 152)

_BUNDLED_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_USER_FONTS_DIR = Path.home() / ".local" / "share" / "fonts"

_BOLD_FONT_CANDIDATES = (
    _USER_FONTS_DIR / "SpotifyMix-Bold.ttf",
    _USER_FONTS_DIR / "SpotifyMix-ExtraBold.ttf",
    _USER_FONTS_DIR / "CircularStd-Bold.ttf",
    _BUNDLED_FONTS_DIR / "PlusJakartaSans-ExtraBold.ttf",
    _BUNDLED_FONTS_DIR / "PlusJakartaSans-Bold.ttf",
    Path("/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-ExtraBold.otf"),
    Path("/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-Bold.otf"),
    Path("/usr/share/fonts/redhat/RedHatDisplay-Bold.otf"),
    Path("/usr/share/fonts/rsms-inter-fonts/InterDisplay-Bold.ttf"),
    Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"),
)
_MEDIUM_FONT_CANDIDATES = (
    _USER_FONTS_DIR / "SpotifyMix-Medium.ttf",
    _USER_FONTS_DIR / "SpotifyMix-Regular.ttf",
    _USER_FONTS_DIR / "CircularStd-Book.ttf",
    _BUNDLED_FONTS_DIR / "PlusJakartaSans-Medium.ttf",
    Path("/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-Medium.otf"),
    Path("/usr/share/fonts/redhat/RedHatDisplay-Medium.otf"),
    Path("/usr/share/fonts/rsms-inter-fonts/InterDisplay-Medium.ttf"),
    Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"),
)
_CJK_FONT_CANDIDATES = (
    Path("/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc"),
    Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc"),
)


def pil_to_cairo_surface(image: Image.Image) -> cairo.ImageSurface:
    """Convert an RGBA Pillow image into a premultiplied ARGB32 cairo surface."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0

    # Cairo FORMAT_ARGB32 on little-endian stores premultiplied B, G, R, A bytes.
    bgra = np.empty_like(rgba)
    bgra[:, :, 0] = np.clip(rgba[:, :, 2] * alpha[:, :, 0], 0, 255).astype(np.uint8)
    bgra[:, :, 1] = np.clip(rgba[:, :, 1] * alpha[:, :, 0], 0, 255).astype(np.uint8)
    bgra[:, :, 2] = np.clip(rgba[:, :, 0] * alpha[:, :, 0], 0, 255).astype(np.uint8)
    bgra[:, :, 3] = rgba[:, :, 3]

    height, width = bgra.shape[:2]
    data = bytearray(bgra.tobytes())
    return cairo.ImageSurface.create_for_data(data, cairo.FORMAT_ARGB32, width, height)


def load_square_cover(cover_path: Path | None, size: int) -> Image.Image:
    """Load and center-crop a cover image into a square RGBA image."""
    if cover_path is None or not cover_path.is_file():
        return _create_fallback_cover(size)

    with Image.open(cover_path) as raw:
        img = raw.convert("RGBA")
        width, height = img.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        cropped = img.crop((left, top, left + side, top + side))
        return cropped.resize((size, size), Image.Resampling.LANCZOS)


def _create_fallback_cover(size: int) -> Image.Image:
    """Generate a dark moody gradient cover when no artwork file is available."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(1, size - 1)
    r = np.clip(35 + 145 * xx * (1.0 - 0.4 * yy), 0, 255).astype(np.uint8)
    g = np.clip(28 + 52 * (1.0 - xx) + 45 * yy, 0, 255).astype(np.uint8)
    b = np.clip(58 + 135 * yy, 0, 255).astype(np.uint8)
    a = np.full((size, size), 255, dtype=np.uint8)
    return Image.fromarray(np.stack([r, g, b, a], axis=-1), mode="RGBA")


def extract_accent_color(cover_image: Image.Image) -> tuple[int, int, int]:
    """Extract a vibrant, readable accent color from the cover artwork."""
    small = cover_image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.float32).reshape(-1, 3) / 255.0

    best_score = -1.0
    best_rgb = DEFAULT_ACCENT_RGB

    for pixel in pixels[::4]:
        hue, sat, val = colorsys.rgb_to_hsv(float(pixel[0]), float(pixel[1]), float(pixel[2]))
        if val < 0.22 or sat < 0.20:
            continue
        score = sat * 1.4 + val * 0.6
        if score > best_score:
            best_score = score
            boosted = colorsys.hsv_to_rgb(hue, min(0.88, max(0.58, sat)), min(0.98, max(0.76, val)))
            best_rgb = tuple(int(round(channel * 255)) for channel in boosted)

    return best_rgb


def _contains_cjk(text: str) -> bool:
    return any("\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in text)


def load_font(size: int, *, bold: bool = False, text: str = "") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the best available TrueType/OpenType font for the given text."""
    candidates = list(_CJK_FONT_CANDIDATES) if _contains_cjk(text) else []
    candidates.extend(_BOLD_FONT_CANDIDATES if bold else _MEDIUM_FONT_CANDIDATES)
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _build_intro_stat_pills(stats: BeatmapStats) -> list[tuple[str, bool, bool]]:
    """Build (text, is_star, is_accent) pills for the intro beatmap details row."""
    pills: list[tuple[str, bool, bool]] = []
    if stats.stars is not None:
        pills.append((f"{stats.stars:.2f}", True, True))
    bpm_label = stats.format_bpm()
    if bpm_label:
        pills.append((bpm_label, False, False))
    if stats.ar is not None:
        pills.append((f"AR {stats.ar:g}", False, False))
    if stats.cs is not None:
        pills.append((f"CS {stats.cs:g}", False, False))
    if stats.od is not None:
        pills.append((f"OD {stats.od:g}", False, False))
    if stats.mods:
        pills.append((f"+{''.join(stats.mods)}", False, True))
    return pills


def _draw_star_icon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    outer_r: float,
    fill: tuple[int, int, int, int],
) -> None:
    inner_r = outer_r * 0.44
    points: list[tuple[float, float]] = []
    for i in range(10):
        angle = -math.pi * 0.5 + i * (math.pi / 5.0)
        r = outer_r if i % 2 == 0 else inner_r
        points.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r))
    draw.polygon(points, fill=fill)


def render_title_card_surface(
    title: str,
    artist: str,
    accent_rgb: tuple[int, int, int],
    max_width: int,
    scale: float,
    stats: BeatmapStats | None = None,
) -> cairo.ImageSurface:
    """Pre-render crisp title + artist typography and optional beatmap stats strip."""
    title_font = load_font(max(16, int(round(44 * scale))), bold=True, text=title)
    artist_font = load_font(max(12, int(round(24 * scale))), bold=False, text=artist)
    meta_font = load_font(max(11, int(round(18 * scale))), bold=False, text=(stats.difficulty if stats else ""))
    pill_font = load_font(max(11, int(round(16 * scale))), bold=True, text="BPM 190 AR 9.2")

    safe_title = _truncate_to_width(title or "Untitled", title_font, max_width - int(48 * scale))
    safe_artist = _truncate_to_width(artist, artist_font, max_width - int(48 * scale)) if artist else ""

    pad_x = int(28 * scale)
    pad_y = int(16 * scale)
    title_bbox = title_font.getbbox(safe_title)
    title_w = title_bbox[2] - title_bbox[0]
    title_h = title_bbox[3] - title_bbox[1]

    artist_w = artist_h = 0
    gap = int(10 * scale) if safe_artist else 0
    if safe_artist:
        artist_bbox = artist_font.getbbox(safe_artist)
        artist_w = artist_bbox[2] - artist_bbox[0]
        artist_h = artist_bbox[3] - artist_bbox[1]

    accent_bar_h = max(3, int(round(4 * scale)))
    accent_gap = int(13 * scale)

    # Optional expanded beatmap stats below the accent divider.
    diff_line = ""
    diff_w = diff_h = diff_gap = 0
    pills: list[tuple[str, bool, bool]] = []
    pill_metrics: list[tuple[str, bool, bool, int, tuple[int, int, int, int]]] = []
    pill_row_w = pill_h = pill_gap_y = 0
    pill_gap_x = int(10 * scale)
    pill_pad_x = int(12 * scale)
    star_w = int(16 * scale)

    if stats is not None:
        parts = [p for p in (f"[{stats.difficulty}]" if stats.difficulty else "", f"by {stats.mapper}" if stats.mapper else "") if p]
        if parts:
            diff_line = _truncate_to_width("  ·  ".join(parts), meta_font, max_width - int(48 * scale))
            db = meta_font.getbbox(diff_line)
            diff_w = db[2] - db[0]
            diff_h = db[3] - db[1]
            diff_gap = int(12 * scale)

        pills = _build_intro_stat_pills(stats)
        if pills:
            pill_h = int(29 * scale)
            pill_gap_y = int(10 * scale)
            for label, is_star, is_accent in pills:
                bb = pill_font.getbbox(label)
                tw = bb[2] - bb[0]
                pw = tw + pill_pad_x * 2 + (star_w if is_star else 0)
                pill_metrics.append((label, is_star, is_accent, pw, bb))
            pill_row_w = sum(m[3] for m in pill_metrics) + pill_gap_x * max(0, len(pill_metrics) - 1)

    content_w = max(title_w, artist_w, diff_w, pill_row_w)
    width = min(max_width, content_w + pad_x * 2)
    height = (
        pad_y * 2
        + title_h
        + gap
        + artist_h
        + accent_gap
        + accent_bar_h
        + diff_gap
        + diff_h
        + pill_gap_y
        + pill_h
        + int(8 * scale)
    )
    image = Image.new("RGBA", (max(4, width), max(4, height)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    shadow_offset = max(2, int(round(3 * scale)))
    title_x = (width - title_w) // 2
    title_y = pad_y - title_bbox[1]
    draw.text((title_x + shadow_offset, title_y + shadow_offset), safe_title, font=title_font, fill=(0, 0, 0, 175))
    draw.text((title_x, title_y), safe_title, font=title_font, fill=(255, 255, 255, 250))

    cursor_y = pad_y + title_h + gap
    if safe_artist:
        artist_bbox = artist_font.getbbox(safe_artist)
        artist_x = (width - artist_w) // 2
        artist_y = cursor_y - artist_bbox[1]
        draw.text((artist_x + shadow_offset, artist_y + shadow_offset), safe_artist, font=artist_font, fill=(0, 0, 0, 165))
        draw.text((artist_x, artist_y), safe_artist, font=artist_font, fill=(224, 230, 240, 225))
        cursor_y += artist_h

    pill_w = min(int(120 * scale), max(int(56 * scale), width // 4))
    pill_x0 = (width - pill_w) // 2
    pill_y0 = cursor_y + accent_gap
    draw.rounded_rectangle(
        (pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + accent_bar_h),
        radius=accent_bar_h // 2,
        fill=(*accent_rgb, 230),
    )
    cursor_y = pill_y0 + accent_bar_h

    if diff_line:
        db = meta_font.getbbox(diff_line)
        dx = (width - diff_w) // 2
        dy = cursor_y + diff_gap - db[1]
        draw.text((dx + 2, dy + 2), diff_line, font=meta_font, fill=(0, 0, 0, 170))
        draw.text((dx, dy), diff_line, font=meta_font, fill=(214, 222, 236, 220))
        cursor_y += diff_gap + diff_h

    if pill_metrics:
        accent_light = tuple(min(255, int(c * 0.55 + 115)) for c in accent_rgb)
        row_y = cursor_y + pill_gap_y
        cur_x = (width - pill_row_w) // 2
        pill_r = pill_h // 2

        for label, is_star, is_accent, pw, bb in pill_metrics:
            fill_rgba = (*accent_rgb, 56) if is_accent else (10, 14, 22, 168)
            outline_rgba = (*accent_light, 180) if is_accent else (*accent_rgb, 115)
            draw.rounded_rectangle(
                (cur_x, row_y, cur_x + pw, row_y + pill_h),
                radius=pill_r,
                fill=fill_rgba,
                outline=outline_rgba,
                width=max(1, int(round(1.3 * scale))),
            )
            tx = cur_x + pill_pad_x
            if is_star:
                _draw_star_icon(
                    draw,
                    cx=tx + star_w * 0.36,
                    cy=row_y + pill_h * 0.50,
                    outer_r=5.8 * scale,
                    fill=(*accent_light, 250),
                )
                tx += star_w
            th = bb[3] - bb[1]
            ty = row_y + (pill_h - th) // 2 - bb[1]
            text_color = (255, 255, 255, 250) if is_accent else (232, 238, 248, 238)
            draw.text((tx, ty), label, font=pill_font, fill=text_color)
            cur_x += pw + pill_gap_x

    return pil_to_cairo_surface(image)


def render_docked_stars_surface(
    stars: float,
    accent_rgb: tuple[int, int, int],
    scale: float,
) -> cairo.ImageSurface | None:
    """Pre-render the compact star-rating card (e.g. '★ 6.56') shown above the docked vinyl."""
    if stars <= 0.0:
        return None

    label = f"{stars:.2f}"
    font = load_font(max(12, int(round(19 * scale))), bold=True, text=label)
    accent_light = tuple(min(255, int(c * 0.55 + 115)) for c in accent_rgb)
    pad_x = int(14 * scale)
    star_w = int(19 * scale)
    pill_h = int(34 * scale)
    shadow_pad = int(6 * scale)

    bb = font.getbbox(label)
    text_w = bb[2] - bb[0]
    text_h = bb[3] - bb[1]
    width = text_w + pad_x * 2 + star_w

    img_w = max(8, width + shadow_pad * 2)
    img_h = max(8, pill_h + shadow_pad * 2)
    image = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    x0 = shadow_pad
    y0 = shadow_pad
    radius = pill_h // 2

    # Soft shadow + dark glass capsule tinted subtly with the cover accent.
    draw.rounded_rectangle(
        (x0, y0 + int(2 * scale), x0 + width, y0 + pill_h + int(2 * scale)),
        radius=radius,
        fill=(0, 0, 0, 130),
    )
    draw.rounded_rectangle(
        (x0, y0, x0 + width, y0 + pill_h),
        radius=radius,
        fill=(10, 14, 22, 178),
    )
    draw.rounded_rectangle(
        (x0, y0, x0 + width, y0 + pill_h),
        radius=radius,
        fill=(*accent_rgb, 56),
        outline=(*accent_light, 185),
        width=max(1, int(round(1.4 * scale))),
    )

    cy = y0 + pill_h * 0.5
    tx = x0 + pad_x
    _draw_star_icon(draw, cx=tx + star_w * 0.36, cy=cy, outer_r=6.8 * scale, fill=(*accent_light, 252))
    tx += star_w
    ty = int(round(cy - text_h * 0.5 - bb[1]))
    draw.text((tx, ty), label, font=font, fill=(255, 255, 255, 252))
    return pil_to_cairo_surface(image)


def render_lyric_line_surface(
    text: str,
    accent_rgb: tuple[int, int, int],
    max_width: int,
    scale: float,
) -> cairo.ImageSurface:
    """Pre-render a minimalist single-line lyric with clean shadow and subtle accent glow."""
    font = load_font(max(16, int(round(32 * scale))), bold=True, text=text)
    safe_text = _truncate_to_width(text.strip(), font, max_width - int(40 * scale))
    bbox = font.getbbox(safe_text)
    text_w = max(2, bbox[2] - bbox[0])
    text_h = max(2, bbox[3] - bbox[1])

    pad_x = int(24 * scale)
    pad_y = int(14 * scale)
    width = text_w + pad_x * 2
    height = text_h + pad_y * 2

    image = Image.new("RGBA", (max(4, width), max(4, height)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    tx = pad_x - bbox[0]
    ty = pad_y - bbox[1]
    off = max(2, int(round(2.5 * scale)))

    # Soft outer dark halo + crisp shadow so text stays readable over any beatmap background.
    for dx, dy in ((-off, 0), (off, 0), (0, -off), (0, off), (off, off)):
        draw.text((tx + dx, ty + dy), safe_text, font=font, fill=(0, 0, 0, 125))
    draw.text((tx, ty + off), safe_text, font=font, fill=(0, 0, 0, 195))
    # Subtle accent underline dot-glow tint on the bottom edge of the text.
    draw.text((tx, ty + 1), safe_text, font=font, fill=(*accent_rgb, 65))
    draw.text((tx, ty), safe_text, font=font, fill=(255, 255, 255, 248))
    return pil_to_cairo_surface(image)


def render_key_glyph_surface(
    label: str,
    color_rgba: tuple[int, int, int, int],
    font_size: int,
) -> cairo.ImageSurface:
    """Pre-render a crisp centered key glyph (e.g. Z or X) for the piano keys."""
    font = load_font(max(12, font_size), bold=True, text=label)
    bbox = font.getbbox(label)
    text_w = max(2, bbox[2] - bbox[0])
    text_h = max(2, bbox[3] - bbox[1])
    pad = max(4, font_size // 4)
    width = text_w + pad * 2
    height = text_h + pad * 2

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((pad - bbox[0], pad - bbox[1]), label, font=font, fill=color_rgba)
    return pil_to_cairo_surface(image)


def _truncate_to_width(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_px: int,
) -> str:
    if not text:
        return ""
    bbox = font.getbbox(text)
    if (bbox[2] - bbox[0]) <= max_px:
        return text

    trimmed = text
    while len(trimmed) > 3:
        trimmed = trimmed[:-1]
        candidate = f"{trimmed.rstrip()}..."
        cand_bbox = font.getbbox(candidate)
        if (cand_bbox[2] - cand_bbox[0]) <= max_px:
            return candidate
    return "..."
