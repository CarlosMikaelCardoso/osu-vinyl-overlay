"""High-speed pycairo vector renderer for vinyl intro, spectrum bars, and bass pulses."""

from __future__ import annotations

from bisect import bisect_right
import colorsys
from dataclasses import dataclass
import math

import cairo
import numpy as np
from PIL import Image

from .config import OverlayConfig, TrackMetadata
from .lyrics import LyricTrack
from .replay import KeyPressTrack
from .theme import (
    extract_accent_color,
    load_square_cover,
    pil_to_cairo_surface,
    render_docked_stars_surface,
    render_key_glyph_surface,
    render_lyric_line_surface,
    render_title_card_surface,
)


@dataclass(frozen=True)
class FrameLayout:
    """Computed animation state for a single video frame."""

    cover_cx: float
    cover_cy: float
    vinyl_cx: float
    vinyl_cy: float
    assembly_scale: float
    assembly_alpha: float
    vinyl_angle_rad: float
    scrim_alpha: float
    title_alpha: float
    title_y_offset: float
    dock_progress: float


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _lerp(start: float, end: float, t: float) -> float:
    return start + (end - start) * t


def _ease_out_cubic(t: float) -> float:
    t = _clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out_cubic(t: float) -> float:
    t = _clamp01(t)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def compute_frame_layout(
    timestamp: float,
    width: int,
    height: int,
    config: OverlayConfig,
    *,
    has_piano: bool = False,
    has_map_stats: bool = False,
) -> FrameLayout:
    """Compute exact vinyl, cover, scrim, and title positions for a timestamp."""
    scale = height / 1080.0
    cover_size = 340.0 * scale

    enter_t = _ease_out_cubic(timestamp / 0.65)
    scrim_in = _ease_out_cubic(timestamp / 0.35)

    trans_start = max(0.7, config.intro_duration)
    trans_dur = max(0.25, config.transition_duration)
    raw_dock = _clamp01((timestamp - trans_start) / trans_dur)
    dock_p = _ease_in_out_cubic(raw_dock)

    # Center hero layout: slightly higher when intro beatmap stat pills appear below title.
    intro_cx = width * 0.50 - 38.0 * scale
    intro_cy = height * (0.37 if has_map_stats else 0.42) + (1.0 - enter_t) * 28.0 * scale

    dock_scale = 0.66 if has_piano else 0.70
    dock_edge_inset = 38.0 * scale
    dock_cx = (width - dock_edge_inset) if config.dock_side == "right" else dock_edge_inset
    dock_cy = height * (0.42 if has_piano else 0.50)

    assembly_scale = _lerp(0.88 + 0.12 * enter_t, dock_scale, dock_p)
    cover_cx = _lerp(intro_cx, dock_cx, dock_p)
    cover_cy = _lerp(intro_cy, dock_cy, dock_p)

    # Vinyl slides out to the right on entrance; when docking on the right edge,
    # it glides behind the sleeve to peek out toward the playfield side.
    intro_vinyl_dir = 1.0
    dock_vinyl_dir = -1.0 if config.dock_side == "right" else 1.0
    peek_ratio = 0.46 * _ease_out_cubic((timestamp - 0.10) / 0.70)
    vinyl_offset_x = _lerp(intro_vinyl_dir, dock_vinyl_dir, dock_p) * peek_ratio * cover_size * assembly_scale

    scrim_out = 1.0 - _ease_out_cubic(min(1.0, raw_dock * 1.15))
    scrim_alpha = scrim_in * scrim_out

    title_in = _ease_out_cubic((timestamp - 0.18) / 0.55)
    title_out = 1.0 - _ease_out_cubic(min(1.0, raw_dock * 2.2))
    title_alpha = title_in * title_out
    title_y_offset = (1.0 - title_in) * 18.0 * scale - raw_dock * 12.0 * scale

    vinyl_angle_rad = (timestamp * config.vinyl_rpm / 60.0) * math.tau

    return FrameLayout(
        cover_cx=cover_cx,
        cover_cy=cover_cy,
        vinyl_cx=cover_cx + vinyl_offset_x,
        vinyl_cy=cover_cy,
        assembly_scale=assembly_scale,
        assembly_alpha=enter_t,
        vinyl_angle_rad=vinyl_angle_rad,
        scrim_alpha=scrim_alpha,
        title_alpha=title_alpha,
        title_y_offset=title_y_offset,
        dock_progress=dock_p,
    )


class OverlayRenderer:
    """Stateful high-speed pycairo renderer producing premultiplied BGRA frames."""

    def __init__(
        self,
        width: int,
        height: int,
        metadata: TrackMetadata,
        config: OverlayConfig,
        fps: float = 60.0,
        key_track: KeyPressTrack | None = None,
        lyric_track: LyricTrack | None = None,
        overlay_fade_end: float | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.config = config
        self.fps = max(1.0, fps)
        self.scale = height / 1080.0
        self.key_track = key_track if (config.show_piano_keys and key_track is not None) else None
        self.lyric_track = lyric_track
        self.overlay_fade_end = overlay_fade_end

        self.cover_size = int(round(340 * self.scale))
        self.disc_size = int(round(330 * self.scale))

        cover_img = load_square_cover(metadata.cover_path, self.cover_size)
        accent_rgb = config.accent_color or extract_accent_color(cover_img)
        self._accent_rgb = accent_rgb
        self.accent = tuple(channel / 255.0 for channel in accent_rgb)
        self.accent_light = tuple(min(1.0, c * 0.55 + 0.45) for c in self.accent)
        self.accent_alt = _shift_hue_rgb(self.accent, 0.08)

        self._cover_surface = self._build_cover_surface(cover_img)
        self._vinyl_surface = self._build_vinyl_surface(cover_img)
        self._vinyl_sheen = self._build_vinyl_sheen_surface()
        self._scrim_surface = self._build_scrim_surface()
        self._corner_radius = int(round(560 * self.scale))
        self._corner_glow_primary = self._build_corner_glow_surface(self.accent)
        self._corner_glow_light = self._build_corner_glow_surface(self.accent_light)
        active_stats = metadata.stats if config.show_map_stats else None
        self._has_map_stats = active_stats is not None
        self._title_surface = render_title_card_surface(
            title=metadata.title,
            artist=metadata.artist,
            accent_rgb=accent_rgb,
            max_width=int(width * 0.72),
            scale=self.scale,
            stats=active_stats,
        )
        self._docked_stars_surface = (
            render_docked_stars_surface(
                stars=active_stats.stars,
                accent_rgb=accent_rgb,
                scale=self.scale,
            )
            if active_stats is not None and active_stats.stars is not None
            else None
        )

        key_font_px = max(14, int(round(26 * self.scale)))
        self._glyph_z_dark = render_key_glyph_surface("Z", (20, 24, 34, 245), key_font_px)
        self._glyph_x_dark = render_key_glyph_surface("X", (20, 24, 34, 245), key_font_px)
        self._glyph_z_light = render_key_glyph_surface("Z", (255, 255, 255, 255), key_font_px)
        self._glyph_x_light = render_key_glyph_surface("X", (255, 255, 255, 255), key_font_px)
        self._z_starts = [interval[0] for interval in self.key_track.z_intervals] if self.key_track else []
        self._x_starts = [interval[0] for interval in self.key_track.x_intervals] if self.key_track else []
        self._key_press_anim = [0.0, 0.0]

        self._lyric_starts = [line.start for line in self.lyric_track.lines] if self.lyric_track else []
        self._cached_lyric_idx: int = -1
        self._cached_lyric_surface: cairo.ImageSurface | None = None

        self._surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        self._ctx = cairo.Context(self._surface)
        self._peaks = np.zeros(config.bar_count, dtype=np.float32)
        self._peak_vel = np.zeros(config.bar_count, dtype=np.float32)
        self._peak_hold = np.zeros(config.bar_count, dtype=np.float32)
        self._corner_levels = np.zeros(4, dtype=np.float32)

    def render_frame(self, timestamp: float, bars: np.ndarray, pulse: float) -> memoryview:
        """Render one overlay frame and return its BGRA premultiplied buffer."""
        ctx = self._ctx
        self._clear_canvas(ctx)

        outro_alpha = self._compute_outro_alpha(timestamp)
        if outro_alpha <= 0.002:
            self._surface.flush()
            return self._surface.get_data()

        layout = compute_frame_layout(
            timestamp,
            self.width,
            self.height,
            self.config,
            has_piano=(self.key_track is not None),
            has_map_stats=self._has_map_stats,
        )
        effective_pulse = _clamp01(float(pulse) * max(0.0, self.config.pulse_strength))

        if layout.scrim_alpha > 0.002:
            self._draw_intro_scrim(ctx, layout.scrim_alpha)

        self._draw_corner_light_pulses(ctx, bars, effective_pulse)
        self._draw_bottom_ambient_glow(ctx, effective_pulse, layout.dock_progress)
        self._draw_spectrum_bars(ctx, bars, effective_pulse, layout.dock_progress)
        if self.lyric_track is not None:
            self._draw_dynamic_lyrics(ctx, timestamp, layout.dock_progress)
        self._draw_vinyl_and_cover(ctx, layout, effective_pulse)

        if self.key_track is not None and layout.dock_progress > 0.20:
            self._draw_piano_keys(ctx, timestamp, layout.dock_progress)

        if self._docked_stars_surface is not None and layout.dock_progress > 0.55:
            self._draw_docked_stars(ctx, layout)

        if layout.title_alpha > 0.002:
            self._draw_title_card(ctx, layout)

        if outro_alpha < 0.999:
            ctx.save()
            ctx.set_operator(cairo.OPERATOR_DEST_IN)
            ctx.set_source_rgba(0.0, 0.0, 0.0, outro_alpha)
            ctx.paint()
            ctx.restore()

        self._surface.flush()
        return self._surface.get_data()

    def _compute_outro_alpha(self, timestamp: float) -> float:
        if self.overlay_fade_end is None:
            return 1.0
        if timestamp >= self.overlay_fade_end:
            return 0.0
        fade_dur = max(0.35, self.config.fade_out)
        fade_start = self.overlay_fade_end - fade_dur
        if timestamp <= fade_start:
            return 1.0
        return _ease_in_out_cubic((self.overlay_fade_end - timestamp) / fade_dur)

    def _clear_canvas(self, ctx: cairo.Context) -> None:
        ctx.save()
        ctx.set_operator(cairo.OPERATOR_CLEAR)
        ctx.paint()
        ctx.restore()

    def _draw_intro_scrim(self, ctx: cairo.Context, alpha: float) -> None:
        ctx.save()
        ctx.set_source_surface(self._scrim_surface, 0.0, 0.0)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

    def _build_scrim_surface(self) -> cairo.ImageSurface:
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, self.width, self.height)
        ctx = cairo.Context(surface)
        cx, cy = self.width * 0.5, self.height * 0.45
        outer_r = math.hypot(self.width * 0.55, self.height * 0.55)
        grad = cairo.RadialGradient(cx, cy, 20.0 * self.scale, cx, cy, outer_r)
        grad.add_color_stop_rgba(0.0, 0.03, 0.04, 0.07, 0.56)
        grad.add_color_stop_rgba(1.0, 0.02, 0.02, 0.05, 0.78)
        ctx.set_source(grad)
        ctx.rectangle(0, 0, self.width, self.height)
        ctx.fill()
        surface.flush()
        return surface

    def _build_corner_glow_surface(self, color: tuple[float, float, float]) -> cairo.ImageSurface:
        """Pre-render one quadrant radial glow anchored at (0, 0) for fast 4-corner pulsing."""
        radius = max(16, self._corner_radius)
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, radius, radius)
        ctx = cairo.Context(surface)
        r, g, b = color
        grad = cairo.RadialGradient(0.0, 0.0, radius * 0.05, 0.0, 0.0, float(radius))
        grad.add_color_stop_rgba(0.0, r, g, b, 0.96)
        grad.add_color_stop_rgba(0.38, r, g, b, 0.56)
        grad.add_color_stop_rgba(0.72, r, g, b, 0.20)
        grad.add_color_stop_rgba(1.0, r, g, b, 0.0)
        ctx.set_source(grad)
        ctx.rectangle(0.0, 0.0, radius, radius)
        ctx.fill()
        surface.flush()
        return surface

    def _draw_corner_light_pulses(
        self,
        ctx: cairo.Context,
        bars: np.ndarray,
        pulse: float,
    ) -> None:
        strength = max(0.0, self.config.pulse_strength)
        if strength <= 1e-4 or len(bars) == 0:
            return

        # Map 4 frequency bands (bass, low-mid, high-mid, treble) + bass pulse to the 4 corners.
        splits = np.array_split(bars, 4)
        band_energy = np.array([float(seg.mean()) if seg.size else 0.0 for seg in splits], dtype=np.float32)
        targets = np.clip(
            np.array(
                [
                    0.52 * band_energy[2] + 0.58 * pulse,  # top-left (high-mids)
                    0.58 * band_energy[3] + 0.52 * pulse,  # top-right (treble shimmer)
                    0.48 * band_energy[0] + 0.62 * pulse,  # bottom-left (bass)
                    0.52 * band_energy[1] + 0.58 * pulse,  # bottom-right (low-mids)
                ],
                dtype=np.float32,
            ),
            0.0,
            1.0,
        )

        # Smooth atmospheric breathing (responsive swell, lush decay).
        dt_scale = 60.0 / self.fps
        up = 1.0 - (1.0 - 0.44) ** dt_scale
        down = 1.0 - (1.0 - 0.16) ** dt_scale
        coeff = np.where(targets >= self._corner_levels, up, down)
        self._corner_levels = self._corner_levels + coeff * (targets - self._corner_levels)

        corners = (
            (0.0, 0.0, 1.0, 1.0, self._corner_glow_light),                     # top-left
            (float(self.width), 0.0, -1.0, 1.0, self._corner_glow_light),      # top-right
            (0.0, float(self.height), 1.0, -1.0, self._corner_glow_primary),   # bottom-left
            (float(self.width), float(self.height), -1.0, -1.0, self._corner_glow_primary),  # bottom-right
        )

        for idx, (ox, oy, sx, sy, glow_surface) in enumerate(corners):
            level = float(self._corner_levels[idx])
            alpha = min(0.56, (0.07 + 0.42 * level) * strength)
            if alpha <= 0.002:
                continue
            glow_scale = 0.88 + 0.34 * level
            ctx.save()
            ctx.translate(ox, oy)
            ctx.scale(sx * glow_scale, sy * glow_scale)
            ctx.set_source_surface(glow_surface, 0.0, 0.0)
            ctx.paint_with_alpha(alpha)
            ctx.restore()

    def _draw_bottom_ambient_glow(
        self,
        ctx: cairo.Context,
        pulse: float,
        dock_progress: float,
    ) -> None:
        glow_h = (135.0 + 45.0 * pulse) * self.scale
        y0 = self.height - glow_h
        r, g, b = self.accent
        base_alpha = _lerp(0.18, 0.08, dock_progress) + 0.16 * pulse

        grad = cairo.LinearGradient(0, self.height, 0, y0)
        grad.add_color_stop_rgba(0.0, r, g, b, min(0.45, base_alpha))
        grad.add_color_stop_rgba(0.55, r, g, b, min(0.20, base_alpha * 0.35))
        grad.add_color_stop_rgba(1.0, r, g, b, 0.0)
        ctx.set_source(grad)
        ctx.rectangle(0, y0, self.width, glow_h)
        ctx.fill()

    def _draw_spectrum_bars(
        self,
        ctx: cairo.Context,
        bars: np.ndarray,
        pulse: float,
        dock_progress: float,
    ) -> None:
        count = len(bars)
        if count == 0:
            return

        # Gravity-based peak cap physics: brief hang time at the top, then smooth accelerating drop.
        dt_scale = 60.0 / self.fps
        rising = bars >= self._peaks
        self._peaks = np.where(rising, bars, self._peaks)
        self._peak_vel = np.where(rising, 0.0, self._peak_vel)
        self._peak_hold = np.where(rising, 4.0, np.maximum(0.0, self._peak_hold - dt_scale))

        falling = (~rising) & (self._peak_hold <= 0.0)
        self._peak_vel = np.where(falling, self._peak_vel + 0.0022 * dt_scale, self._peak_vel)
        self._peaks = np.where(falling, np.maximum(bars, self._peaks - self._peak_vel * dt_scale), self._peaks)
        self._peaks = np.maximum(0.0, self._peaks)

        margin_x = 64.0 * self.scale
        span_w = self.width - 2.0 * margin_x
        slot_w = span_w / count
        bar_w = max(4.0 * self.scale, slot_w * 0.72)

        bottom_y = self.height - 8.0 * self.scale
        max_h = _lerp(182.0, 142.0, dock_progress) * self.scale * (1.0 + 0.11 * pulse)
        min_h = 6.0 * self.scale

        r, g, b = self.accent
        lr, lg, lb = self.accent_light
        bar_alpha_base = _lerp(0.90, 0.76, dock_progress) + 0.12 * pulse

        for idx in range(count):
            val = float(bars[idx])
            peak = float(self._peaks[idx])
            x = margin_x + idx * slot_w + (slot_w - bar_w) * 0.5
            bar_h = min_h + val * max_h
            y = bottom_y - bar_h

            # Gently soften bars over HUD areas (bottom-left combo and bottom-center UR bar) during gameplay.
            norm_pos = (idx + 0.5) / count
            center_dist = abs(norm_pos - 0.5)
            ur_soften = 1.0 - (0.34 * dock_progress * max(0.0, 1.0 - center_dist / 0.11))
            combo_soften = 1.0 - (0.46 * dock_progress * max(0.0, 1.0 - norm_pos / 0.12))
            alpha = min(0.96, bar_alpha_base * ur_soften * combo_soften)

            grad = cairo.LinearGradient(x, bottom_y, x, y)
            grad.add_color_stop_rgba(0.0, r * 0.85, g * 0.85, b * 0.85, alpha * 0.56)
            grad.add_color_stop_rgba(0.62, r, g, b, alpha * 0.92)
            grad.add_color_stop_rgba(1.0, lr, lg, lb, alpha)
            ctx.set_source(grad)
            ctx.rectangle(x, y, bar_w, bar_h)
            ctx.fill()

            # Crisp rectangular bouncing peak cap line.
            if peak > 0.05:
                peak_h = max(3.0 * self.scale, 4.0 * self.scale)
                peak_y = bottom_y - (min_h + peak * max_h) - 6.0 * self.scale
                ctx.set_source_rgba(lr, lg, lb, min(0.98, alpha * 0.96))
                ctx.rectangle(x, peak_y, bar_w, peak_h)
                ctx.fill()

    def _draw_vinyl_and_cover(
        self,
        ctx: cairo.Context,
        layout: FrameLayout,
        pulse: float,
    ) -> None:
        pulse_scale = 1.0 + 0.045 * pulse
        effective_scale = layout.assembly_scale * pulse_scale
        alpha = layout.assembly_alpha

        # 1. Accent radial halo pulsing behind the vinyl/cover pair.
        halo_cx = (layout.cover_cx + layout.vinyl_cx) * 0.5
        halo_cy = layout.cover_cy
        halo_r = (250.0 + 72.0 * pulse) * self.scale * effective_scale
        r, g, b = self.accent
        halo_alpha = (0.16 + 0.30 * pulse) * alpha
        halo = cairo.RadialGradient(halo_cx, halo_cy, halo_r * 0.12, halo_cx, halo_cy, halo_r)
        halo.add_color_stop_rgba(0.0, r, g, b, halo_alpha)
        halo.add_color_stop_rgba(0.6, r, g, b, halo_alpha * 0.35)
        halo.add_color_stop_rgba(1.0, r, g, b, 0.0)
        ctx.set_source(halo)
        ctx.arc(halo_cx, halo_cy, halo_r, 0.0, math.tau)
        ctx.fill()

        # 2. Vinyl soft shadow (non-rotating).
        disc_r = (self.disc_size * 0.5) * effective_scale
        shadow_grad = cairo.RadialGradient(
            layout.vinyl_cx + 6.0 * self.scale,
            layout.vinyl_cy + 10.0 * self.scale,
            disc_r * 0.65,
            layout.vinyl_cx + 6.0 * self.scale,
            layout.vinyl_cy + 10.0 * self.scale,
            disc_r * 1.18,
        )
        shadow_grad.add_color_stop_rgba(0.0, 0.0, 0.0, 0.0, 0.55 * alpha)
        shadow_grad.add_color_stop_rgba(1.0, 0.0, 0.0, 0.0, 0.0)
        ctx.set_source(shadow_grad)
        ctx.arc(layout.vinyl_cx + 6.0 * self.scale, layout.vinyl_cy + 10.0 * self.scale, disc_r * 1.18, 0.0, math.tau)
        ctx.fill()

        # 3. Rotating vinyl disc surface.
        half_disc = self.disc_size * 0.5
        ctx.save()
        ctx.translate(layout.vinyl_cx, layout.vinyl_cy)
        ctx.scale(effective_scale, effective_scale)
        ctx.rotate(layout.vinyl_angle_rad)
        ctx.set_source_surface(self._vinyl_surface, -half_disc, -half_disc)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

        # 4. Stationary glossy light reflection over spinning vinyl.
        ctx.save()
        ctx.translate(layout.vinyl_cx, layout.vinyl_cy)
        ctx.scale(effective_scale, effective_scale)
        ctx.set_source_surface(self._vinyl_sheen, -half_disc, -half_disc)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

        # 5. Cover sleeve shadow + cover artwork.
        half_cover = self.cover_size * 0.5
        ctx.save()
        ctx.translate(layout.cover_cx, layout.cover_cy)
        ctx.scale(effective_scale, effective_scale)
        self._draw_cover_drop_shadow(ctx, half_cover, alpha)
        ctx.set_source_surface(self._cover_surface, -half_cover, -half_cover)
        ctx.paint_with_alpha(alpha)

        # Subtle beat-reactive rim accent highlight on the cover edge.
        if pulse > 0.04:
            ctx.set_source_rgba(self.accent_light[0], self.accent_light[1], self.accent_light[2], 0.42 * pulse * alpha)
            ctx.set_line_width(2.2 * self.scale)
            _rounded_rect_path(ctx, -half_cover, -half_cover, self.cover_size, self.cover_size, 16.0 * self.scale)
            ctx.stroke()
        ctx.restore()

    def _draw_cover_drop_shadow(self, ctx: cairo.Context, half_cover: float, alpha: float) -> None:
        radius = 18.0 * self.scale
        for spread, opacity in ((18.0, 0.14), (10.0, 0.22), (4.0, 0.30)):
            s = spread * self.scale
            ctx.set_source_rgba(0.0, 0.0, 0.0, opacity * alpha)
            _rounded_rect_path(
                ctx,
                -half_cover - s * 0.5,
                -half_cover + 6.0 * self.scale - s * 0.3,
                self.cover_size + s,
                self.cover_size + s,
                radius + s * 0.4,
            )
            ctx.fill()

    def _draw_piano_keys(self, ctx: cairo.Context, timestamp: float, dock_progress: float) -> None:
        assert self.key_track is not None
        alpha = _ease_out_cubic((dock_progress - 0.20) / 0.80)
        if alpha <= 0.005:
            return

        key_w = 74.0 * self.scale
        key_h = 58.0 * self.scale
        gap = 10.0 * self.scale
        total_w = key_w * 2.0 + gap
        lane_h = 136.0 * self.scale
        window_sec = 0.85

        margin_edge = 30.0 * self.scale
        x0 = (self.width - margin_edge - total_w) if self.config.dock_side == "right" else margin_edge
        slide_y = (1.0 - alpha) * 16.0 * self.scale
        key_y = 746.0 * self.scale + slide_y
        lane_bottom = key_y - 5.0 * self.scale
        lane_top = lane_bottom - lane_h

        columns = (
            (0, x0, self.key_track.z_intervals, self._z_starts, self.accent, self._glyph_z_dark, self._glyph_z_light),
            (
                1,
                x0 + key_w + gap,
                self.key_track.x_intervals,
                self._x_starts,
                self.accent_alt,
                self._glyph_x_dark,
                self._glyph_x_light,
            ),
        )

        # Subtle dark lane backdrop so rising piano notes pop cleanly against bright maps.
        ctx.save()
        lane_bg = cairo.LinearGradient(0.0, lane_bottom, 0.0, lane_top)
        lane_bg.add_color_stop_rgba(0.0, 0.04, 0.05, 0.08, 0.34 * alpha)
        lane_bg.add_color_stop_rgba(0.75, 0.04, 0.05, 0.08, 0.14 * alpha)
        lane_bg.add_color_stop_rgba(1.0, 0.04, 0.05, 0.08, 0.0)
        ctx.set_source(lane_bg)
        ctx.rectangle(x0 - 4.0 * self.scale, lane_top, total_w + 8.0 * self.scale, lane_h)
        ctx.fill()
        ctx.restore()

        dt_scale = 60.0 / self.fps
        for col_idx, col_x, intervals, starts, col_rgb, glyph_dark, glyph_light in columns:
            is_down = self._draw_piano_roll_column(
                ctx,
                col_x=col_x,
                key_w=key_w,
                lane_top=lane_top,
                lane_bottom=lane_bottom,
                timestamp=timestamp,
                window_sec=window_sec,
                intervals=intervals,
                starts=starts,
                color=col_rgb,
                alpha=alpha,
            )
            target = 1.0 if is_down else 0.0
            rate = (1.0 - (1.0 - 0.72) ** dt_scale) if is_down else (1.0 - (1.0 - 0.32) ** dt_scale)
            self._key_press_anim[col_idx] += rate * (target - self._key_press_anim[col_idx])
            self._draw_single_piano_key(
                ctx,
                x=col_x,
                y=key_y,
                width=key_w,
                height=key_h,
                press=self._key_press_anim[col_idx],
                color=col_rgb,
                glyph_dark=glyph_dark,
                glyph_light=glyph_light,
                alpha=alpha,
            )

    def _draw_piano_roll_column(
        self,
        ctx: cairo.Context,
        *,
        col_x: float,
        key_w: float,
        lane_top: float,
        lane_bottom: float,
        timestamp: float,
        window_sec: float,
        intervals: tuple[tuple[float, float], ...],
        starts: list[float],
        color: tuple[float, float, float],
        alpha: float,
    ) -> bool:
        lane_h = lane_bottom - lane_top
        px_per_sec = lane_h / window_sec
        min_time = timestamp - window_sec
        hi = bisect_right(starts, timestamp)
        lo = max(0, bisect_right(starts, min_time - 2.0) - 1)

        r, g, b = color
        lr, lg, lb = tuple(min(1.0, c * 0.45 + 0.55) for c in color)
        bar_inset = 5.0 * self.scale
        bar_x = col_x + bar_inset
        bar_w = key_w - 2.0 * bar_inset
        min_bar_h = 10.0 * self.scale
        is_down = False

        ctx.save()
        ctx.rectangle(col_x, lane_top, key_w, lane_h)
        ctx.clip()

        for idx in range(lo, hi):
            start_s, end_s = intervals[idx]
            if end_s < min_time or start_s > timestamp:
                continue
            if start_s <= timestamp <= end_s:
                is_down = True

            y_bot = lane_bottom - max(0.0, timestamp - end_s) * px_per_sec
            y_top = lane_bottom - (timestamp - start_s) * px_per_sec
            if y_bot - y_top < min_bar_h:
                y_top = y_bot - min_bar_h

            clipped_top = max(lane_top, y_top)
            clipped_bot = min(lane_bottom, y_bot)
            if clipped_bot <= clipped_top:
                continue

            # Fade notes smoothly as they rise near the top edge of the lane.
            top_fade = _clamp01((clipped_bot - lane_top) / max(1.0, lane_h * 0.36))
            note_alpha = alpha * top_fade

            grad = cairo.LinearGradient(bar_x, clipped_bot, bar_x, clipped_top)
            grad.add_color_stop_rgba(0.0, lr, lg, lb, 0.94 * note_alpha)
            grad.add_color_stop_rgba(0.65, r, g, b, 0.84 * note_alpha)
            grad.add_color_stop_rgba(1.0, r, g, b, 0.35 * note_alpha)
            ctx.set_source(grad)
            ctx.rectangle(bar_x, clipped_top, bar_w, clipped_bot - clipped_top)
            ctx.fill()

        ctx.restore()
        return is_down

    def _draw_single_piano_key(
        self,
        ctx: cairo.Context,
        *,
        x: float,
        y: float,
        width: float,
        height: float,
        press: float,
        color: tuple[float, float, float],
        glyph_dark: cairo.ImageSurface,
        glyph_light: cairo.ImageSurface,
        alpha: float,
    ) -> None:
        r, g, b = color
        lr, lg, lb = tuple(min(1.0, c * 0.5 + 0.5) for c in color)
        depress = 4.0 * self.scale * press
        skirt_h = (6.0 - 4.0 * press) * self.scale
        key_y = y + depress
        radius = 6.0 * self.scale

        # Outer glow when pressed.
        if press > 0.03:
            cx, cy = x + width * 0.5, key_y + height * 0.5
            glow_r = max(width, height) * (0.85 + 0.25 * press)
            glow = cairo.RadialGradient(cx, cy, glow_r * 0.15, cx, cy, glow_r)
            glow.add_color_stop_rgba(0.0, r, g, b, 0.52 * press * alpha)
            glow.add_color_stop_rgba(1.0, r, g, b, 0.0)
            ctx.set_source(glow)
            ctx.arc(cx, cy, glow_r, 0.0, math.tau)
            ctx.fill()

        # Subtle drop shadow underneath key.
        ctx.set_source_rgba(0.0, 0.0, 0.0, 0.42 * alpha)
        _rounded_rect_path(ctx, x + 2.0 * self.scale, y + 6.0 * self.scale, width, height + 3.0 * self.scale, radius)
        ctx.fill()

        # 3D piano key front lip (compresses as key depresses).
        lip_r = _lerp(0.72, r * 0.62, press)
        lip_g = _lerp(0.75, g * 0.62, press)
        lip_b = _lerp(0.82, b * 0.62, press)
        ctx.set_source_rgba(lip_r, lip_g, lip_b, 0.95 * alpha)
        _rounded_rect_path(ctx, x, key_y + skirt_h, width, height, radius)
        ctx.fill()

        # Main piano key face (ivory when idle -> glowing accent gradient when pressed).
        top_r = _lerp(0.97, lr, press)
        top_g = _lerp(0.98, lg, press)
        top_b = _lerp(1.00, lb, press)
        bot_r = _lerp(0.88, r, press)
        bot_g = _lerp(0.90, g, press)
        bot_b = _lerp(0.95, b, press)
        face = cairo.LinearGradient(x, key_y, x, key_y + height)
        face.add_color_stop_rgba(0.0, top_r, top_g, top_b, 0.94 * alpha)
        face.add_color_stop_rgba(1.0, bot_r, bot_g, bot_b, 0.94 * alpha)
        ctx.set_source(face)
        _rounded_rect_path(ctx, x, key_y, width, height, radius)
        ctx.fill()

        # Crisp key border.
        ctx.set_source_rgba(1.0, 1.0, 1.0, (0.35 + 0.45 * press) * alpha)
        ctx.set_line_width(1.5 * self.scale)
        _rounded_rect_path(ctx, x + 0.75, key_y + 0.75, width - 1.5, height - 1.5, max(2.0, radius - 0.75))
        ctx.stroke()

        # Crisp Z / X label centered on key cap.
        glyph = glyph_light if press >= 0.45 else glyph_dark
        gx = x + (width - glyph.get_width()) * 0.5
        gy = key_y + (height - glyph.get_height()) * 0.5
        ctx.save()
        ctx.set_source_surface(glyph, gx, gy)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

    def _draw_dynamic_lyrics(
        self,
        ctx: cairo.Context,
        timestamp: float,
        dock_progress: float,
    ) -> None:
        assert self.lyric_track is not None
        idx = bisect_right(self._lyric_starts, timestamp) - 1
        if idx < 0:
            return

        line = self.lyric_track.lines[idx]
        if timestamp >= line.end:
            return

        duration = max(0.25, line.end - line.start)
        fade_in = min(0.24, duration * 0.30)
        fade_out = min(0.22, duration * 0.28)
        elapsed = timestamp - line.start
        remaining = line.end - timestamp

        in_t = _ease_out_cubic(elapsed / max(1e-3, fade_in))
        out_t = _ease_out_cubic(remaining / max(1e-3, fade_out))
        alpha = min(in_t, out_t)
        if alpha <= 0.005:
            return

        if idx != self._cached_lyric_idx or self._cached_lyric_surface is None:
            self._cached_lyric_surface = render_lyric_line_surface(
                text=line.text,
                accent_rgb=self._accent_rgb,
                max_width=int(self.width * 0.72),
                scale=self.scale,
            )
            self._cached_lyric_idx = idx

        surf = self._cached_lyric_surface
        slide_y = (1.0 - in_t) * 14.0 * self.scale - (1.0 - out_t) * 6.0 * self.scale
        # Sit cleanly right above the spectrum bars (slightly higher during intro's taller bars).
        anchor_y = self.height - _lerp(202.0, 168.0, dock_progress) * self.scale
        x = (self.width - surf.get_width()) * 0.5
        y = anchor_y - surf.get_height() * 0.5 + slide_y

        ctx.save()
        ctx.set_source_surface(surf, x, y)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

    def _draw_docked_stars(self, ctx: cairo.Context, layout: FrameLayout) -> None:
        assert self._docked_stars_surface is not None
        alpha = _ease_out_cubic((layout.dock_progress - 0.55) / 0.45)
        if alpha <= 0.005:
            return
        surf = self._docked_stars_surface
        cover_top = layout.cover_cy - (self.cover_size * 0.5 * layout.assembly_scale)
        y = cover_top - surf.get_height() - 10.0 * self.scale + (1.0 - alpha) * 8.0 * self.scale

        # Center cleanly above the docked cover + vinyl assembly near the wall edge.
        center_x = (
            self.width - 105.0 * self.scale + (1.0 - alpha) * 14.0 * self.scale
            if self.config.dock_side == "right"
            else 105.0 * self.scale - (1.0 - alpha) * 14.0 * self.scale
        )
        x = center_x - surf.get_width() * 0.5

        ctx.save()
        ctx.set_source_surface(surf, x, y)
        ctx.paint_with_alpha(alpha)
        ctx.restore()

    def _draw_title_card(self, ctx: cairo.Context, layout: FrameLayout) -> None:
        card_w = self._title_surface.get_width()
        x = self.width * 0.5 - card_w * 0.5
        y = layout.cover_cy + (self.cover_size * 0.5 * layout.assembly_scale) + 28.0 * self.scale + layout.title_y_offset
        ctx.save()
        ctx.set_source_surface(self._title_surface, x, y)
        ctx.paint_with_alpha(layout.title_alpha)
        ctx.restore()

    def _build_cover_surface(self, cover_img: Image.Image) -> cairo.ImageSurface:
        size = self.cover_size
        radius = 16.0 * self.scale
        raw_surface = pil_to_cairo_surface(cover_img)

        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
        ctx = cairo.Context(surface)

        _rounded_rect_path(ctx, 0.0, 0.0, size, size, radius)
        ctx.clip()

        ctx.set_source_surface(raw_surface, 0.0, 0.0)
        ctx.paint()

        # Subtle glossy top-left sheen for a tactile vinyl sleeve look.
        sheen = cairo.LinearGradient(0, 0, size * 0.75, size * 0.65)
        sheen.add_color_stop_rgba(0.0, 1.0, 1.0, 1.0, 0.16)
        sheen.add_color_stop_rgba(0.45, 1.0, 1.0, 1.0, 0.03)
        sheen.add_color_stop_rgba(1.0, 0.0, 0.0, 0.0, 0.12)
        ctx.set_source(sheen)
        ctx.rectangle(0, 0, size, size)
        ctx.fill()

        # Crisp translucent sleeve border.
        ctx.set_source_rgba(1.0, 1.0, 1.0, 0.24)
        ctx.set_line_width(2.0 * self.scale)
        _rounded_rect_path(ctx, 1.0, 1.0, size - 2.0, size - 2.0, max(2.0, radius - 1.0))
        ctx.stroke()

        surface.flush()
        return surface

    def _build_vinyl_surface(self, cover_img: Image.Image) -> cairo.ImageSurface:
        size = self.disc_size
        cx = cy = size * 0.5
        outer_r = size * 0.49
        label_r = outer_r * 0.36

        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
        ctx = cairo.Context(surface)

        # Base dark vinyl gradient.
        base = cairo.RadialGradient(cx, cy, label_r, cx, cy, outer_r)
        base.add_color_stop_rgb(0.0, 0.11, 0.12, 0.15)
        base.add_color_stop_rgb(0.55, 0.06, 0.07, 0.09)
        base.add_color_stop_rgb(0.95, 0.09, 0.10, 0.13)
        base.add_color_stop_rgb(1.0, 0.04, 0.04, 0.06)
        ctx.set_source(base)
        ctx.arc(cx, cy, outer_r, 0.0, math.tau)
        ctx.fill()

        # Micro-grooves across the playing area.
        groove_count = 36
        for idx in range(groove_count):
            frac = idx / max(1, groove_count - 1)
            r = _lerp(label_r + 8.0 * self.scale, outer_r - 5.0 * self.scale, frac)
            alpha = 0.07 if idx % 3 == 0 else 0.032
            ctx.set_source_rgba(1.0, 1.0, 1.0, alpha)
            ctx.set_line_width(0.85 * self.scale)
            ctx.arc(cx, cy, r, 0.0, math.tau)
            ctx.stroke()

        # Subtle track-gap rings so rotation cues read clearly.
        for ring_frac in (0.58, 0.78):
            ctx.set_source_rgba(0.0, 0.0, 0.0, 0.42)
            ctx.set_line_width(2.2 * self.scale)
            ctx.arc(cx, cy, outer_r * ring_frac, 0.0, math.tau)
            ctx.stroke()

        # Subtle rotating micro-highlight wedge so groove rotation stays visible.
        ctx.save()
        ctx.arc(cx, cy, outer_r - 2.0, 0.0, math.tau)
        ctx.clip()
        for angle in (0.0, math.pi):
            ctx.move_to(cx, cy)
            ctx.arc(cx, cy, outer_r, angle - 0.10, angle + 0.10)
            ctx.close_path()
            ctx.set_source_rgba(1.0, 1.0, 1.0, 0.045)
            ctx.fill()
        ctx.restore()

        # Outer vinyl bevel rim.
        ctx.set_source_rgba(1.0, 1.0, 1.0, 0.16)
        ctx.set_line_width(1.6 * self.scale)
        ctx.arc(cx, cy, outer_r - 0.8 * self.scale, 0.0, math.tau)
        ctx.stroke()

        # Center artwork label (rotates with the disc!).
        label_diam = max(4, int(round(label_r * 2.0)))
        label_img = cover_img.resize((label_diam, label_diam), Image.Resampling.LANCZOS)
        label_surface = pil_to_cairo_surface(label_img)

        ctx.save()
        ctx.arc(cx, cy, label_r, 0.0, math.tau)
        ctx.clip()
        ctx.set_source_surface(label_surface, cx - label_r, cy - label_r)
        ctx.paint()
        ctx.restore()

        # Accent ring around the center label + subtle radial marker dot.
        ctx.set_source_rgba(self.accent[0], self.accent[1], self.accent[2], 0.88)
        ctx.set_line_width(3.0 * self.scale)
        ctx.arc(cx, cy, label_r, 0.0, math.tau)
        ctx.stroke()

        # Small bright dot on label edge for crisp visual spin feedback.
        ctx.set_source_rgba(1.0, 1.0, 1.0, 0.90)
        ctx.arc(cx + label_r * 0.72, cy, 3.2 * self.scale, 0.0, math.tau)
        ctx.fill()

        # Center spindle hole with metallic rim.
        hole_r = max(3.5, 6.2 * self.scale)
        ctx.set_source_rgba(0.04, 0.04, 0.06, 1.0)
        ctx.arc(cx, cy, hole_r, 0.0, math.tau)
        ctx.fill()
        ctx.set_source_rgba(0.85, 0.88, 0.94, 0.55)
        ctx.set_line_width(1.2 * self.scale)
        ctx.arc(cx, cy, hole_r, 0.0, math.tau)
        ctx.stroke()

        surface.flush()
        return surface

    def _build_vinyl_sheen_surface(self) -> cairo.ImageSurface:
        """Build a stationary studio-light reflection mask over the spinning vinyl."""
        size = self.disc_size
        cx = cy = size * 0.5
        outer_r = size * 0.49
        label_r = outer_r * 0.37

        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
        ctx = cairo.Context(surface)

        # Clip to the vinyl groove annulus (excluding center label).
        ctx.arc(cx, cy, outer_r - 1.0, 0.0, math.tau)
        ctx.arc_negative(cx, cy, label_r, math.tau, 0.0)
        ctx.clip()

        for base_angle in (-0.65, math.pi - 0.65):
            for spread, alpha in ((0.42, 0.055), (0.22, 0.085), (0.09, 0.095)):
                ctx.move_to(cx, cy)
                ctx.arc(cx, cy, outer_r, base_angle - spread, base_angle + spread)
                ctx.close_path()
                ctx.set_source_rgba(1.0, 1.0, 1.0, alpha)
                ctx.fill()

        surface.flush()
        return surface


def _shift_hue_rgb(rgb: tuple[float, float, float], delta_hue: float) -> tuple[float, float, float]:
    hue, sat, val = colorsys.rgb_to_hsv(*rgb)
    return colorsys.hsv_to_rgb((hue + delta_hue) % 1.0, min(0.92, max(0.55, sat)), min(1.0, max(0.80, val)))


def _rounded_rect_path(
    ctx: cairo.Context,
    x: float,
    y: float,
    width: float,
    height: float,
    radius: float,
) -> None:
    r = min(radius, width * 0.5, height * 0.5)
    ctx.new_sub_path()
    ctx.arc(x + width - r, y + r, r, -math.pi * 0.5, 0.0)
    ctx.arc(x + width - r, y + height - r, r, 0.0, math.pi * 0.5)
    ctx.arc(x + r, y + height - r, r, math.pi * 0.5, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, math.pi * 1.5)
    ctx.close_path()
