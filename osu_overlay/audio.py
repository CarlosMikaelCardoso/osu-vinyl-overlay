"""Audio extraction, logarithmic spectrum analysis, and bass pulse detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np

DEFAULT_SAMPLE_RATE = 44100
DEFAULT_FFT_SIZE = 4096

AUDIO_FILTER_PRESETS: dict[str, str] = {
    "vinyl": "highpass=f=55,equalizer=f=220:t=q:w=1.2:g=2.5,lowpass=f=8500,acompressor=threshold=-16dB:ratio=2.5",
    "lofi": "highpass=f=120,lowpass=f=4200,equalizer=f=260:t=q:w=1.0:g=3.0",
    "bassboost": "bass=g=6:f=95:w=0.6,alimiter=limit=0.95",
    "reverb": "aecho=0.85:0.75:38|68:0.28|0.18",
    "radio": "highpass=f=300,lowpass=f=3400,acompressor=threshold=-18dB:ratio=4",
}


def resolve_audio_filter(spec: str | None) -> str | None:
    """Resolve a preset name or custom FFmpeg -af filter graph string."""
    if spec is None:
        return None
    cleaned = spec.strip()
    if not cleaned:
        return None
    return AUDIO_FILTER_PRESETS.get(cleaned.lower(), cleaned)


@dataclass(frozen=True)
class AudioFeatures:
    """Per-frame normalized spectrum bars and bass-reactive pulse values."""

    bars: np.ndarray   # shape: (total_frames, bar_count), float32 in [0.0, 1.0]
    pulse: np.ndarray  # shape: (total_frames,), float32 in [0.0, 1.0]


def extract_mono_pcm(
    audio_source: Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    start_time: float = 0.0,
    duration: float | None = None,
) -> np.ndarray:
    """Decode any video/audio file to mono float32 PCM via FFmpeg."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_time > 0.0:
        cmd.extend(["-ss", f"{start_time:.3f}"])
    cmd.extend(["-i", str(audio_source)])
    if duration is not None:
        cmd.extend(["-t", f"{duration + 0.5:.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"])

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0 or not result.stdout:
        return np.zeros(sample_rate, dtype=np.float32)

    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def find_audio_onset_seconds(
    pcm: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    lead_in: float = 0.15,
    max_trim_seconds: float = 8.0,
) -> float:
    """Find the timestamp (seconds) right before audible music begins."""
    if pcm.size == 0:
        return 0.0

    chunk_samples = max(1, sample_rate // 50)  # 20 ms analysis windows
    usable = (pcm.size // chunk_samples) * chunk_samples
    if usable == 0:
        return 0.0

    chunks = pcm[:usable].reshape(-1, chunk_samples)
    rms = np.sqrt(np.mean(chunks * chunks, axis=1))
    peak = float(rms.max())
    if peak <= 1e-5:
        return 0.0

    threshold = max(0.004, peak * 0.03)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return 0.0

    onset_seconds = float(active[0]) * (chunk_samples / sample_rate)
    trimmed = max(0.0, onset_seconds - max(0.0, lead_in))
    return min(max_trim_seconds, round(trimmed, 3))


def detect_audio_start_seconds(
    audio_source: Path,
    *,
    max_scan_seconds: float = 10.0,
    lead_in: float = 0.15,
    max_trim_seconds: float = 8.0,
) -> float:
    """Inspect the opening of a video/audio file and return the auto-trim offset."""
    pcm = extract_mono_pcm(audio_source, duration=max_scan_seconds)
    return find_audio_onset_seconds(
        pcm,
        sample_rate=DEFAULT_SAMPLE_RATE,
        lead_in=lead_in,
        max_trim_seconds=max_trim_seconds,
    )


def align_clean_audio(
    reference_pcm: np.ndarray,
    clean_pcm: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    max_shift_seconds: float = 8.0,
) -> np.ndarray:
    """Align a clean beatmap audio track to the video's audio via envelope correlation."""
    if reference_pcm.size == 0 or clean_pcm.size == 0:
        return reference_pcm

    env_step = max(1, sample_rate // 100)  # 100 Hz amplitude envelope
    ref_env = _amplitude_envelope(reference_pcm, env_step)
    clean_env = _amplitude_envelope(clean_pcm, env_step)
    if ref_env.size < 20 or clean_env.size < 20:
        return reference_pcm

    n_fft = 1 << int(np.ceil(np.log2(ref_env.size + clean_env.size)))
    corr = np.fft.irfft(np.fft.rfft(ref_env, n=n_fft) * np.conj(np.fft.rfft(clean_env, n=n_fft)), n=n_fft)

    max_bins = int(round(max_shift_seconds * 100))
    positive_lag = corr[: min(max_bins, n_fft // 2)]
    negative_lag = corr[max(n_fft // 2, n_fft - max_bins) :]

    best_pos = int(np.argmax(positive_lag))
    best_neg = int(np.argmax(negative_lag))
    if positive_lag[best_pos] >= negative_lag[best_neg]:
        lag_samples = best_pos * env_step
    else:
        lag_samples = -(len(negative_lag) - best_neg) * env_step

    aligned = np.zeros_like(reference_pcm)
    if lag_samples >= 0:
        copy_len = min(aligned.size - lag_samples, clean_pcm.size)
        if copy_len > 0:
            aligned[lag_samples : lag_samples + copy_len] = clean_pcm[:copy_len]
    else:
        src_start = -lag_samples
        copy_len = min(aligned.size, clean_pcm.size - src_start)
        if copy_len > 0:
            aligned[:copy_len] = clean_pcm[src_start : src_start + copy_len]
    return aligned


def _amplitude_envelope(pcm: np.ndarray, block_size: int) -> np.ndarray:
    trimmed_len = (pcm.size // block_size) * block_size
    if trimmed_len == 0:
        return np.zeros(0, dtype=np.float32)
    blocks = np.abs(pcm[:trimmed_len]).reshape(-1, block_size)
    env = blocks.mean(axis=1)
    return env - float(env.mean())


def build_log_filterbank(
    fft_size: int,
    sample_rate: int,
    bar_count: int,
    *,
    min_hz: float = 35.0,
    max_hz: float = 14500.0,
) -> np.ndarray:
    """Create a smooth triangular filterbank mapping FFT bins to log-spaced bars."""
    n_bins = fft_size // 2 + 1
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
    nyquist_limit = min(max_hz, sample_rate * 0.48)
    edges = np.geomspace(min_hz, nyquist_limit, num=bar_count + 2)

    weights = np.zeros((n_bins, bar_count), dtype=np.float32)
    for bar_idx in range(bar_count):
        left, center, right = edges[bar_idx], edges[bar_idx + 1], edges[bar_idx + 2]
        rising = (freqs - left) / max(1e-6, center - left)
        falling = (right - freqs) / max(1e-6, right - center)
        tri = np.clip(np.minimum(rising, falling), 0.0, 1.0)
        if tri.sum() <= 1e-6:
            nearest = int(np.argmin(np.abs(freqs - center)))
            tri[nearest] = 1.0
        weights[:, bar_idx] = tri / tri.sum()

    # Perceptual tilt so mids and highs stay lively across the full width alongside bass.
    tilt = np.linspace(0.68, 2.05, num=bar_count, dtype=np.float32)
    return weights * tilt[np.newaxis, :]


def analyze_audio_frames(
    pcm: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fps: float = 60.0,
    total_frames: int,
    bar_count: int = 68,
    fft_size: int = DEFAULT_FFT_SIZE,
) -> AudioFeatures:
    """Compute smoothed per-frame spectrum bars and bass kick pulse envelope."""
    if total_frames <= 0:
        return AudioFeatures(
            bars=np.zeros((0, bar_count), dtype=np.float32),
            pulse=np.zeros((0,), dtype=np.float32),
        )
    if pcm.size == 0 or float(np.max(np.abs(pcm))) < 1e-6:
        return AudioFeatures(
            bars=np.zeros((total_frames, bar_count), dtype=np.float32),
            pulse=np.zeros((total_frames,), dtype=np.float32),
        )

    filterbank = build_log_filterbank(fft_size, sample_rate, bar_count)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
    bass_mask = (freqs >= 35.0) & (freqs <= 145.0)

    half = fft_size // 2
    padded = np.pad(pcm.astype(np.float32, copy=False), (half, half), mode="constant")
    window = np.hanning(fft_size).astype(np.float32)
    window_norm = float(window.sum()) * 0.5

    raw_bars = np.zeros((total_frames, bar_count), dtype=np.float32)
    raw_bass = np.zeros(total_frames, dtype=np.float32)

    chunk_size = 256
    for start in range(0, total_frames, chunk_size):
        end = min(total_frames, start + chunk_size)
        frame_indices = np.arange(start, end, dtype=np.float64)
        centers = np.round((frame_indices / fps) * sample_rate).astype(np.int64) + half
        centers = np.clip(centers, half, padded.size - half)

        offsets = np.arange(-half, half, dtype=np.int64)
        segments = padded[centers[:, np.newaxis] + offsets[np.newaxis, :]] * window
        magnitudes = np.abs(np.fft.rfft(segments, axis=1)).astype(np.float32) / window_norm

        raw_bars[start:end] = magnitudes @ filterbank
        raw_bass[start:end] = magnitudes[:, bass_mask].mean(axis=1)

    bars = _shape_and_smooth_bars(raw_bars, fps)
    pulse = _compute_pulse_envelope(raw_bass, fps)
    return AudioFeatures(bars=bars, pulse=pulse)


def _shape_and_smooth_bars(raw_bars: np.ndarray, fps: float) -> np.ndarray:
    compressed = np.log1p(raw_bars * 22.0)
    ceiling = float(np.percentile(compressed, 98.5))
    if ceiling <= 1e-6:
        return np.zeros_like(compressed)

    normalized = np.clip(compressed / ceiling, 0.0, 1.0)
    normalized = np.power(normalized, 1.18)

    # Subtle neighbor blending for a cohesive visualizer silhouette.
    if normalized.shape[1] >= 3:
        blended = normalized.copy()
        blended[:, 1:-1] = (
            0.16 * normalized[:, :-2]
            + 0.68 * normalized[:, 1:-1]
            + 0.16 * normalized[:, 2:]
        )
        normalized = blended

    return _asymmetric_smooth(normalized, fps=fps, attack_60=0.60, release_60=0.20)


def _compute_pulse_envelope(raw_bass: np.ndarray, fps: float) -> np.ndarray:
    if raw_bass.size == 0 or float(raw_bass.max()) <= 1e-6:
        return np.zeros_like(raw_bass)

    # Moving baseline (~0.35s) isolates rhythmic kicks from sustained bass drones.
    win = max(5, int(round(fps * 0.35)))
    kernel = np.ones(win, dtype=np.float32) / win
    baseline = np.convolve(raw_bass, kernel, mode="same")
    flux = np.maximum(0.0, raw_bass - baseline * 0.92)

    bass_scale = max(1e-6, float(np.percentile(raw_bass, 98.0)))
    flux_scale = max(1e-6, float(np.percentile(flux, 97.5)))
    combined = 0.68 * np.clip(flux / flux_scale, 0.0, 1.2) + 0.32 * np.clip(raw_bass / bass_scale, 0.0, 1.0)
    combined = np.clip(combined, 0.0, 1.0)

    smoothed = _asymmetric_smooth(combined[:, np.newaxis], fps=fps, attack_60=0.72, release_60=0.16)[:, 0]
    return np.power(smoothed, 1.30).astype(np.float32)


def _asymmetric_smooth(
    values: np.ndarray,
    *,
    fps: float,
    attack_60: float,
    release_60: float,
) -> np.ndarray:
    dt_scale = 60.0 / max(1.0, fps)
    attack = 1.0 - (1.0 - attack_60) ** dt_scale
    release = 1.0 - (1.0 - release_60) ** dt_scale

    out = np.empty_like(values, dtype=np.float32)
    current = values[0].copy()
    out[0] = current
    for idx in range(1, values.shape[0]):
        target = values[idx]
        coeff = np.where(target >= current, attack, release)
        current = current + coeff * (target - current)
        out[idx] = current
    return out
