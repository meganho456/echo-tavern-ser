"""Prosody features from a waveform, numpy only.

These hand-crafted features drive the baseline classifier and remain useful
as a sanity/energy gate in front of transformer embeddings (VAD, loudness
normalisation, pitch tracking for the intensity head).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProsodyFeatures:
    rms: float               # root-mean-square amplitude 0..~1
    rms_db: float            # dBFS
    peak: float
    zero_crossing_rate: float  # per sample
    spectral_centroid_hz: float
    spectral_rolloff_hz: float  # 85% energy point
    pitch_hz: float          # autocorrelation estimate, 0 if unvoiced
    pitch_confidence: float  # normalised autocorrelation peak 0..1
    voiced_ratio: float      # fraction of frames with energy above gate
    energy_variability: float  # std/mean of frame RMS (dynamics)


def _frame_rms(x: np.ndarray, frame: int) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.array([np.sqrt(np.mean(x ** 2)) if len(x) else 0.0])
    frames = x[: n * frame].reshape(n, frame)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def estimate_pitch(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0):
    """Autocorrelation pitch estimate. Returns (hz, confidence)."""
    x = x - np.mean(x)
    if np.sqrt(np.mean(x ** 2)) < 1e-4:
        return 0.0, 0.0
    # FFT autocorrelation (np.correlate is O(n^2) and too slow for 1.5 s windows)
    n_fft = 1 << int(np.ceil(np.log2(2 * len(x))))
    spectrum = np.fft.rfft(x, n_fft)
    corr = np.fft.irfft(spectrum * np.conj(spectrum), n_fft)[:len(x)]
    if corr[0] <= 0:
        return 0.0, 0.0
    corr = corr / corr[0]
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(corr) - 1)
    if hi <= lo:
        return 0.0, 0.0
    lag = lo + int(np.argmax(corr[lo:hi]))
    confidence = float(corr[lag])
    if confidence < 0.3:
        return 0.0, confidence
    # parabolic interpolation for sub-sample lag
    if 0 < lag < len(corr) - 1:
        a, b, c = corr[lag - 1], corr[lag], corr[lag + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
    else:
        shift = 0.0
    return float(sr / (lag + shift)), confidence


def extract_features(samples, sample_rate: int = 16000) -> ProsodyFeatures:
    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size == 0:
        x = np.zeros(1)
    # normalise int16-style input if it looks like it
    if np.max(np.abs(x)) > 1.5:
        x = x / 32768.0
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_db = float(20 * np.log10(rms + 1e-12))
    peak = float(np.max(np.abs(x)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    # spectrum
    windowed = (x - np.mean(x)) * np.hanning(len(x))
    mag = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
    total = mag.sum() + 1e-12
    centroid = float((freqs * mag).sum() / total)
    cumulative = np.cumsum(mag) / total
    rolloff = float(freqs[min(int(np.searchsorted(cumulative, 0.85)), len(freqs) - 1)])
    pitch, pitch_conf = estimate_pitch(x, sample_rate)
    frame_rms = _frame_rms(x, max(1, sample_rate // 50))  # 20 ms frames
    gate = max(0.01, 0.1 * frame_rms.max())
    voiced = float(np.mean(frame_rms > gate))
    variability = float(frame_rms.std() / (frame_rms.mean() + 1e-12))
    return ProsodyFeatures(
        rms=rms, rms_db=rms_db, peak=peak, zero_crossing_rate=zcr,
        spectral_centroid_hz=centroid, spectral_rolloff_hz=rolloff,
        pitch_hz=pitch, pitch_confidence=pitch_conf,
        voiced_ratio=voiced, energy_variability=variability,
    )
