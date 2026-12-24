"""librosa backend (v0.3.0): professional audio features, same VA head.

Where this sits between the other backends:

- ``prosody`` (numpy only): one autocorrelation pitch for the whole window,
  one FFT centroid, frame-RMS dynamics. Always available, crude pitch.
- ``librosa`` (this): frame-level f0 track (YIN + piptrack voicing),
  MFCCs, spectral contrast, chroma, tempo/onset rate. No model weights,
  no training data — but a much better feature front-end than hand-rolled
  numpy, and the feature vector a future trained head can learn on.
- ``emotion2vec`` / ``hybrid``: trained transformer; still the accuracy
  ceiling. librosa does not replace it.

Design choice — improved features into the existing classifier, plus small
documented adjustments, *not* a separate heuristic VA mapping:

1. librosa features are folded into an improved ``ProsodyFeatures``
   (median frame f0 instead of one autocorrelation guess, frame-mean
   centroid/rolloff/ZCR, piptrack voiced ratio, frame-RMS dynamics) and
   run through the *same* ``EmotionClassifier.valence_arousal`` the
   baseline uses. That keeps the two backends directly comparable on the
   eval harness: any delta is the front-end, not a different VA curve.
2. Dimensions ``ProsodyFeatures`` cannot express then nudge VA by small,
   clipped, documented amounts (see ``_va_adjustments``): f0 variability
   (expressive vs monotone), onset rate / tempo (speech-rate proxy),
   spectral-contrast harshness (angry/disgust direction), MFCC variability
   (timbral dynamics), chroma concentration (weak tonality cue, tiny
   weight — chroma is a music feature and only loosely meaningful on
   speech; it is mainly carried in the feature vector for a trained head).
3. ``extract_librosa_features(...).feature_vector()`` exposes the full
   fixed-length vector (``FEATURE_NAMES``) for a future learned
   valence/arousal head — the same role ``extract_embedding()`` plays for
   emotion2vec+.

Honest limits: this is still hand-crafted features + heuristics, NOT a
trained SER model. MFCC/chroma *means* are deliberately not mapped to VA
by hand (their emotion direction is speaker/channel dependent); only
their variability is used heuristically. Real accuracy claims need the
labelled-corpus harness, same as every backend here.

Lazy loading mirrors emotion2vec.py: importing this module never imports
librosa (which pulls numba/scipy/soundfile — heavy). ``librosa_module``
is the injection seam for tests (fake module) or a pinned runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..classifier import EmotionClassifier, EmotionResult
from ..codebook import Codebook
from ..features import ProsodyFeatures
from .base import resample_to_16k

INSTALL_HINT = (
    "librosa backend needs the optional librosa package, which is not "
    "installed. Install it with:\n"
    "    pip install librosa>=0.10\n"
    "(or pip install -r requirements-ml.txt for the full ML stack; "
    "librosa pulls numba/scipy/soundfile.)\n"
    "The prosody backend works without any of this."
)

_FMIN, _FMAX = 50.0, 500.0     # narration f0 search range (Hz)
_SILENCE_DB = -55.0            # below this, treat as unvoiced/silence


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass(frozen=True)
class LibrosaFeatures:
    """Frame-level librosa features, summarised per utterance/window."""
    # energy / dynamics
    rms: float
    rms_db: float
    peak: float
    rms_std: float               # frame-RMS std (dynamics)
    energy_variability: float    # frame-RMS std/mean
    zero_crossing_rate: float
    # f0 track (YIN, voiced frames only; 0 if none)
    f0_median_hz: float
    f0_mean_hz: float
    f0_std_semitones: float      # pitch expressiveness
    f0_range_semitones: float    # p90-p10 in semitones
    voiced_ratio: float          # piptrack voiced-frame fraction
    pitch_confidence: float      # piptrack magnitude proxy, 0..1
    # spectrum
    spectral_centroid_hz: float
    spectral_centroid_std_hz: float
    spectral_rolloff_hz: float
    spectral_contrast_mean: float   # mean over bands/frames (dB-ish)
    spectral_contrast_std: float
    # timbre / tonality (means carried for a trained head; see docstring)
    mfcc_means: tuple = field(default_factory=tuple)        # 13
    mfcc_stds: tuple = field(default_factory=tuple)         # 13
    mfcc_delta_means: tuple = field(default_factory=tuple)  # 13, mean |Δ|
    chroma_means: tuple = field(default_factory=tuple)      # 12
    chroma_entropy: float = 0.0        # 0..1 normalised; low = tonal
    chroma_concentration: float = 0.0  # max pitch-class share
    # rhythm (speech-rate proxies; 0 when estimation fails on short clips)
    tempo_bpm: float = 0.0
    onset_rate_hz: float = 0.0         # onsets per second
    duration_s: float = 0.0

    def to_prosody_features(self) -> ProsodyFeatures:
        """Fold into the baseline feature shape (improved estimates)."""
        return ProsodyFeatures(
            rms=self.rms, rms_db=self.rms_db, peak=self.peak,
            zero_crossing_rate=self.zero_crossing_rate,
            spectral_centroid_hz=self.spectral_centroid_hz,
            spectral_rolloff_hz=self.spectral_rolloff_hz,
            pitch_hz=self.f0_median_hz,
            pitch_confidence=self.pitch_confidence,
            voiced_ratio=self.voiced_ratio,
            energy_variability=self.energy_variability,
        )

    def feature_vector(self) -> np.ndarray:
        """Fixed-length vector for a future trained VA head.

        Order is ``FEATURE_NAMES``; length is stable across inputs
        (missing MFCC/chroma bands are zero-padded).
        """
        def pad(values, n):
            v = list(values)[:n]
            return v + [0.0] * (n - len(v))

        scalars = [
            self.rms, self.rms_db, self.peak, self.rms_std,
            self.energy_variability, self.zero_crossing_rate,
            self.f0_median_hz, self.f0_mean_hz, self.f0_std_semitones,
            self.f0_range_semitones, self.voiced_ratio,
            self.pitch_confidence, self.spectral_centroid_hz,
            self.spectral_centroid_std_hz, self.spectral_rolloff_hz,
            self.spectral_contrast_mean, self.spectral_contrast_std,
            self.chroma_entropy, self.chroma_concentration,
            self.tempo_bpm, self.onset_rate_hz, self.duration_s,
        ]
        vec = (scalars + pad(self.mfcc_means, 13) + pad(self.mfcc_stds, 13)
               + pad(self.mfcc_delta_means, 13) + pad(self.chroma_means, 12))
        return np.asarray(vec, dtype=np.float64)


_SCALAR_NAMES = (
    "rms", "rms_db", "peak", "rms_std", "energy_variability",
    "zero_crossing_rate", "f0_median_hz", "f0_mean_hz",
    "f0_std_semitones", "f0_range_semitones", "voiced_ratio",
    "pitch_confidence", "spectral_centroid_hz", "spectral_centroid_std_hz",
    "spectral_rolloff_hz", "spectral_contrast_mean",
    "spectral_contrast_std", "chroma_entropy", "chroma_concentration",
    "tempo_bpm", "onset_rate_hz", "duration_s",
)
FEATURE_NAMES = (
    _SCALAR_NAMES
    + tuple(f"mfcc_mean_{i}" for i in range(13))
    + tuple(f"mfcc_std_{i}" for i in range(13))
    + tuple(f"mfcc_delta_mean_{i}" for i in range(13))
    + tuple(f"chroma_mean_{i}" for i in range(12))
)


def _arr(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def extract_librosa_features(waveform, sample_rate: int = 16000,
                             librosa_module=None) -> LibrosaFeatures:
    """Extract features with an injected (or lazy-imported) librosa."""
    lb = librosa_module or _load_librosa()
    x = resample_to_16k(waveform, sample_rate).astype(np.float32)
    sr = 16000
    duration = len(x) / sr
    # librosa frame features need >= one frame; pad very short clips.
    # (Duration/onset-rate still use the true length.)
    y = x if len(x) >= 4096 else np.pad(x, (0, 4096 - len(x)))

    rms_frames = _arr(lb.feature.rms(y=y)).ravel()
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0
    rms_db = float(20 * np.log10(rms + 1e-12))
    silent = rms_db < _SILENCE_DB

    # --- f0: YIN track + piptrack voicing -------------------------------
    f0 = _arr(lb.yin(y, fmin=_FMIN, fmax=_FMAX, sr=sr)).ravel()
    pitches, magnitudes = lb.piptrack(y=y, sr=sr)
    pitches, magnitudes = _arr(pitches), _arr(magnitudes)
    if magnitudes.ndim == 2 and magnitudes.shape[1]:
        frame_mag = magnitudes.max(axis=0)
        frame_pitch = pitches[magnitudes.argmax(axis=0),
                              np.arange(magnitudes.shape[1])]
        mag_gate = 0.1 * frame_mag.max() if frame_mag.size else 0.0
        voiced_frames = (frame_mag > mag_gate) & (frame_pitch >= _FMIN) \
            & (frame_pitch <= _FMAX)
        voiced_ratio = float(np.mean(voiced_frames)) if voiced_frames.size else 0.0
        pitch_conf = float(np.clip(
            frame_mag[voiced_frames].mean() / (frame_mag.max() + 1e-12)
            if voiced_frames.any() else 0.0, 0, 1))
    else:
        voiced_ratio, pitch_conf = 0.0, 0.0

    # Keep YIN frames that are in-range and (when lengths align) loud
    # enough to be voiced; YIN returns a value even for noise/silence.
    keep = (f0 >= _FMIN) & (f0 <= _FMAX)
    if rms_frames.size and f0.size:
        n = min(rms_frames.size, f0.size)
        gate = max(0.01, 0.1 * rms_frames[:n].max())
        keep_n = keep[:n] & (rms_frames[:n] > gate)
        f0_voiced = f0[:n][keep_n]
    else:
        f0_voiced = f0[keep]
    if silent:
        f0_voiced = np.array([])
        voiced_ratio, pitch_conf = 0.0, 0.0
    if f0_voiced.size:
        f0_median = float(np.median(f0_voiced))
        semis = 12.0 * np.log2(f0_voiced / f0_median)
        f0_mean = float(np.mean(f0_voiced))
        f0_std_st = float(np.std(semis))
        f0_range_st = float(np.percentile(semis, 90)
                            - np.percentile(semis, 10))
    else:
        f0_median = f0_mean = f0_std_st = f0_range_st = 0.0

    # --- spectrum / timbre / tonality ------------------------------------
    centroid = _arr(lb.feature.spectral_centroid(y=y, sr=sr)).ravel()
    rolloff = _arr(lb.feature.spectral_rolloff(y=y, sr=sr)).ravel()
    zcr = _arr(lb.feature.zero_crossing_rate(y=y)).ravel()
    contrast = _arr(lb.feature.spectral_contrast(y=y, sr=sr))
    mfcc = _arr(lb.feature.mfcc(y=y, sr=sr, n_mfcc=13))
    mfcc_delta = _arr(lb.feature.delta(mfcc)) if mfcc.size else mfcc
    chroma = _arr(lb.feature.chroma_stft(y=y, sr=sr))
    if chroma.ndim == 2 and chroma.shape[0]:
        chroma_means = chroma.mean(axis=1)
        share = chroma_means / (chroma_means.sum() + 1e-12)
        entropy = float(-(share * np.log(share + 1e-12)).sum()
                        / math.log(len(share))) if len(share) > 1 else 0.0
        concentration = float(share.max()) if share.size else 0.0
    else:
        chroma_means, entropy, concentration = np.zeros(12), 0.0, 0.0

    # --- rhythm: tempo/onset fail on very short/quiet clips; degrade ----
    tempo_bpm = 0.0
    onset_rate = 0.0
    if not silent:
        try:
            tempo = _arr(lb.beat.tempo(y=y, sr=sr)).ravel()
            tempo_bpm = float(tempo[0]) if tempo.size else 0.0
        except Exception:
            tempo_bpm = 0.0
        try:
            onsets = _arr(lb.onset.onset_detect(y=y, sr=sr, units="time"))
            onset_rate = float(onsets.size / duration) if duration > 0 else 0.0
        except Exception:
            onset_rate = 0.0

    return LibrosaFeatures(
        rms=rms, rms_db=rms_db,
        peak=float(np.max(np.abs(x))) if len(x) else 0.0,
        rms_std=float(rms_frames.std()) if rms_frames.size else 0.0,
        energy_variability=float(
            rms_frames.std() / (rms_frames.mean() + 1e-12))
        if rms_frames.size else 0.0,
        zero_crossing_rate=float(zcr.mean()) if zcr.size else 0.0,
        f0_median_hz=f0_median, f0_mean_hz=f0_mean,
        f0_std_semitones=f0_std_st, f0_range_semitones=f0_range_st,
        voiced_ratio=voiced_ratio, pitch_confidence=pitch_conf,
        spectral_centroid_hz=float(centroid.mean()) if centroid.size else 0.0,
        spectral_centroid_std_hz=float(centroid.std()) if centroid.size else 0.0,
        spectral_rolloff_hz=float(rolloff.mean()) if rolloff.size else 0.0,
        spectral_contrast_mean=float(contrast.mean()) if contrast.size else 0.0,
        spectral_contrast_std=float(contrast.std()) if contrast.size else 0.0,
        mfcc_means=tuple(float(v) for v in mfcc.mean(axis=1))
        if mfcc.ndim == 2 and mfcc.size else (),
        mfcc_stds=tuple(float(v) for v in mfcc.std(axis=1))
        if mfcc.ndim == 2 and mfcc.size else (),
        mfcc_delta_means=tuple(float(v) for v in np.abs(mfcc_delta).mean(axis=1))
        if mfcc_delta.ndim == 2 and mfcc_delta.size else (),
        chroma_means=tuple(float(v) for v in chroma_means),
        chroma_entropy=entropy, chroma_concentration=concentration,
        tempo_bpm=tempo_bpm, onset_rate_hz=onset_rate,
        duration_s=float(duration),
    )


def _va_adjustments(f: LibrosaFeatures) -> tuple[float, float]:
    """Small documented VA nudges from dimensions ProsodyFeatures lacks.

    Returns (d_valence, d_arousal), each clipped to ±0.25 so the shared
    classifier curve stays dominant and backends remain comparable.
    """
    loud = _sigmoid((f.rms_db + 24.0) / 6.0)
    # Expressive pitch movement: arousing, and positive unless harsh.
    expressive = math.tanh((f.f0_std_semitones - 1.5) / 1.5)
    # Spectral-contrast harshness (peaks far above valleys + loud):
    # the angry/disgust direction the baseline only approximates via
    # centroid. Contrast on speech typically sits ~10-30.
    harsh = _sigmoid((f.spectral_contrast_mean - 22.0) / 6.0) * loud
    # Speech-rate proxies.
    onset = math.tanh((f.onset_rate_hz - 2.5) / 2.5)
    tempo = math.tanh((f.tempo_bpm - 100.0) / 60.0) if f.tempo_bpm > 0 else 0.0
    # Timbral dynamics (MFCC variability), not MFCC means — see docstring.
    mfcc_var = float(np.mean(f.mfcc_stds)) if f.mfcc_stds else 0.0
    timbre_dyn = math.tanh((mfcc_var - 8.0) / 8.0)
    # Tonal concentration: weak cue on speech, tiny weight by design.
    tonal = float(np.clip((f.chroma_concentration - 0.15) / 0.35, -1, 1))

    d_arousal = (0.10 * expressive + 0.12 * onset + 0.05 * tempo
                 + 0.05 * harsh + 0.06 * timbre_dyn)
    d_valence = (0.06 * expressive * (1.0 - harsh) - 0.18 * harsh
                 + 0.04 * tonal)
    return (float(np.clip(d_valence, -0.25, 0.25)),
            float(np.clip(d_arousal, -0.25, 0.25)))


def _load_librosa():
    try:
        import librosa
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return librosa


class LibrosaBackend:
    """librosa features -> shared VA classifier + documented adjustments."""

    name = "librosa"

    def __init__(self, codebook: Codebook | None = None,
                 classifier: EmotionClassifier | None = None,
                 librosa_module=None):
        """
        Args:
            librosa_module: injected librosa (or fake with the same API
                surface). When None, librosa is lazy-imported on first
                predict; constructing the backend never imports it.
        """
        self.classifier = classifier or EmotionClassifier(codebook)
        self._librosa = librosa_module

    @property
    def loaded(self) -> bool:
        return self._librosa is not None

    def _module(self):
        if self._librosa is None:
            self._librosa = _load_librosa()
        return self._librosa

    def extract_features(self, waveform,
                         sample_rate: int = 16000) -> LibrosaFeatures:
        return extract_librosa_features(waveform, sample_rate,
                                        librosa_module=self._module())

    def predict(self, waveform, sample_rate: int = 16000) -> EmotionResult:
        feats = self.extract_features(waveform, sample_rate)
        valence, arousal = self.classifier.valence_arousal(
            feats.to_prosody_features())
        d_valence, d_arousal = _va_adjustments(feats)
        return self.classifier.classify_va(valence + d_valence,
                                           arousal + d_arousal)

    def predict_batch(self, waveforms, sample_rate: int = 16000) -> list:
        return [self.predict(w, sample_rate) for w in waveforms]
