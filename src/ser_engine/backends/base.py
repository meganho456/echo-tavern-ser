"""Backend interface (v0.2.0).

Every emotion backend — prosody baseline, emotion2vec+, hybrid fusion, and
future SenseVoice/ONNX exports — implements one method::

    predict(waveform, sample_rate=16000) -> EmotionResult

``EmotionResult`` carries tone (one of the 10 codebook tones), intensity
1..3, confidence, valence (-1..1), arousal (0..1) and ``class_scores``
(tone -> probability over all 10 tones, summing to 1). Game/streaming code
depends only on this interface, so backends are swappable and comparable on
the same evaluation harness (``ser_engine.evaluate``).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..classifier import EmotionClassifier, EmotionResult
from ..codebook import Codebook

__all__ = ["Backend", "ProsodyBackend", "EmotionResult", "resample_to_16k",
           "intensity_from_arousal"]


@runtime_checkable
class Backend(Protocol):
    """Structural interface for emotion backends."""

    name: str

    def predict(self, waveform, sample_rate: int = 16000) -> EmotionResult:
        """Classify one utterance/window of mono audio."""
        ...

    def predict_batch(self, waveforms, sample_rate: int = 16000) -> list:
        """Classify several utterances; default loops over ``predict``."""
        return [self.predict(w, sample_rate) for w in waveforms]


def intensity_from_arousal(arousal: float) -> int:
    """Shared arousal -> intensity 1..3 quantisation (matches baseline)."""
    return 1 if arousal < 0.38 else (2 if arousal < 0.68 else 3)


def resample_to_16k(waveform, sample_rate: int) -> np.ndarray:
    """Resample mono audio to 16 kHz with numpy linear interpolation.

    No scipy dependency. Linear interpolation is adequate for emotion
    features (it is not studio-grade audio resampling; anti-aliasing is
    limited), and every backend here consumes 16 kHz mono float audio.
    Integer PCM input (e.g. int16 range) is normalised to float [-1, 1].
    """
    x = np.asarray(waveform, dtype=np.float64).ravel()
    if x.size == 0:
        return np.zeros(1, dtype=np.float32)
    if np.max(np.abs(x)) > 1.5:  # looks like int16 PCM
        x = x / 32768.0
    if sample_rate == 16000:
        return x.astype(np.float32)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    duration = len(x) / sample_rate
    n_out = max(1, int(round(duration * 16000)))
    positions = np.linspace(0.0, len(x) - 1, n_out)
    return np.interp(positions, np.arange(len(x)), x).astype(np.float32)


class ProsodyBackend:
    """The v0.1.0 numpy prosody classifier behind the Backend interface.

    Zero ML dependencies; always available. Serves as the floor every
    embedding backend must beat, and as the fallback when a transformer
    backend returns other/unknown.
    """

    name = "prosody"

    def __init__(self, codebook: Codebook | None = None,
                 classifier: EmotionClassifier | None = None):
        self.classifier = classifier or EmotionClassifier(codebook)

    def predict(self, waveform, sample_rate: int = 16000) -> EmotionResult:
        x = resample_to_16k(waveform, sample_rate)
        return self.classifier.classify(x, 16000)

    def predict_batch(self, waveforms, sample_rate: int = 16000) -> list:
        return [self.predict(w, sample_rate) for w in waveforms]
