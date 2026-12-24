"""Baseline emotion classifier from prosody features.

BASELINE ONLY: a transparent rule + logistic-style scorer. It exists so the
game, streaming layer and evaluation harness work end-to-end today, and as a
floor that transformer embeddings (emotion2vec+ / SenseVoiceSmall) must beat.
It is NOT a trained SER model and must not be marketed as one.

Design: prosody -> (arousal, valence) dimensional estimate -> nearest tone
prototype from the codebook in VA space, softmax confidence. Intensity comes
from arousal + loudness. This mirrors the planned dimensional head, so the
game code does not change when embeddings replace the feature front-end.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .codebook import TONES, Codebook
from .features import ProsodyFeatures, extract_features


@dataclass(frozen=True)
class EmotionResult:
    tone: str
    intensity: int          # 1..3
    confidence: float       # softmax probability of chosen tone
    valence: float          # -1..1
    arousal: float          # 0..1 (stored -1..1 compatible: see below)
    scores: dict            # tone -> probability (10 codebook tones, sums to 1)

    @property
    def class_scores(self) -> dict:
        """Alias for ``scores`` — the backend-interface name (v0.2.0)."""
        return self.scores


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class EmotionClassifier:
    def __init__(self, codebook: Codebook | None = None):
        self.codebook = codebook or Codebook.default()
        self.prototypes = {t: self.codebook.valence_arousal(t) for t in TONES}

    # -- dimensional estimate from prosody ---------------------------------
    def valence_arousal(self, f: ProsodyFeatures) -> tuple[float, float]:
        # Arousal: loudness, pitch height, brightness, dynamics all push up.
        loud = _sigmoid((f.rms_db + 28.0) / 6.0)              # -28 dBFS midpoint
        pitch_n = _sigmoid((f.pitch_hz - 160.0) / 60.0) if f.pitch_hz else 0.4
        bright = _sigmoid((f.spectral_centroid_hz - 1100.0) / 550.0)
        dynamics = _sigmoid((f.energy_variability - 0.55) / 0.25)
        arousal = float(np.clip(0.38 * loud + 0.24 * pitch_n + 0.2 * bright + 0.18 * dynamics, 0, 1))
        # Valence: bright + voiced + moderate pitch reads positive; harsh
        # (very bright + very loud + low pitch) reads angry; dark + quiet sad.
        harsh = _sigmoid((f.spectral_centroid_hz - 2200.0) / 500.0) * loud
        dark_quiet = (1 - bright) * (1 - loud)
        valence = float(np.clip(
            0.55 * (bright - 0.5) + 0.35 * (f.voiced_ratio - 0.5)
            - 0.9 * harsh - 0.3 * dark_quiet + 0.55 * (pitch_n - 0.5),
            -1, 1))
        return valence, arousal

    def classify_features(self, f: ProsodyFeatures) -> EmotionResult:
        valence, arousal = self.valence_arousal(f)
        return self.classify_va(valence, arousal)

    def classify_va(self, valence: float, arousal: float) -> EmotionResult:
        """Nearest-prototype tone/intensity for a VA estimate (v0.3.0).

        Split out so richer front-ends (librosa backend) can adjust the
        VA estimate from extra feature dimensions while sharing the exact
        prototype/softmax/intensity mapping with the baseline.
        """
        valence = float(np.clip(valence, -1, 1))
        arousal = float(np.clip(arousal, 0, 1))
        # distance to tone prototypes (codebook arousal is 0..1-ish scale)
        logits = {}
        for tone, (pv, pa) in self.prototypes.items():
            d2 = (valence - pv) ** 2 + 1.4 * (arousal - pa) ** 2
            logits[tone] = -d2 / 0.18
        m = max(logits.values())
        exps = {t: math.exp(v - m) for t, v in logits.items()}
        total = sum(exps.values())
        scores = {t: v / total for t, v in exps.items()}
        tone = max(scores, key=scores.get)
        intensity = 1 if arousal < 0.38 else (2 if arousal < 0.68 else 3)
        return EmotionResult(
            tone=tone, intensity=intensity, confidence=float(scores[tone]),
            valence=valence, arousal=arousal, scores=scores,
        )

    def classify(self, samples, sample_rate: int = 16000) -> EmotionResult:
        return self.classify_features(extract_features(samples, sample_rate))
