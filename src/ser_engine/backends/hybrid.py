"""Hybrid fusion backend (v0.2.0): emotion2vec+ classes + prosody VA.

Why fuse? Each side covers the other's blind spot:

- **emotion2vec+** knows *which* emotion (trained on emotion corpora), so it
  separates the prosody baseline's known confusions: fear vs tense (both
  loud/high/shaky) and angry vs tense.
- **Prosody** knows *how much* (loudness/pitch/dynamics -> arousal/intensity)
  and covers tones emotion2vec+ has no class for: **tense, awe, humor**.
  A laughing narrator reads happy/surprised to emotion2vec+ but high-valence
  + high-dynamics to prosody — fusion lets humor win; a hushed, bright,
  reverent delivery lets awe win over calm.

Fusion is a weighted score blend over the shared 10-tone distribution::

    fused[t] ∝ w_e2v * e2v_scores[t] + w_prosody * prosody_scores[t]

Default weights w_e2v=0.7 / w_prosody=0.3: the trained model leads on tone
identity, prosody breaks ties toward tense/awe/humor and drives intensity.
Valence/arousal blend with the same weights; intensity comes from fused
arousal, floored by the emotion2vec+ intensity when it is decisive.
Weights are constructor-configurable so the eval harness can sweep them.
"""
from __future__ import annotations

import numpy as np

from ..classifier import EmotionResult
from ..codebook import TONES
from .base import ProsodyBackend, intensity_from_arousal
from .emotion2vec import Emotion2VecBackend


class HybridBackend:
    name = "hybrid"

    def __init__(self, emotion2vec: Emotion2VecBackend | None = None,
                 prosody: ProsodyBackend | None = None,
                 w_emotion2vec: float = 0.7, w_prosody: float = 0.3):
        if w_emotion2vec < 0 or w_prosody < 0 or (w_emotion2vec + w_prosody) == 0:
            raise ValueError("fusion weights must be non-negative and not both zero")
        total = w_emotion2vec + w_prosody
        self.w_e2v = w_emotion2vec / total
        self.w_prosody = w_prosody / total
        self.prosody = prosody or ProsodyBackend()
        # emotion2vec abstains -> prosody decides alone (no double fusion).
        self.emotion2vec = emotion2vec or Emotion2VecBackend(
            fallback=self.prosody)

    def predict(self, waveform, sample_rate: int = 16000) -> EmotionResult:
        e2v = self.emotion2vec.predict(waveform, sample_rate)
        pro = self.prosody.predict(waveform, sample_rate)
        fused = {t: self.w_e2v * e2v.class_scores.get(t, 0.0)
                 + self.w_prosody * pro.class_scores.get(t, 0.0)
                 for t in TONES}
        total = sum(fused.values()) or 1.0
        fused = {t: s / total for t, s in fused.items()}
        tone = max(fused, key=fused.get)
        valence = float(np.clip(
            self.w_e2v * e2v.valence + self.w_prosody * pro.valence, -1, 1))
        arousal = float(np.clip(
            self.w_e2v * e2v.arousal + self.w_prosody * pro.arousal, 0, 1))
        intensity = intensity_from_arousal(arousal)
        if e2v.confidence > 0.6:  # decisive model call floors intensity
            intensity = max(intensity, e2v.intensity)
        return EmotionResult(
            tone=tone, intensity=intensity, confidence=float(fused[tone]),
            valence=valence, arousal=arousal, scores=fused)

    def predict_batch(self, waveforms, sample_rate: int = 16000) -> list:
        return [self.predict(w, sample_rate) for w in waveforms]
