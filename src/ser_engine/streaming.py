"""Sliding-window streaming with smoothing + hysteresis.

Live narration must not make the soundscape flicker: a new tone only takes
over after it wins `confirm_windows` consecutive windows (or wins by a large
margin), and intensity moves one step at a time. This is the layer that
turns per-window classifications into stable game state.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .classifier import EmotionClassifier, EmotionResult
from .codebook import Codebook


@dataclass
class StreamState:
    tone: str
    intensity: int
    confidence: float
    windows_seen: int
    changed: bool  # tone/intensity changed on this update


class StreamingEngine:
    def __init__(
        self,
        sample_rate: int = 16000,
        window_seconds: float = 1.5,
        hop_seconds: float = 0.5,
        confirm_windows: int = 2,
        override_margin: float = 0.35,
        classifier: EmotionClassifier | None = None,
        codebook: Codebook | None = None,
    ):
        self.sr = sample_rate
        self.window = int(window_seconds * sample_rate)
        self.hop = int(hop_seconds * sample_rate)
        self.confirm_windows = confirm_windows
        self.override_margin = override_margin
        self.codebook = codebook or Codebook.default()
        self.classifier = classifier or EmotionClassifier(self.codebook)
        self._buffer = np.zeros(0, dtype=np.float64)
        self._since_window = 0
        self._current: EmotionResult | None = None
        self._pending_tone: str | None = None
        self._pending_count = 0
        self._windows = 0
        self._history: deque = deque(maxlen=50)

    def push(self, chunk) -> StreamState | None:
        """Feed audio; returns new state when a window was analysed, else None."""
        x = np.asarray(chunk, dtype=np.float64).ravel()
        if x.size and np.max(np.abs(x)) > 1.5:
            x = x / 32768.0
        self._buffer = np.concatenate([self._buffer, x])[-self.window * 2:]
        self._since_window += len(x)
        if len(self._buffer) < self.window or self._since_window < self.hop:
            return None
        self._since_window = 0
        result = self.classifier.classify(self._buffer[-self.window:], self.sr)
        return self._update(result)

    def _update(self, result: EmotionResult) -> StreamState:
        self._windows += 1
        self._history.append(result)
        changed = False
        if self._current is None:
            self._current = result
            changed = True
        elif result.tone == self._current.tone:
            self._pending_tone, self._pending_count = None, 0
            # intensity moves at most one step per window
            step = int(np.sign(result.intensity - self._current.intensity))
            if step:
                changed = True
            self._current = EmotionResult(
                tone=result.tone, intensity=self._current.intensity + step,
                confidence=result.confidence, valence=result.valence,
                arousal=result.arousal, scores=result.scores)
        else:
            margin = result.confidence - self._current.confidence
            if result.tone == self._pending_tone:
                self._pending_count += 1
            else:
                self._pending_tone, self._pending_count = result.tone, 1
            if self._pending_count >= self.confirm_windows or margin > self.override_margin:
                self._current = result
                self._pending_tone, self._pending_count = None, 0
                changed = True
        c = self._current
        return StreamState(c.tone, c.intensity, c.confidence, self._windows, changed)

    def soundscape(self):
        """Current soundscape parameters from the codebook, or None pre-audio."""
        if self._current is None:
            return None
        return self.codebook.soundscape(self._current.tone, self._current.intensity)
