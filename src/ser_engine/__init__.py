"""ser_engine — clean-room speech-emotion engine for tabletop games.

Original implementation (2026 rewrite). Baseline prosody classifier today;
v0.2.0 adds the emotion2vec+ backend + hybrid fusion behind the Backend
interface (lazy ML imports; see backends/). See README.md for architecture and roadmap.
"""
from .codebook import Codebook, SoundscapeParams
from .classifier import EmotionClassifier, EmotionResult
from .features import ProsodyFeatures, extract_features
from .streaming import StreamingEngine
from .backends import (Backend, Emotion2VecBackend, HybridBackend,
                       ProsodyBackend, make_backend)

__all__ = [
    "Codebook", "SoundscapeParams",
    "EmotionClassifier", "EmotionResult",
    "ProsodyFeatures", "extract_features",
    "StreamingEngine",
    "Backend", "ProsodyBackend", "Emotion2VecBackend", "HybridBackend",
    "make_backend",
]
__version__ = "0.2.0"
