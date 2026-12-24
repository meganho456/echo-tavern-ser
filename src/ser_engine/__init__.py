"""ser_engine — clean-room speech-emotion engine for tabletop games.

Original implementation (2026 rewrite). Baseline prosody classifier today;
v0.2.0 adds the emotion2vec+ backend + hybrid fusion, v0.3.0 the librosa
feature backend, behind the Backend interface (lazy optional imports; see
backends/). See README.md for architecture and roadmap.
"""
from .codebook import Codebook, SoundscapeParams
from .classifier import EmotionClassifier, EmotionResult
from .features import ProsodyFeatures, extract_features
from .streaming import StreamingEngine
from .backends import (Backend, Emotion2VecBackend, HybridBackend,
                       LibrosaBackend, LibrosaFeatures, ProsodyBackend,
                       extract_librosa_features, make_backend)

__all__ = [
    "Codebook", "SoundscapeParams",
    "EmotionClassifier", "EmotionResult",
    "ProsodyFeatures", "extract_features",
    "StreamingEngine",
    "Backend", "ProsodyBackend", "Emotion2VecBackend", "HybridBackend",
    "LibrosaBackend", "LibrosaFeatures", "extract_librosa_features",
    "make_backend",
]
__version__ = "0.3.0"
