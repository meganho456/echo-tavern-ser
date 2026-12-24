"""ser_engine — clean-room speech-emotion engine for tabletop games.

Original implementation (2026 rewrite). Baseline prosody classifier today;
transformer-embedding backends (emotion2vec+, SenseVoiceSmall) plug in behind
the same interface. See README.md for architecture and roadmap.
"""
from .codebook import Codebook, SoundscapeParams
from .classifier import EmotionClassifier, EmotionResult
from .features import ProsodyFeatures, extract_features
from .streaming import StreamingEngine

__all__ = [
    "Codebook", "SoundscapeParams",
    "EmotionClassifier", "EmotionResult",
    "ProsodyFeatures", "extract_features",
    "StreamingEngine",
]
__version__ = "0.1.0"
