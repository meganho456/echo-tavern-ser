"""Emotion backends: prosody baseline, librosa features, emotion2vec+,
hybrid fusion.

Importing this package never imports torch/funasr/librosa; optional stacks
load lazily on first predict (see emotion2vec.py / librosa_backend.py).
"""
from .base import Backend, ProsodyBackend, resample_to_16k
from .emotion2vec import Emotion2VecBackend
from .hybrid import HybridBackend
from .librosa_backend import (FEATURE_NAMES, LibrosaBackend,
                              LibrosaFeatures, extract_librosa_features)

__all__ = ["Backend", "ProsodyBackend", "Emotion2VecBackend",
           "HybridBackend", "LibrosaBackend", "LibrosaFeatures",
           "extract_librosa_features", "FEATURE_NAMES", "resample_to_16k",
           "make_backend"]


def make_backend(name: str):
    """Construct a backend by CLI name.

    prosody | librosa | emotion2vec | hybrid
    """
    if name == "prosody":
        return ProsodyBackend()
    if name == "librosa":
        return LibrosaBackend()
    if name == "emotion2vec":
        return Emotion2VecBackend(fallback=ProsodyBackend())
    if name == "hybrid":
        return HybridBackend()
    raise ValueError(f"unknown backend {name!r}; "
                         "expected prosody|librosa|emotion2vec|hybrid")
