"""Emotion backends: prosody baseline, emotion2vec+, hybrid fusion.

Importing this package never imports torch/funasr; the ML stack loads lazily
on first emotion2vec+ predict (see emotion2vec.py).
"""
from .base import Backend, ProsodyBackend, resample_to_16k
from .emotion2vec import Emotion2VecBackend
from .hybrid import HybridBackend

__all__ = ["Backend", "ProsodyBackend", "Emotion2VecBackend",
           "HybridBackend", "resample_to_16k"]


def make_backend(name: str):
    """Construct a backend by CLI name: prosody | emotion2vec | hybrid."""
    if name == "prosody":
        return ProsodyBackend()
    if name == "emotion2vec":
        return Emotion2VecBackend(fallback=ProsodyBackend())
    if name == "hybrid":
        return HybridBackend()
    raise ValueError(f"unknown backend {name!r}; expected prosody|emotion2vec|hybrid")
