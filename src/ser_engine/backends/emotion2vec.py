"""emotion2vec+ backend via FunASR (v0.2.0 milestone).

emotion2vec+ (``iic/emotion2vec_plus_large`` on ModelScope) is pretrained
specifically for speech emotion and outputs 9 classes. FunASR returns labels
in combined Chinese/English form, e.g.::

    [{"labels": ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy",
                  "中立/neutral", "其他/other", "难过/sad", "吃惊/surprised",
                  "<unk>"],
      "scores": [...9 floats...]}]

(``extract_embedding=True`` adds ``"feats"``.) Label parsing here is
defensive: combined "中文/english", English-only, Chinese-only and ``<unk>``
variants all map correctly.

Design constraints honoured:
- **Lazy loading.** Importing this module never imports torch/funasr and
  never downloads weights. The model loads on first ``predict`` (or explicit
  ``load()``), so the baseline engine and test suite run anywhere.
- **Dependency injection.** ``model_factory`` lets tests (or an ONNX/CoreML
  runtime later) supply the model object; production code path is identical.
- **Honest fallback.** ``other``/``unknown`` winning means the model abstains:
  fall back to the prosody backend if one was provided, else return calm at
  low confidence rather than inventing an emotion.

Label mapping to the 10 codebook tones (see README table): emotion2vec+ has
no tense/awe/humor classes — those tones get zero mass from this backend
alone and are recovered by HybridBackend fusion with prosody.

Intensity heuristic (documented, tunable): emotion2vec+ gives no intensity,
so intensity blends (a) the top-1 vs top-2 score margin (decisive = intense)
and (b) prosody loudness of the same waveform. Valence/arousal are the
codebook prototypes weighted by mapped class scores.
"""
from __future__ import annotations

import math

import numpy as np

from ..classifier import EmotionResult
from ..codebook import TONES, Codebook
from ..features import extract_features
from .base import intensity_from_arousal, resample_to_16k

MODEL_ID = "iic/emotion2vec_plus_large"

# emotion2vec+ class -> codebook tone (None = abstain / fallback)
LABEL_MAP = {
    "angry": "angry", "disgusted": "disgust", "fearful": "fear",
    "happy": "joy", "neutral": "calm", "sad": "sad", "surprised": "surprise",
    "other": None, "unknown": None,
}
# Chinese label variants as returned by FunASR (combined or standalone)
_ZH_LABEL_MAP = {
    "生气": "angry", "厌恶": "disgust", "恐惧": "fear", "开心": "joy",
    "中立": "calm", "难过": "sad", "吃惊": "surprise",
    "其他": None, "未知": None,
}
_ABSTAIN = (None,)

INSTALL_HINT = (
    "emotion2vec+ backend needs the optional ML stack (funasr + torch), "
    "which is not installed. Install it with:\n"
    "    pip install -r requirements-ml.txt\n"
    "Weights (~1 GB for emotion2vec_plus_large) download from ModelScope on "
    "first predict(). The prosody backend works without any of this."
)


def _normalise_label(raw: str):
    """Map one raw FunASR label to a codebook tone, or None to abstain.

    Handles "生气/angry", "angry", "生气", "<unk>", "unknown", case/space
    variants. Unrecognised labels abstain rather than guess.
    """
    text = str(raw).strip().lower()
    if text in ("<unk>", "unk", "unknown", ""):
        return None
    for token in text.replace("／", "/").split("/"):
        token = token.strip()
        if token in LABEL_MAP:
            return LABEL_MAP[token]
        if token in _ZH_LABEL_MAP:
            return _ZH_LABEL_MAP[token]
    return None


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:  # only reached when torch exists (real model path)
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class Emotion2VecBackend:
    """FunASR emotion2vec+ behind the Backend interface."""

    name = "emotion2vec"

    def __init__(self, codebook: Codebook | None = None,
                 fallback=None, model_factory=None,
                 model_id: str = MODEL_ID, device: str = "auto"):
        """
        Args:
            fallback: backend used when emotion2vec+ abstains
                (other/unknown wins), e.g. ProsodyBackend(). Optional.
            model_factory: callable(device) -> model object with
                ``generate(input, granularity, extract_embedding)``.
                Injection seam for tests / alternative runtimes; when None,
                FunASR AutoModel is lazy-imported on first use.
            device: "cpu" | "cuda" | "mps" | "auto".
        """
        self.codebook = codebook or Codebook.default()
        self.fallback = fallback
        self.model_factory = model_factory
        self.model_id = model_id
        self.device = device
        self._model = None

    # -- lazy model loading -------------------------------------------------
    def load(self):
        """Load the model now (otherwise loads on first predict)."""
        if self._model is not None:
            return self._model
        device = _resolve_device(self.device)
        if self.model_factory is not None:
            self._model = self.model_factory(device)
            return self._model
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ImportError(INSTALL_HINT) from exc
        self._model = AutoModel(model=self.model_id, device=device,
                                disable_update=True)
        return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    # -- inference ----------------------------------------------------------
    def _generate(self, waveform16k: np.ndarray, extract_embedding: bool):
        model = self.load()
        result = model.generate(
            input=waveform16k, granularity="utterance",
            extract_embedding=extract_embedding)
        # FunASR returns a list of per-utterance dicts; accept dict too.
        if isinstance(result, (list, tuple)):
            if not result:
                raise RuntimeError("emotion2vec+ returned no results")
            result = result[0]
        return result

    def extract_embedding(self, waveform, sample_rate: int = 16000) -> np.ndarray:
        """Utterance embedding (for a future linear valence/arousal head)."""
        x = resample_to_16k(waveform, sample_rate)
        result = self._generate(x, extract_embedding=True)
        feats = result.get("feats") if isinstance(result, dict) else None
        if feats is None:
            raise RuntimeError(
                "model returned no 'feats'; extract_embedding unsupported "
                "by this model/runtime")
        return np.asarray(feats, dtype=np.float64).ravel()

    def predict(self, waveform, sample_rate: int = 16000) -> EmotionResult:
        x = resample_to_16k(waveform, sample_rate)
        result = self._generate(x, extract_embedding=False)
        labels = result.get("labels", [])
        scores = [float(s) for s in result.get("scores", [])]
        if len(labels) != len(scores) or not labels:
            raise RuntimeError(
                f"unexpected emotion2vec+ output: labels={labels!r} "
                f"scores={scores!r}")

        # Map 9 classes onto 10 codebook tones; track abstain mass.
        tone_scores = {t: 0.0 for t in TONES}
        abstain_mass = 0.0
        for label, score in zip(labels, scores):
            tone = _normalise_label(label)
            if tone in _ABSTAIN:
                abstain_mass += score
            else:
                tone_scores[tone] += score

        top_tone = max(tone_scores, key=tone_scores.get)
        if abstain_mass > tone_scores[top_tone]:
            # Model abstains (other/unknown won).
            if self.fallback is not None:
                return self.fallback.predict(x, 16000)
            return EmotionResult(
                tone="calm", intensity=1,
                confidence=float(max(0.0, 1.0 - abstain_mass)),
                valence=self.codebook.valence_arousal("calm")[0],
                arousal=self.codebook.valence_arousal("calm")[1],
                scores={t: (1.0 if t == "calm" else 0.0) for t in TONES})

        # Renormalise over mapped tones for a proper 10-tone distribution.
        total = sum(tone_scores.values()) or 1.0
        class_scores = {t: s / total for t, s in tone_scores.items()}
        ranked = sorted(class_scores.values(), reverse=True)
        margin = ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)

        # Valence/arousal: codebook prototypes weighted by class scores.
        valence = sum(class_scores[t] * self.codebook.valence_arousal(t)[0]
                      for t in TONES)
        arousal = sum(class_scores[t] * self.codebook.valence_arousal(t)[1]
                      for t in TONES)

        # Intensity: decisive margin + loudness of the same waveform.
        loud = 1.0 / (1.0 + math.exp(-(extract_features(x, 16000).rms_db + 28.0) / 6.0))
        intensity_score = 0.55 * margin + 0.45 * loud
        intensity = 1 if intensity_score < 0.30 else (2 if intensity_score < 0.55 else 3)
        # Never report a high-arousal tone at intensity 1 if arousal is high.
        intensity = max(intensity, intensity_from_arousal(arousal) if arousal > 0.75 else 1)

        return EmotionResult(
            tone=top_tone, intensity=intensity,
            confidence=float(class_scores[top_tone]),
            valence=float(np.clip(valence, -1, 1)),
            arousal=float(np.clip(arousal, 0, 1)),
            scores=class_scores)

    def predict_batch(self, waveforms, sample_rate: int = 16000) -> list:
        return [self.predict(w, sample_rate) for w in waveforms]
