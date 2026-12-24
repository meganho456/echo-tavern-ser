# Changelog

## v0.2.0 — emotion2vec+ backend (major milestone)

- **Backend interface** (`ser_engine.backends`): `predict(waveform, sample_rate)
  -> EmotionResult` with tone / intensity / confidence / valence / arousal /
  `class_scores` over all 10 codebook tones. `ProsodyBackend` wraps the
  v0.1.0 baseline behind the same interface.
- **Emotion2VecBackend**: FunASR `iic/emotion2vec_plus_large`, lazy-loaded on
  first predict (importing the package never imports torch or downloads
  weights); clear install hint when the ML stack is missing. Defensive label
  parsing for FunASR's combined 中文/english labels; 9 classes mapped to the
  10 codebook tones; `other`/`unknown` abstains to the prosody fallback.
  Intensity from score margin + loudness; valence/arousal from
  score-weighted codebook prototypes; `extract_embedding()` for a future
  linear head; cpu/cuda/mps device selection; batch predict; numpy 16 kHz
  resampling (no scipy).
- **HybridBackend**: weighted fusion (default 0.7 emotion2vec / 0.3 prosody)
  — the trained model separates fear-vs-tense and angry-vs-tense, prosody
  supplies intensity and the tones emotion2vec+ lacks (tense/awe/humor).
- **CLI**: `python -m ser_engine.cli predict file.wav --backend
  prosody|emotion2vec|hybrid` and `benchmark` (synthetic sanity + latency),
  WAV reading via stdlib only.
- **Tests**: 10 new mock-based backend tests (injected FakeFunASRModel; all 9
  label mappings, fallback, fusion, lazy-import error, resample, CLI) — the
  full suite passes with no torch installed.
- `requirements-ml.txt` split out; base install stays numpy-only.

Status: code complete and mock-tested. Real-weights validation (accuracy on
labelled speech + latency) is the next step on a machine with the ML stack —
exact commands in README.

## v0.1.0 — clean-room baseline

- Original numpy prosody engine: features (RMS/pitch/centroid/dynamics),
  valence/arousal classifier over 10 tones × intensity 1–3, codebook v3
  soundscape mapping, streaming engine with hysteresis, evaluation harness
  (WA/UA/macro-F1, confusion matrix, latency), synthetic-signal tests + demo.
- MIT licensed; no code from any prior team project.
