# Changelog

## v0.3.0 — librosa feature backend

- **LibrosaBackend** (`backends/librosa_backend.py`, CLI `--backend
  librosa`, `make_backend("librosa")`): frame-level f0 track (YIN +
  piptrack voicing, f0 median/range/variability in semitones), MFCC
  means/stds/deltas, spectral contrast, chroma (+ entropy/concentration),
  tempo/onset rate, frame RMS/ZCR/centroid/rolloff. Lazy import with a
  clear install hint; `librosa_module` injection seam for tests.
- **Design**: librosa features fold into an improved `ProsodyFeatures`
  and run through the *same* VA classifier as the numpy baseline (so
  backends stay comparable on the eval harness), plus small clipped
  (±0.25) documented VA adjustments from dimensions the baseline cannot
  express: f0 expressiveness, onset-rate/tempo speech-rate proxies,
  spectral-contrast harshness, MFCC variability, chroma concentration
  (tiny weight — weak cue on speech). MFCC/chroma means are carried in
  the fixed 73-dim `feature_vector()` (`FEATURE_NAMES`) for a future
  trained VA head, not hand-mapped to valence/arousal.
- `EmotionClassifier.classify_va()` split out of `classify_features()`
  so richer front-ends share the exact prototype/softmax/intensity
  mapping. No behaviour change for existing backends.
- **Tests**: 6 new mock-based tests (injected FakeLibrosa with the real
  API surface: calm-vs-tense direction, feature vector shape/finiteness,
  silence/short-clip safety, tempo/onset failure degradation, lazy-import
  hint, factory/CLI registration). Full suite passes with no librosa
  installed.
- `requirements-ml.txt` adds `librosa>=0.10` (or install librosa alone
  for just this backend); base install stays numpy-only. Package
  version 0.3.0.

Status: code complete and mock-tested; librosa is not installed in this
environment, so real-librosa validation (feature sanity + WA/UA/macro-F1
vs the prosody floor on labelled clips) is still pending — same caveat
as emotion2vec+ real weights. **SenseVoice backend remains pending**
(roadmap item 3, not part of this release); on-device export likewise.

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
