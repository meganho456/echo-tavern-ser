# ser-rewrite — Clean-Room Speech-Emotion Engine

Original, from-scratch speech-emotion recognition (SER) engine for a
tabletop game (*Echo Tavern* / TableTalk-style live narration): listen to the
game master's voice, estimate **tone × intensity**, and drive a matching
soundscape in real time.

> **Clean-room note.** This codebase was written from scratch in Dec 2026. It
> contains no code from any prior team project. It reuses only general
> published methods (prosody features, dimensional valence/arousal models,
> transformer speech embeddings) and Megan Ho's own research direction.
> Before any commercial release, model-weight licenses below must be verified.

## Why this beats a 2026 HuBERT/wav2vec2-only pipeline

The 2026 approach — fine-tune HuBERT or wav2vec2 embeddings, classify into
discrete emotions, trigger sounds — was a sound proof of concept. This rewrite
keeps what worked (transformer embeddings + a tone/intensity codebook) and
fixes its structural limits:

| Dimension | 2026 pipeline | This rewrite |
|---|---|---|
| Embeddings | HuBERT / wav2vec2 (English-centric, ASR-pretrained) | **emotion2vec+** embeddings (pretrained specifically for emotion, multilingual) with HuBERT/wav2vec2 kept as comparison baselines |
| Front-end | Offline clips | **SenseVoiceSmall via sherpa-onnx**: streaming ASR + emotion + audio events in one small model — transcript, emotion and events (laughter, applause, music) from the same pass |
| Output space | Discrete labels only | **Dimensional valence/arousal head** + discrete tone: smooth soundscape morphing instead of hard label flips; intensity is continuous, then quantised to the codebook's 1–3 |
| Streaming | Whole-utterance classification | **VAD-gated sliding windows** (1.5 s window / 0.5 s hop) with smoothing + hysteresis, so the soundscape never flickers mid-sentence |
| Deployment | Server-side Python | **On-device ONNX / CoreML int8**: offline, private (voice never leaves the phone), <300 ms target latency — a store-listing selling point |
| Languages | English | **EN + ZH** from day one (emotion2vec+/SenseVoice are multilingual; the game ships bilingual) |
| Evaluation | Accuracy on clips | WA / UA / macro-F1 + confusion matrix + **latency benchmark** + streaming stability (flips/minute), same harness for every backend |

## Architecture

```
mic / audio chunks
      │
      ▼
StreamingEngine ── VAD gate, sliding windows, hysteresis (streaming.py)
      │
      ▼
Backend (backends/) ── prosody baseline (numpy, always available)
      │                librosa features (lazy import, v0.3.0)
      │                emotion2vec+ via FunASR (lazy ML import, v0.2.0)
      │                hybrid fusion 0.7/0.3 (fear-vs-tense separator)
      ▼
EmotionResult ── tone + intensity + valence/arousal + class_scores
      │
      ▼
Codebook v2 ── tone × intensity -> soundscape params (codebook.py + codebook_v2.json)
      │
      ▼
Game audio layer ── tempo / density / brightness / reverb / layers (Unity)
```

The baseline classifier is a transparent prosody scorer (loudness, pitch,
brightness, dynamics → valence/arousal → nearest codebook prototype). It is
deliberately simple: it makes the whole system runnable and testable today,
and sets the floor embedding backends must beat on the same harness
(`evaluate.py`). It is **not** a trained SER model.

## Quick start

```bash
pip install -r requirements.txt          # numpy only for the baseline
PYTHONPATH=src python3 examples/demo.py  # synthetic calm/tense/joy/... demo
PYTHONPATH=src python3 tests/test_engine.py
PYTHONPATH=src python3 tests/test_backends.py   # mock-based, no torch needed
PYTHONPATH=src python3 tests/test_librosa_backend.py  # mock-based, no librosa needed
PYTHONPATH=src python3 -m ser_engine.cli predict narration.wav --backend prosody
PYTHONPATH=src python3 -m ser_engine.cli benchmark --backend prosody
```

## v0.2.0 — emotion2vec+ backend (major milestone)

Three interchangeable backends behind one interface
(`predict(waveform, sample_rate) -> EmotionResult`):

| Backend | Needs | Strength |
|---|---|---|
| `prosody` | numpy only | always available; intensity/arousal; covers tense/awe/humor |
| `emotion2vec` | `requirements-ml.txt` + weights | trained emotion classes; separates fear-vs-tense, angry-vs-tense |
| `hybrid` | ML stack | 0.7 emotion2vec + 0.3 prosody fusion — recommended for the game |

```bash
pip install -r requirements-ml.txt       # funasr + torch (separate, optional)
PYTHONPATH=src python3 -m ser_engine.cli predict narration.wav --backend hybrid
# first run downloads iic/emotion2vec_plus_large (~1 GB) from ModelScope
```

```python
from ser_engine import make_backend
backend = make_backend("hybrid")          # or "prosody" / "emotion2vec"
result = backend.predict(waveform, sample_rate=16000)
result.tone, result.intensity, result.class_scores   # e.g. "fear", 3, {...}
```

Design points: **lazy loading** (importing the package never imports torch or
downloads weights; clear install hint if the ML stack is missing),
**abstain fallback** (emotion2vec+ `other`/`unknown` winning defers to
prosody instead of inventing an emotion), **embedding extraction**
(`extract_embedding()`) for a future linear valence/arousal head, and
**mock-tested** — the full suite passes with no torch installed via an
injected fake FunASR model.

### Label mapping: emotion2vec+ 9 classes -> codebook 10 tones

| emotion2vec+ | codebook tone | | emotion2vec+ | codebook tone |
|---|---|---|---|---|
| 生气/angry | angry | | 中立/neutral | calm |
| 厌恶/disgusted | disgust | | 难过/sad | sad |
| 恐惧/fearful | fear | | 吃惊/surprised | surprise |
| 开心/happy | joy | | 其他/other, `<unk>` | abstain -> prosody fallback |

emotion2vec+ has no tense/awe/humor classes; hybrid fusion recovers those
from prosody. Intensity (absent from emotion2vec+) is derived from score
margin + loudness; valence/arousal are score-weighted codebook prototypes.

> **Honest status.** v0.2.0 code is complete and mock-tested, but has not yet
> run against real weights in this environment (no torch here). Next step —
> validate on Megan's machine:
>
> ```bash
> pip install -r requirements-ml.txt
> PYTHONPATH=src python3 -m ser_engine.cli predict <a-real-narration.wav> --backend hybrid
> PYTHONPATH=src python3 -m ser_engine.cli benchmark --backend hybrid
> ```
>
> then record WA/UA/macro-F1 on labelled clips (IEMOCAP/CASIA-style) vs the
> prosody floor on the same harness, and tune fusion weights/intensity
> thresholds from those numbers.

## v0.3.0 — librosa feature backend

A fourth backend between the numpy baseline and the transformer: no model
weights, no training data, but a professional feature front-end.

```bash
pip install librosa>=0.10                # just this backend (pulls numba/scipy)
PYTHONPATH=src python3 -m ser_engine.cli predict narration.wav --backend librosa
PYTHONPATH=src python3 -m ser_engine.cli benchmark --backend librosa
```

| | `prosody` (numpy) | `librosa` (v0.3.0) |
|---|---|---|
| Pitch | one autocorrelation estimate per window | YIN f0 track + piptrack voicing; median, range, variability (semitones) |
| Spectrum | one FFT centroid/rolloff | frame-mean centroid/rolloff/ZCR + spectral contrast |
| Timbre/tonality | — | MFCC means/stds/deltas, chroma + entropy/concentration |
| Rhythm | frame-RMS dynamics | + tempo and onset rate (speech-rate proxies) |
| VA mapping | classifier curve | **same** classifier curve on improved features, + small clipped (±0.25) documented adjustments for f0 expressiveness, onset/tempo, contrast harshness, MFCC variability |
| Needs | numpy | librosa (lazy import; clear install hint if missing) |

Design points: sharing the baseline's VA curve keeps the backends directly
comparable on the eval harness (delta = front-end, not a new heuristic);
MFCC/chroma *means* are not hand-mapped to valence/arousal (speaker/channel
dependent) — they are exposed, with everything else, as a fixed 73-dim
`feature_vector()` (`FEATURE_NAMES` in `backends/librosa_backend.py`) for a
future trained VA head, mirroring emotion2vec+'s `extract_embedding()`.

> **Honest status.** v0.3.0 is code-complete and mock-tested (injected
> FakeLibrosa; suite passes with no librosa installed), but has not yet run
> against real librosa in this environment. Validate on Megan's machine:
> `pip install librosa>=0.10`, then predict/benchmark above and record
> WA/UA/macro-F1 vs the prosody floor on labelled clips. It is still
> hand-crafted features + heuristics, not a trained SER model, and does not
> replace emotion2vec+/hybrid. **SenseVoice (roadmap item 3) is still
> pending** — not part of v0.3.0.

## Codebook v3

`codebook_v2.json` (version field 3.0, filename kept for path stability) is an
original design: ten tones
（平静 calm / 欢乐 joy / 紧张 tense / 悲伤 sad / 愤怒 angry / 惊讶 surprise /
恐惧 fear / 厌恶 disgust / 敬畏 awe / 幽默 humor)
× intensity 1–3, each mapped to soundscape parameters
(tempo_bpm, density, brightness, reverb, gain_db), named audio layers, and a
game effect. Intensity modifiers scale parameters monotonically, so the
soundscape intensifies smoothly with the narrator's voice.

## License notes — verify before commercial use

- **This code**: MIT (see `LICENSE`).
- **emotion2vec / emotion2vec+**: code and weights are distributed via
  FunASR/ModelScope. The FunASR model license is *not* plain MIT for all
  weights — **verify the exact weight license** for commercial/game use.
- **SenseVoiceSmall**: also FunASR-family; same verification needed.
  sherpa-onnx runtime itself is Apache-2.0.
- **HuBERT / wav2vec2** base models (Meta, via Hugging Face): generally
  MIT-licensed code/weights, but check the specific checkpoint card.
- Training corpora (IEMOCAP, MSP-Podcast, CASIA, etc.) each carry their own
  research/commercial terms — a model trained on research-only data may
  inherit restrictions. Track provenance per checkpoint.

## Roadmap

1. **Now (baseline)**: prosody engine + codebook + streaming + eval harness. ✅
2. **Embedding backend** ✅ v0.2.0: emotion2vec+ + hybrid fusion behind the
   Backend interface. Remaining: real-weights validation, valence/arousal
   head on embeddings, HuBERT/wav2vec2 comparison on WA/UA/macro-F1.
3. **Streaming ASR+emotion**: SenseVoiceSmall via sherpa-onnx; use transcript
   keywords (dragon, storm, tavern...) as a second signal beside emotion.
4. **On-device**: ONNX int8 + CoreML export, latency/battery benchmark on
   iPhone; Unity plugin bridge (mic -> engine -> AudioMixer parameters).
5. **Game integration**: Echo Tavern microphone mode; accessibility modes
   (visual waveform for deaf players, intensity slider instead of voice).
6. **GSoC 2027**: propose continuing this as a HumanAI project — either this
   clean-room rewrite or, with permission, the original team codebase —
   with the eval harness numbers as proposal evidence.

## Layout

```
codebook_v2.json        tone × intensity -> soundscape mapping
src/ser_engine/
  codebook.py           load/validate codebook, soundscape lookup
  features.py           numpy prosody features (RMS, ZCR, centroid, pitch...)
  classifier.py         baseline valence/arousal -> tone/intensity
  streaming.py          sliding windows + hysteresis
  evaluate.py           WA/UA/macro-F1, confusion matrix, latency
  cli.py                predict / benchmark command line
  backends/             Backend interface + prosody / librosa / emotion2vec+ / hybrid
examples/demo.py        synthetic-signal demo
tests/test_engine.py    synthetic-signal tests (no external data)
tests/test_backends.py  mock-based backend tests (no torch needed)
tests/test_librosa_backend.py  mock-based librosa tests (no librosa needed)
requirements-ml.txt     optional funasr/torch/librosa stack
CHANGELOG.md            release history
```
