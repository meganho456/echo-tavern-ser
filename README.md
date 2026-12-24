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
Feature front-end ── baseline: numpy prosody (features.py)
      │              roadmap: emotion2vec+ / SenseVoiceSmall embeddings
      ▼
EmotionClassifier ── valence/arousal estimate -> tone + intensity (classifier.py)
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
```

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
2. **Embedding backend**: emotion2vec+ embeddings behind the same
   `EmotionClassifier` interface; train valence/arousal head; compare against
   HuBERT/wav2vec2 baselines on WA/UA/macro-F1.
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
examples/demo.py        synthetic-signal demo
tests/test_engine.py    synthetic-signal tests (no external data)
```
