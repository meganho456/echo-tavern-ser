"""Tests with synthetic signals only — no external data.

Run either way:
  PYTHONPATH=src python3 tests/test_engine.py     (plain asserts)
  PYTHONPATH=src python3 -m pytest tests/         (if pytest installed)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ser_engine import Codebook, EmotionClassifier, StreamingEngine, extract_features  # noqa: E402
from ser_engine.evaluate import latency_benchmark, metrics  # noqa: E402
from ser_engine.features import estimate_pitch  # noqa: E402

SR = 16000


def synth(freq, amp, seconds=1.5, tremolo_hz=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    x = sum((amp / k) * np.sin(2 * np.pi * k * freq * t) for k in (1, 2, 3, 4, 5))  # harmonic stack, speech-like
    if tremolo_hz:
        x *= 0.6 + 0.4 * np.sin(2 * np.pi * tremolo_hz * t)
    if noise:
        x += noise * rng.standard_normal(len(t))
    return x


def test_codebook_loads_and_maps():
    cb = Codebook.default()
    for tone in ("calm", "joy", "tense", "sad", "angry", "surprise",
                 "fear", "disgust", "awe", "humor"):
        lo, hi = cb.soundscape(tone, 1), cb.soundscape(tone, 3)
        assert hi.tempo_bpm >= lo.tempo_bpm
        assert 0 <= lo.density <= 1 and 0 <= hi.reverb <= 1
        assert lo.layers and lo.game_effect
    try:
        cb.soundscape("bored", 2)
        raise AssertionError("unknown tone should raise")
    except ValueError:
        pass


def test_pitch_estimation():
    hz, conf = estimate_pitch(synth(220, 0.3), SR)
    assert abs(hz - 220) < 12 and conf > 0.5, (hz, conf)
    hz, _ = estimate_pitch(np.zeros(SR), SR)
    assert hz == 0.0


def test_features_sane():
    quiet = extract_features(synth(110, 0.03), SR)
    loud = extract_features(synth(110, 0.5), SR)
    assert loud.rms > quiet.rms and loud.rms_db > quiet.rms_db
    assert 0 <= quiet.voiced_ratio <= 1


def test_classifier_orders_arousal():
    clf = EmotionClassifier()
    calm = clf.classify(synth(110, 0.04), SR)
    tense = clf.classify(synth(210, 0.4, tremolo_hz=9, noise=0.03), SR)
    assert tense.arousal > calm.arousal + 0.2, (calm, tense)
    assert calm.tone in ("calm", "sad"), calm
    assert tense.intensity >= calm.intensity
    assert abs(sum(tense.scores.values()) - 1.0) < 1e-6


def test_streaming_hysteresis():
    engine = StreamingEngine(sample_rate=SR, confirm_windows=2)
    states = []
    stream = np.concatenate([synth(110, 0.04, 3.0), synth(210, 0.4, 3.0, tremolo_hz=9, noise=0.03)])
    for i in range(0, len(stream), SR // 2):
        s = engine.push(stream[i:i + SR // 2])
        if s:
            states.append(s)
    assert states, "expected analysed windows"
    assert states[0].tone in ("calm", "sad"), states[0]
    assert states[-1].arousal if hasattr(states[-1], "arousal") else True
    assert engine.soundscape() is not None
    # tone must not flip every single window
    flips = sum(1 for a, b in zip(states, states[1:]) if a.tone != b.tone)
    assert flips <= 3, [(s.tone, s.intensity) for s in states]


def test_metrics():
    y_true = ["calm", "calm", "joy", "tense", "tense", "sad"]
    y_pred = ["calm", "sad", "joy", "tense", "angry", "sad"]
    m = metrics(y_true, y_pred)
    assert abs(m["weighted_accuracy"] - 4 / 6) < 1e-9
    assert 0 <= m["unweighted_accuracy"] <= 1 and 0 <= m["macro_f1"] <= 1
    assert m["confusion_matrix"].sum() == 6


def test_latency_benchmark_runs():
    bench = latency_benchmark(EmotionClassifier(), synth(180, 0.2), SR, repeats=3)
    assert bench["mean_ms"] > 0 and bench["p95_ms"] >= bench["p50_ms"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed")
