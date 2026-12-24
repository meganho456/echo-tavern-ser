"""librosa backend tests (v0.3.0) — mock-based, no librosa required.

A FakeLibrosa module with the exact API surface librosa_backend.py calls
(yin / piptrack / feature.* / beat.tempo / onset.onset_detect) is injected
through the ``librosa_module`` seam. Profiles are parameterised so calm vs
tense feature sets can be compared deterministically.
Run either way:
  PYTHONPATH=src python3 tests/test_librosa_backend.py
  PYTHONPATH=src python3 -m pytest tests/
"""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ser_engine.backends import LibrosaBackend, make_backend  # noqa: E402
from ser_engine.backends.librosa_backend import (  # noqa: E402
    FEATURE_NAMES, extract_librosa_features)
from ser_engine.cli import BACKENDS  # noqa: E402

SR = 16000
TONES = {"calm", "joy", "tense", "sad", "angry", "surprise",
         "fear", "disgust", "awe", "humor"}


def synth(freq=150, amp=0.3, seconds=1.5):
    t = np.arange(int(SR * seconds)) / SR
    return sum((amp / k) * np.sin(2 * np.pi * k * freq * t) for k in (1, 2, 3))


class FakeLibrosa:
    """Deterministic stand-in shaped like real librosa outputs.

    Frame count follows hop_length=512 like real librosa defaults.
    """

    def __init__(self, f0=140.0, f0_wobble_st=0.4, rms_amp=0.03,
                 centroid=1200.0, contrast=14.0, mfcc_std=4.0,
                 onset_rate=1.5, tempo=80.0, voiced=True):
        self.p = dict(f0=f0, f0_wobble_st=f0_wobble_st, rms_amp=rms_amp,
                       centroid=centroid, contrast=contrast,
                       mfcc_std=mfcc_std, onset_rate=onset_rate,
                       tempo=tempo, voiced=voiced)
        self.calls = []
        self.feature = types.SimpleNamespace(
            rms=self._rms, spectral_centroid=self._centroid,
            spectral_rolloff=self._rolloff,
            zero_crossing_rate=self._zcr,
            spectral_contrast=self._contrast, mfcc=self._mfcc,
            delta=self._delta, chroma_stft=self._chroma)
        self.beat = types.SimpleNamespace(tempo=self._tempo)
        self.onset = types.SimpleNamespace(onset_detect=self._onsets)

    def _frames(self, y):
        return max(1, len(y) // 512)

    def yin(self, y, fmin=50.0, fmax=500.0, sr=SR):
        self.calls.append("yin")
        n = self._frames(y)
        wobble = self.p["f0_wobble_st"] * np.sin(
            np.linspace(0, 4 * np.pi, n))
        return self.p["f0"] * 2 ** (wobble / 12.0)

    def piptrack(self, y=None, sr=SR):
        self.calls.append("piptrack")
        n = self._frames(y)
        pitches = np.tile(np.linspace(50, 500, 64)[:, None], (1, n))
        magnitudes = np.full((64, n), 0.01)
        if self.p["voiced"]:
            row = int(np.argmin(np.abs(pitches[:, 0] - self.p["f0"])))
            magnitudes[row, :] = 1.0
        return pitches, magnitudes

    def _rms(self, y=None):
        return np.full((1, self._frames(y)), self.p["rms_amp"])

    def _centroid(self, y=None, sr=SR):
        return np.full((1, self._frames(y)), self.p["centroid"])

    def _rolloff(self, y=None, sr=SR):
        return np.full((1, self._frames(y)), self.p["centroid"] * 2.2)

    def _zcr(self, y=None):
        return np.full((1, self._frames(y)), 0.08)

    def _contrast(self, y=None, sr=SR):
        return np.full((7, self._frames(y)), self.p["contrast"])

    def _mfcc(self, y=None, sr=SR, n_mfcc=13):
        rng = np.random.default_rng(0)
        base = np.linspace(-20, 5, n_mfcc)[:, None]
        return base + rng.normal(0, self.p["mfcc_std"],
                                 (n_mfcc, self._frames(y)))

    def _delta(self, data):
        return np.gradient(data, axis=1)

    def _chroma(self, y=None, sr=SR):
        chroma = np.full((12, self._frames(y)), 0.2)
        chroma[0, :] = 0.8  # one dominant pitch class
        return chroma

    def _tempo(self, y=None, sr=SR):
        return np.array([self.p["tempo"]])

    def _onsets(self, y=None, sr=SR, units="time"):
        count = int(self.p["onset_rate"] * len(y) / sr)
        return np.linspace(0.1, len(y) / sr - 0.1, max(count, 0))


CALM = dict(f0=140, f0_wobble_st=0.4, rms_amp=0.03, centroid=1200,
            contrast=14, mfcc_std=4, onset_rate=1.5, tempo=80)
TENSE = dict(f0=235, f0_wobble_st=3.0, rms_amp=0.4, centroid=2600,
             contrast=30, mfcc_std=14, onset_rate=6.0, tempo=150)


def backend(profile):
    fake = FakeLibrosa(**profile)
    return LibrosaBackend(librosa_module=fake), fake


def test_calm_vs_tense_direction():
    calm, _ = backend(CALM)
    tense, _ = backend(TENSE)
    rc = calm.predict(synth(140, 0.03), SR)
    rt = tense.predict(synth(235, 0.4), SR)
    assert rc.tone in {"calm", "awe", "sad"}, rc
    assert rt.tone in {"tense", "fear", "angry", "surprise"}, rt
    assert rt.arousal > rc.arousal + 0.3, (rc, rt)
    assert rt.intensity == 3 and rc.intensity == 1, (rc, rt)
    for r in (rc, rt):
        assert set(r.class_scores) == TONES
        assert abs(sum(r.class_scores.values()) - 1.0) < 1e-6
        assert -1 <= r.valence <= 1 and 0 <= r.arousal <= 1


def test_feature_extraction_and_vector():
    fake = FakeLibrosa(**TENSE)
    feats = extract_librosa_features(synth(235, 0.4), SR,
                                     librosa_module=fake)
    assert abs(feats.f0_median_hz - 235) < 20, feats.f0_median_hz
    assert feats.f0_std_semitones > 1.0  # wobble captured
    assert feats.voiced_ratio > 0.9 and feats.pitch_confidence > 0.5
    assert len(feats.mfcc_means) == 13 and len(feats.chroma_means) == 12
    assert 0 <= feats.chroma_entropy <= 1
    assert feats.chroma_concentration > 0.2
    assert feats.tempo_bpm == 150 and feats.onset_rate_hz > 4
    vec = feats.feature_vector()
    assert vec.shape == (len(FEATURE_NAMES),) == (73,)
    assert np.all(np.isfinite(vec))
    # API surface exercised
    assert "yin" in fake.calls and "piptrack" in fake.calls


def test_silence_and_short_clip_do_not_crash():
    b, _ = backend(CALM)
    r = b.predict(np.zeros(SR), SR)          # silence
    assert r.tone in TONES and r.intensity == 1, r
    feats = b.extract_features(np.zeros(SR), SR)
    assert feats.f0_median_hz == 0.0 and feats.voiced_ratio == 0.0
    r2 = b.predict(synth(150, 0.2, seconds=0.1), SR)   # very short
    assert r2.tone in TONES
    results = b.predict_batch([synth(140, 0.03), synth(235, 0.4)], SR)
    assert len(results) == 2


def test_tempo_onset_failure_degrades():
    fake = FakeLibrosa(**CALM)

    def boom(*a, **k):
        raise RuntimeError("too short for tempo")
    fake.beat.tempo = boom
    fake.onset.onset_detect = boom
    feats = extract_librosa_features(synth(), SR, librosa_module=fake)
    assert feats.tempo_bpm == 0.0 and feats.onset_rate_hz == 0.0
    r = LibrosaBackend(librosa_module=fake).predict(synth(), SR)
    assert r.tone in TONES


def test_lazy_loading_and_missing_librosa_hint():
    b = LibrosaBackend()                     # construction imports nothing
    assert not b.loaded
    try:
        b.predict(synth(), SR)
        print("note: librosa installed; lazy-import error path "
              "not exercised")
        assert b.loaded
    except ImportError as exc:
        assert "pip install librosa" in str(exc), exc


def test_registration():
    assert make_backend("librosa").name == "librosa"
    assert "librosa" in BACKENDS
    try:
        make_backend("nope")
        raise AssertionError("unknown backend should raise")
    except ValueError as exc:
        assert "librosa" in str(exc)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed")
