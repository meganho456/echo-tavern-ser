"""Backend tests (v0.2.0) — mock-based, no torch/funasr required.

A FakeFunASRModel is injected through Emotion2VecBackend's model_factory
seam, returning FunASR-shaped output (combined 中文/english labels + scores).
Run either way:
  PYTHONPATH=src python3 tests/test_backends.py
  PYTHONPATH=src python3 -m pytest tests/
"""
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ser_engine.backends import (Emotion2VecBackend, HybridBackend,  # noqa: E402
                                 ProsodyBackend, make_backend, resample_to_16k)
from ser_engine.backends.emotion2vec import _normalise_label  # noqa: E402
from ser_engine.cli import main as cli_main, read_wav  # noqa: E402

SR = 16000
# FunASR emotion2vec+ label order (combined 中文/english form)
E2V_LABELS = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy",
              "中立/neutral", "其他/other", "难过/sad", "吃惊/surprised", "<unk>"]


def synth(freq=150, amp=0.3, seconds=1.0):
    t = np.arange(int(SR * seconds)) / SR
    return sum((amp / k) * np.sin(2 * np.pi * k * freq * t) for k in (1, 2, 3))


class FakeFunASRModel:
    """Returns a fixed class distribution; records calls."""

    def __init__(self, top_label, top_score=0.8, labels=None):
        self.labels = labels or E2V_LABELS
        rest = (1.0 - top_score) / (len(self.labels) - 1)
        self.scores = [top_score if lab == top_label else rest
                       for lab in self.labels]
        self.calls = []

    def generate(self, input, granularity="utterance", extract_embedding=False):
        self.calls.append({"granularity": granularity,
                           "extract_embedding": extract_embedding,
                           "n_samples": len(input)})
        out = {"labels": list(self.labels), "scores": list(self.scores)}
        if extract_embedding:
            out["feats"] = np.linspace(-1, 1, 768)  # emotion2vec+ dim
        return [out]


def backend_with(top_label, top_score=0.8, fallback=None, labels=None):
    fake = FakeFunASRModel(top_label, top_score, labels)
    backend = Emotion2VecBackend(
        fallback=fallback, model_factory=lambda device: fake)
    return backend, fake


def test_label_normalisation_variants():
    assert _normalise_label("生气/angry") == "angry"
    assert _normalise_label("angry") == "angry"
    assert _normalise_label("生气") == "angry"
    assert _normalise_label("开心/Happy") == "joy"
    assert _normalise_label("中立/neutral") == "calm"
    assert _normalise_label("恐惧/fearful") == "fear"
    assert _normalise_label("其他/other") is None
    assert _normalise_label("<unk>") is None
    assert _normalise_label("unknown") is None
    assert _normalise_label("something-else") is None


def test_all_nine_classes_map():
    expected = {"生气/angry": "angry", "厌恶/disgusted": "disgust",
                "恐惧/fearful": "fear", "开心/happy": "joy",
                "中立/neutral": "calm", "难过/sad": "sad",
                "吃惊/surprised": "surprise"}
    for label, tone in expected.items():
        backend, _ = backend_with(label)
        r = backend.predict(synth(), SR)
        assert r.tone == tone, (label, r)
        assert abs(sum(r.class_scores.values()) - 1.0) < 1e-6
        assert set(r.class_scores) == {
            "calm", "joy", "tense", "sad", "angry", "surprise",
            "fear", "disgust", "awe", "humor"}
        assert 1 <= r.intensity <= 3 and -1 <= r.valence <= 1
        assert 0 <= r.arousal <= 1 and r.confidence > 0.5
    # abstain classes without fallback -> calm, low confidence
    for label in ("其他/other", "<unk>"):
        backend, _ = backend_with(label)
        r = backend.predict(synth(), SR)
        assert r.tone == "calm" and r.intensity == 1 and r.confidence < 0.5, r


def test_abstain_falls_back_to_prosody():
    backend, _ = backend_with("其他/other", fallback=ProsodyBackend())
    loud_tense = synth(210, 0.45)
    r = backend.predict(loud_tense, SR)
    expected = ProsodyBackend().predict(loud_tense, SR)
    assert r.tone == expected.tone and r.intensity == expected.intensity


def test_lazy_loading_and_embedding():
    backend, fake = backend_with("开心/happy")
    assert not backend.loaded and fake.calls == []  # nothing loaded yet
    emb = backend.extract_embedding(synth(), SR)
    assert backend.loaded and emb.shape == (768,)
    assert fake.calls[0]["extract_embedding"] is True


def test_missing_ml_stack_error_message():
    backend = Emotion2VecBackend()  # no factory -> real FunASR path
    try:
        backend.predict(synth(), SR)
        # If funasr happens to be installed this may succeed/download;
        # in CI/dev without the ML stack it must raise the clear hint.
        print("note: funasr installed; lazy-import error path not exercised")
    except ImportError as exc:
        assert "requirements-ml.txt" in str(exc), exc


def test_resample_helper():
    x8 = synth(150, 0.3, seconds=1.0)[::2]          # pretend 8 kHz
    up = resample_to_16k(x8, 8000)
    assert abs(len(up) - SR) <= 2
    x48 = np.repeat(synth(150, 0.3, seconds=1.0), 3)  # pretend 48 kHz
    down = resample_to_16k(x48, 48000)
    assert abs(len(down) - SR) <= 2
    same = resample_to_16k(synth(), SR)
    assert len(same) == SR
    int16 = (synth() * 32767).astype(np.int16)
    assert np.max(np.abs(resample_to_16k(int16, SR))) <= 1.0


def test_hybrid_fusion_separates_fear():
    # Prosody alone reads loud/shaky as tense/angry; emotion2vec says fear.
    e2v, _ = backend_with("恐惧/fearful", top_score=0.85)
    hybrid = HybridBackend(emotion2vec=e2v, prosody=ProsodyBackend())
    r = hybrid.predict(synth(210, 0.45), SR)
    assert r.tone == "fear", r
    assert abs(sum(r.class_scores.values()) - 1.0) < 1e-6


def test_hybrid_weights_configurable():
    e2v, _ = backend_with("开心/happy", top_score=0.6)
    prosody_only = HybridBackend(emotion2vec=e2v, w_emotion2vec=0.0,
                                 w_prosody=1.0)
    wave_in = synth(110, 0.04)
    assert prosody_only.predict(wave_in, SR).tone == \
        ProsodyBackend().predict(wave_in, SR).tone
    try:
        HybridBackend(w_emotion2vec=0, w_prosody=0)
        raise AssertionError("zero weights should raise")
    except ValueError:
        pass


def test_batch_and_make_backend():
    backend, _ = backend_with("中立/neutral")
    results = backend.predict_batch([synth(), synth(110, 0.05)], SR)
    assert len(results) == 2 and all(r.tone == "calm" for r in results)
    assert make_backend("prosody").name == "prosody"
    assert make_backend("emotion2vec").name == "emotion2vec"
    assert make_backend("hybrid").name == "hybrid"
    try:
        make_backend("nope")
        raise AssertionError("unknown backend should raise")
    except ValueError:
        pass


def test_cli_predict_and_benchmark(tmp_path=None):
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "tone.wav")
    pcm = (synth(150, 0.3) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    waveform, rate = read_wav(path)
    assert rate == SR and len(waveform) == SR
    assert cli_main(["predict", path, "--backend", "prosody"]) == 0
    assert cli_main(["benchmark", "--backend", "prosody",
                     "--repeats", "2"]) == 0
    # emotion2vec CLI without ML stack -> exit 2 with install hint (not crash)
    rc = cli_main(["predict", path, "--backend", "emotion2vec"])
    assert rc in (0, 2)  # 0 only if funasr installed in this environment


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\n{len(tests)} tests passed")
