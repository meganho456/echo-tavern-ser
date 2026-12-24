"""Demo: synthetic calm vs tense vs joyful signals -> classification + soundscape.

Run:  PYTHONPATH=src python3 examples/demo.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ser_engine import Codebook, EmotionClassifier, StreamingEngine  # noqa: E402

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


CASES = {
    "calm narration   (110 Hz, quiet, steady)": synth(110, 0.05),
    "sad narration    (95 Hz, very quiet)    ": synth(95, 0.03),
    "joyful narration (240 Hz, bright, lively)": synth(240, 0.25, tremolo_hz=5),
    "tense narration  (200 Hz, loud, shaky)  ": synth(200, 0.35, tremolo_hz=9, noise=0.02),
    "fearful whisper  (260 Hz, shaky, breathy)": synth(260, 0.18, tremolo_hz=11, noise=0.04),
    "humorous aside   (220 Hz, bouncy)        ": synth(220, 0.22, tremolo_hz=7),
    "angry shout      (150 Hz, very loud, harsh)": synth(150, 0.6, noise=0.08),
}


def main():
    codebook = Codebook.default()
    clf = EmotionClassifier(codebook)
    for name, signal in CASES.items():
        r = clf.classify(signal, SR)
        s = codebook.soundscape(r.tone, r.intensity)
        print(f"{name} -> {r.tone:8s} intensity {r.intensity} "
              f"(conf {r.confidence:.2f}, V {r.valence:+.2f}, A {r.arousal:.2f}) "
              f"| tempo {s.tempo_bpm:.0f} density {s.density:.2f} layers {list(s.layers)}")

    print("\nStreaming (calm -> tense switch, hysteresis on):")
    engine = StreamingEngine(sample_rate=SR)
    stream = np.concatenate([synth(110, 0.05, 3.0), synth(200, 0.35, 3.0, tremolo_hz=9, noise=0.02)])
    for i in range(0, len(stream), SR // 2):
        state = engine.push(stream[i:i + SR // 2])
        if state:
            mark = " <-- changed" if state.changed else ""
            print(f"  window {state.windows_seen}: {state.tone} x{state.intensity} "
                  f"(conf {state.confidence:.2f}){mark}")


if __name__ == "__main__":
    main()
