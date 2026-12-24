"""Command-line interface (v0.3.0).

    python -m ser_engine.cli predict narration.wav --backend hybrid
    python -m ser_engine.cli benchmark --backend prosody --repeats 20

WAV input via the stdlib ``wave`` module (PCM 8/16/24/32-bit, mono or
stereo downmixed). Any sample rate; backends resample to 16 kHz internally.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave

import numpy as np

from .backends import make_backend
from .evaluate import format_report, metrics

BACKENDS = ("prosody", "librosa", "emotion2vec", "hybrid")


def read_wav(path: str):
    """Read a PCM WAV file -> (float32 mono waveform in [-1,1], sample_rate)."""
    with wave.open(path, "rb") as wf:
        channels, width, rate, n = (wf.getnchannels(), wf.getsampwidth(),
                                     wf.getframerate(), wf.getnframes())
        raw = wf.readframes(n)
    if width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
             | (b[:, 2].astype(np.int32) << 16))
        x = np.where(x >= 2 ** 23, x - 2 ** 24, x).astype(np.float64) / 2 ** 23
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2 ** 31
    else:
        raise ValueError(f"unsupported WAV sample width {width} bytes")
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    return x.astype(np.float32), rate


def _result_dict(backend_name: str, r) -> dict:
    return {
        "backend": backend_name, "tone": r.tone, "intensity": r.intensity,
        "confidence": round(r.confidence, 4),
        "valence": round(r.valence, 4), "arousal": round(r.arousal, 4),
        "class_scores": {t: round(s, 4) for t, s in
                         sorted(r.class_scores.items(), key=lambda kv: -kv[1])},
    }


def cmd_predict(args) -> int:
    waveform, rate = read_wav(args.file)
    backend = make_backend(args.backend)
    result = backend.predict(waveform, rate)
    print(json.dumps(_result_dict(args.backend, result),
                     ensure_ascii=False, indent=2))
    return 0


def _synth(freq, amp, seconds=1.5, tremolo_hz=0.0, noise=0.0, seed=0, sr=16000):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    x = sum((amp / k) * np.sin(2 * np.pi * k * freq * t) for k in (1, 2, 3, 4, 5))
    if tremolo_hz:
        x *= 0.6 + 0.4 * np.sin(2 * np.pi * tremolo_hz * t)
    if noise:
        x += noise * rng.standard_normal(len(t))
    return x


# Synthetic sanity set (same family as tests/demo): measures plumbing and
# latency, NOT real-world accuracy. Real numbers need labelled corpora.
_BENCH_CASES = [
    ("calm", _synth(110, 0.04)), ("sad", _synth(95, 0.03)),
    ("tense", _synth(210, 0.4, tremolo_hz=9, noise=0.03)),
    ("joy", _synth(240, 0.35, tremolo_hz=5)),
]


def cmd_benchmark(args) -> int:
    backend = make_backend(args.backend)
    y_true, y_pred, times = [], [], []
    for label, waveform in _BENCH_CASES:
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            result = backend.predict(waveform, 16000)
            times.append((time.perf_counter() - t0) * 1000)
        y_true.append(label)
        y_pred.append(result.tone)
    print(f"backend={args.backend} synthetic sanity set "
          f"({len(_BENCH_CASES)} cases x {args.repeats} repeats)")
    print(format_report(metrics(y_true, y_pred)))
    arr = np.array(times)
    print(f"latency ms: mean {arr.mean():.2f}  p50 {np.percentile(arr, 50):.2f}"
          f"  p95 {np.percentile(arr, 95):.2f}")
    print("note: synthetic signals — plumbing/latency check, not accuracy evidence")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ser_engine.cli",
                                     description="Speech-emotion engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict tone/intensity for a WAV file")
    p.add_argument("file")
    p.add_argument("--backend", choices=BACKENDS, default="prosody")
    p.set_defaults(func=cmd_predict)
    b = sub.add_parser("benchmark", help="synthetic sanity + latency benchmark")
    b.add_argument("--backend", choices=BACKENDS, default="prosody")
    b.add_argument("--repeats", type=int, default=10)
    b.set_defaults(func=cmd_benchmark)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ImportError as exc:  # optional stack missing: clear, actionable message
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
