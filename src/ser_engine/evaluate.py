"""Evaluation harness: WA / UA / macro-F1, confusion matrix, latency.

Works for the baseline today and for embedding backends later — same labels,
same splits, so improvements are measurable (the GSoC 2027 proposal evidence).
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from .classifier import EmotionClassifier
from .codebook import TONES


def confusion_matrix(y_true, y_pred, labels=TONES) -> np.ndarray:
    idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def metrics(y_true, y_pred, labels=TONES) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    cm = confusion_matrix(y_true, y_pred, labels)
    wa = float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if y_true else 0.0
    recalls, f1s = [], []
    for i in range(len(labels)):
        tp = cm[i, i]
        fn, fp = cm[i].sum() - tp, cm[:, i].sum() - tp
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {
        "weighted_accuracy": wa,
        "unweighted_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_recall": dict(zip(labels, [float(r) for r in recalls])),
        "support": dict(Counter(y_true)),
        "confusion_matrix": cm,
    }


def format_report(m: dict, labels=TONES) -> str:
    lines = [
        f"WA (weighted acc)   : {m['weighted_accuracy']:.3f}",
        f"UA (unweighted acc) : {m['unweighted_accuracy']:.3f}",
        f"macro-F1            : {m['macro_f1']:.3f}",
        "confusion matrix (rows=true, cols=pred):",
        "            " + " ".join(f"{l:>8}" for l in labels),
    ]
    for label, row in zip(labels, m["confusion_matrix"]):
        lines.append(f"{label:>11} " + " ".join(f"{v:8d}" for v in row))
    return "\n".join(lines)


def latency_benchmark(classifier: EmotionClassifier, samples, sample_rate=16000, repeats=20) -> dict:
    classifier.classify(samples, sample_rate)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        classifier.classify(samples, sample_rate)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {"mean_ms": float(times.mean()), "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "repeats": repeats}
