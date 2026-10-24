#!/usr/bin/env python3
"""Positive-class metrics for binary spike tensors.

The reference tensor defines the positive class.  An empty positive class is
treated as a perfect precision/recall score only when the prediction is also
empty; the raw confusion counts remain in every report so this convention is
auditable.
"""

from __future__ import annotations

from typing import Iterable

import torch


COUNT_KEYS = ("true_positives", "false_positives", "false_negatives", "true_negatives")


def empty_spike_counts() -> dict[str, int]:
    return {key: 0 for key in COUNT_KEYS}


def spike_counts(reference: torch.Tensor, prediction: torch.Tensor) -> dict[str, int]:
    if reference.shape != prediction.shape:
        raise ValueError(
            f"spike tensor shapes differ: {tuple(reference.shape)} != {tuple(prediction.shape)}"
        )
    expected = reference.to(dtype=torch.bool)
    observed = prediction.to(dtype=torch.bool)
    return {
        "true_positives": int((expected & observed).sum()),
        "false_positives": int((~expected & observed).sum()),
        "false_negatives": int((expected & ~observed).sum()),
        "true_negatives": int((~expected & ~observed).sum()),
    }


def add_spike_counts(
    accumulator: dict[str, int], counts: dict[str, int]
) -> None:
    for key in COUNT_KEYS:
        accumulator[key] += counts[key]


def combine_spike_counts(counts: Iterable[dict[str, int]]) -> dict[str, int]:
    combined = empty_spike_counts()
    for item in counts:
        add_spike_counts(combined, item)
    return combined


def _ratio(numerator: int, denominator: int, empty_value: float) -> float:
    return numerator / denominator if denominator else empty_value


def spike_metrics(counts: dict[str, int]) -> dict[str, int | float]:
    tp = counts["true_positives"]
    fp = counts["false_positives"]
    fn = counts["false_negatives"]
    tn = counts["true_negatives"]
    total = tp + fp + fn + tn
    reference_spikes = tp + fn
    predicted_spikes = tp + fp
    matches = tp + tn
    precision = _ratio(tp, predicted_spikes, 1.0 if reference_spikes == 0 else 0.0)
    recall = _ratio(tp, reference_spikes, 1.0 if predicted_spikes == 0 else 0.0)
    return {
        **counts,
        "matches": matches,
        "total": total,
        "agreement_percent": 100.0 * _ratio(matches, total, 1.0),
        "reference_spikes": reference_spikes,
        "predicted_spikes": predicted_spikes,
        "reference_firing_rate_percent": 100.0 * _ratio(reference_spikes, total, 0.0),
        "predicted_firing_rate_percent": 100.0 * _ratio(predicted_spikes, total, 0.0),
        "silent_baseline_agreement_percent": 100.0 * _ratio(
            total - reference_spikes, total, 1.0
        ),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn, 1.0),
        "jaccard": _ratio(tp, tp + fp + fn, 1.0),
    }


def exact_positive_match(metrics: dict[str, int | float]) -> bool:
    return metrics["precision"] == 1.0 and metrics["recall"] == 1.0
