"""Positive-class metrics for binary spike tensors.

The all-silent baseline can make elementwise agreement look excellent on a
sparse network.  These accumulators therefore keep the full confusion matrix
and report spike precision, recall, F1, and Jaccard alongside agreement.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _ratio(numerator: int, denominator: int, *, empty: float) -> float:
    return numerator / denominator if denominator else empty


@dataclass
class SpikeMetricAccumulator:
    """Accumulate binary spike metrics without retaining full tensors."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0

    def update(self, reference: torch.Tensor, observed: torch.Tensor) -> None:
        if reference.shape != observed.shape:
            raise ValueError(
                f"spike tensor shape mismatch: {reference.shape} != {observed.shape}"
            )
        reference_positive = reference != 0
        observed_positive = observed != 0
        self.true_positives += int((reference_positive & observed_positive).sum())
        self.false_positives += int((~reference_positive & observed_positive).sum())
        self.false_negatives += int((reference_positive & ~observed_positive).sum())
        self.true_negatives += int((~reference_positive & ~observed_positive).sum())

    def merge(self, other: "SpikeMetricAccumulator") -> None:
        self.true_positives += other.true_positives
        self.false_positives += other.false_positives
        self.false_negatives += other.false_negatives
        self.true_negatives += other.true_negatives

    @property
    def total(self) -> int:
        return (
            self.true_positives
            + self.false_positives
            + self.false_negatives
            + self.true_negatives
        )

    def as_dict(self) -> dict[str, int | float]:
        tp = self.true_positives
        fp = self.false_positives
        fn = self.false_negatives
        tn = self.true_negatives
        total = self.total
        reference_spikes = tp + fn
        observed_spikes = tp + fp
        precision = _ratio(
            tp, observed_spikes, empty=1.0 if not reference_spikes else 0.0
        )
        recall = _ratio(tp, reference_spikes, empty=1.0)
        union = tp + fp + fn
        jaccard = _ratio(tp, union, empty=1.0)
        f1_denominator = 2 * tp + fp + fn
        f1 = _ratio(2 * tp, f1_denominator, empty=1.0)
        matches = tp + tn
        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "reference_spikes": reference_spikes,
            "observed_spikes": observed_spikes,
            "total": total,
            "matches": matches,
            "agreement": _ratio(matches, total, empty=1.0),
            "agreement_percent": 100.0 * _ratio(matches, total, empty=1.0),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "jaccard": jaccard,
            "silent_baseline_agreement": _ratio(
                total - reference_spikes, total, empty=1.0
            ),
            "reference_firing_rate": _ratio(reference_spikes, total, empty=0.0),
            "observed_firing_rate": _ratio(observed_spikes, total, empty=0.0),
        }


def combined_metrics(
    accumulators: list[SpikeMetricAccumulator],
) -> dict[str, int | float]:
    combined = SpikeMetricAccumulator()
    for accumulator in accumulators:
        combined.merge(accumulator)
    return combined.as_dict()
