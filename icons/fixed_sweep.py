#!/usr/bin/env python3
"""Full-test fixed-point quality sweep against the float64 double reference."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from reference import CSiLIFReference, FixedPointConfig, ROOT, SHDDataset
from spike_metrics import (
    add_spike_counts,
    combine_spike_counts,
    empty_spike_counts,
    spike_counts,
    spike_metrics,
)


def sweep_configs() -> list[tuple[str, FixedPointConfig]]:
    configs: list[tuple[str, FixedPointConfig]] = []
    for bits in (8, 12, 16, 24, 32):
        # Eight total bits cannot carry sign + eight magnitude bits.  That
        # deliberately coarse mutation uses all seven available magnitude bits.
        configs.append(
            (
                f"state_{bits}",
                FixedPointConfig(
                    state_bits=bits,
                    param_bits=24,
                    state_int_bits=min(8, bits - 1),
                ),
            )
        )
    for bits in (6, 8, 12, 16, 24):
        configs.append(
            (
                f"param_{bits}",
                FixedPointConfig(state_bits=32, param_bits=bits),
            )
        )
    return configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "results" / "fixed_sweep_report.json",
    )
    args = parser.parse_args()
    if args.start < 0 or args.batch_size <= 0:
        raise ValueError("start must be nonnegative and batch size positive")

    torch.set_default_dtype(torch.float64)
    model = CSiLIFReference()
    dataset = SHDDataset()
    stop = len(dataset) if args.samples is None else args.start + args.samples
    if stop > len(dataset) or stop <= args.start:
        raise ValueError("invalid sample range")

    configs = sweep_configs()
    accumulators = {
        name: {
            "correct": 0,
            "argmax_matches": 0,
            "spike_counts": [empty_spike_counts(), empty_spike_counts()],
            "stats": defaultdict(int),
        }
        for name, _ in configs
    }
    double_correct = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_start in range(args.start, stop, args.batch_size):
            batch_stop = min(batch_start + args.batch_size, stop)
            x, labels = dataset.batch(range(batch_start, batch_stop))
            double_output, double_hidden = model.forward(
                x, init="zero", arithmetic="double"
            )
            double_argmax = torch.argmax(double_output, dim=1)
            double_correct += int((double_argmax == labels).sum())
            for name, config in configs:
                accumulator = accumulators[name]
                fixed_output, fixed_hidden = model.forward(
                    x,
                    init="zero",
                    arithmetic="fixed",
                    state_bits=config.state_bits,
                    param_bits=config.param_bits,
                    state_int_bits=config.state_int_bits,
                    alpha_int_bits=config.alpha_int_bits,
                    gain_int_bits=config.gain_int_bits,
                    bias_int_bits=config.bias_int_bits,
                    fixed_stats=accumulator["stats"],
                )
                fixed_argmax = torch.argmax(fixed_output, dim=1)
                accumulator["correct"] += int((fixed_argmax == labels).sum())
                accumulator["argmax_matches"] += int(
                    (fixed_argmax == double_argmax).sum()
                )
                for layer_index in range(2):
                    add_spike_counts(
                        accumulator["spike_counts"][layer_index],
                        spike_counts(
                            double_hidden[layer_index], fixed_hidden[layer_index]
                        ),
                    )
            print(f"completed {batch_stop}/{stop}", file=sys.stderr, flush=True)

    total = stop - args.start
    results = {}
    for name, config in configs:
        accumulator = accumulators[name]
        layer_metrics = [
            spike_metrics(counts) for counts in accumulator["spike_counts"]
        ]
        combined_metrics = spike_metrics(
            combine_spike_counts(accumulator["spike_counts"])
        )
        results[name] = {
            "config": config.as_dict(),
            "correct": accumulator["correct"],
            "total": total,
            "accuracy_percent": 100.0 * accumulator["correct"] / total,
            "accuracy_delta_from_double_pp":
                100.0 * (accumulator["correct"] - double_correct) / total,
            "hidden_matches": combined_metrics["matches"],
            "hidden_total": combined_metrics["total"],
            "hidden_agreement_vs_double_percent": combined_metrics["agreement_percent"],
            "hidden_spike_metrics_vs_double": combined_metrics,
            "layers_vs_double": [
                {"layer": layer_index, **metrics}
                for layer_index, metrics in enumerate(layer_metrics)
            ],
            "layer_agreement_vs_double_percent": [
                metrics["agreement_percent"] for metrics in layer_metrics
            ],
            "argmax_matches_vs_double": accumulator["argmax_matches"],
            "argmax_agreement_vs_double_percent":
                100.0 * accumulator["argmax_matches"] / total,
            "saturation_counts": dict(accumulator["stats"]),
        }

    report = {
        "command": " ".join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "sample_start": args.start,
        "sample_count": total,
        "double": {
            "correct": double_correct,
            "total": total,
            "accuracy_percent": 100.0 * double_correct / total,
        },
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    generous = results["state_32"]
    report["gates"] = {
        "generous_fixed_vs_double_jaccard_per_layer_at_least_0_99": all(
            layer["jaccard"] >= 0.99 for layer in generous["layers_vs_double"]
        )
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["gates"][
        "generous_fixed_vs_double_jaccard_per_layer_at_least_0_99"
    ]:
        raise AssertionError("generous fixed-vs-double per-layer Jaccard gate failed")


if __name__ == "__main__":
    main()
