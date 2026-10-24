#!/usr/bin/env python3
"""Sweep adLIF state/parameter widths against the float64 reference."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from reference import AdLIFReference, FixedPointConfig, ROOT, SHDDataset, SHD_TEST


def sweep_configs() -> list[tuple[str, FixedPointConfig]]:
    configs = []
    for bits in (8, 12, 16, 24, 32):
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
        configs.append((f"param_{bits}", FixedPointConfig(param_bits=bits)))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "adlif" / "results" / "fixed_sweep_report.json",
    )
    args = parser.parse_args()
    if args.start < 0 or args.batch_size <= 0:
        raise ValueError("start must be nonnegative and batch size positive")

    torch.set_default_dtype(torch.float64)
    model = AdLIFReference(args.checkpoint)
    dataset = SHDDataset(SHD_TEST)
    stop = len(dataset) if args.samples is None else args.start + args.samples
    if stop > len(dataset) or stop <= args.start:
        raise ValueError("invalid sample range")

    configs = sweep_configs()
    accumulators = {
        name: {
            "correct": 0,
            "argmax_matches": 0,
            "hidden_matches": [0, 0],
            "hidden_total": [0, 0],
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
            double_output, double_hidden = model.forward(x, arithmetic="double")
            double_argmax = torch.argmax(double_output, dim=1)
            double_correct += int((double_argmax == labels).sum())
            for name, config in configs:
                accumulator = accumulators[name]
                fixed_output, fixed_hidden = model.forward(
                    x,
                    arithmetic="fixed",
                    config=config,
                    fixed_stats=accumulator["stats"],
                )
                fixed_argmax = torch.argmax(fixed_output, dim=1)
                accumulator["correct"] += int((fixed_argmax == labels).sum())
                accumulator["argmax_matches"] += int(
                    (fixed_argmax == double_argmax).sum()
                )
                for layer_index in range(2):
                    accumulator["hidden_matches"][layer_index] += int(
                        (fixed_hidden[layer_index] == double_hidden[layer_index]).sum()
                    )
                    accumulator["hidden_total"][layer_index] += double_hidden[
                        layer_index
                    ].numel()
            print(f"completed {batch_stop}/{stop}", file=sys.stderr, flush=True)

    total = stop - args.start
    results = {}
    for name, config in configs:
        accumulator = accumulators[name]
        matches = sum(accumulator["hidden_matches"])
        decisions = sum(accumulator["hidden_total"])
        results[name] = {
            "config": config.as_dict(),
            "correct": accumulator["correct"],
            "total": total,
            "accuracy_percent": 100.0 * accumulator["correct"] / total,
            "accuracy_delta_from_double_pp": 100.0
            * (accumulator["correct"] - double_correct)
            / total,
            "hidden_matches": matches,
            "hidden_total": decisions,
            "hidden_agreement_vs_double_percent": 100.0 * matches / decisions,
            "layer_agreement_vs_double_percent": [
                100.0 * layer_matches / layer_total
                for layer_matches, layer_total in zip(
                    accumulator["hidden_matches"], accumulator["hidden_total"]
                )
            ],
            "argmax_matches_vs_double": accumulator["argmax_matches"],
            "argmax_agreement_vs_double_percent": 100.0
            * accumulator["argmax_matches"]
            / total,
            "saturation_counts": dict(accumulator["stats"]),
        }

    state_values = [results[f"state_{bits}"]["hidden_agreement_vs_double_percent"] for bits in (8, 12, 16, 24, 32)]
    param_values = [results[f"param_{bits}"]["hidden_agreement_vs_double_percent"] for bits in (6, 8, 12, 16, 24)]
    monotone = {
        "state_hidden_agreement": all(a <= b for a, b in zip(state_values, state_values[1:])),
        "param_hidden_agreement": all(a <= b for a, b in zip(param_values, param_values[1:])),
    }
    report = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "model": model.metadata(),
        "sample_start": args.start,
        "sample_count": total,
        "double": {
            "correct": double_correct,
            "total": total,
            "accuracy_percent": 100.0 * double_correct / total,
        },
        "monotone": monotone,
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not all(monotone.values()):
        raise SystemExit("fixed-point sweep is not monotone")


if __name__ == "__main__":
    main()
