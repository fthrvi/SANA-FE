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
from dataclasses import replace
from pathlib import Path

import torch

from reference import (
    AdLIFReference,
    FixedPointConfig,
    ROOT,
    SHDDataset,
    SHD_TEST,
    require_checkpoint_run_json,
    saturation_counts_by_class,
    spike_classification_metrics,
)


G3B_MIN_HIDDEN_AGREEMENT_PERCENT = 99.5
G3B_MIN_LAYER_JACCARD = 0.99
MONOTONIC_ABSOLUTE_TOLERANCE = 0.001


def add_confusion(
    accumulator: dict[str, int], expected: torch.Tensor, observed: torch.Tensor
) -> None:
    expected_spike = expected.to(torch.bool)
    observed_spike = observed.to(torch.bool)
    accumulator["true_positive"] += int((expected_spike & observed_spike).sum())
    accumulator["false_positive"] += int((~expected_spike & observed_spike).sum())
    accumulator["false_negative"] += int((expected_spike & ~observed_spike).sum())
    accumulator["true_negative"] += int((~expected_spike & ~observed_spike).sum())


def load_training_metadata(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    matches: list[float] = []

    def visit(value) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "test_acc" and isinstance(child, (int, float)):
                    matches.append(float(child))
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(data)
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one numeric test_acc in {path}, found {len(matches)}"
        )
    raw = matches[0]
    percent = 100.0 * raw if 0.0 <= raw <= 1.0 else raw
    epoch = data.get("best_valid_epoch") if isinstance(data, dict) else None
    if not isinstance(epoch, int):
        epoch = None
    return {
        "run_json": str(path),
        "training_run_test_acc_raw": raw,
        "training_run_test_acc_percent": percent,
        "checkpoint_epoch": epoch,
    }


def sweep_configs(
    base: FixedPointConfig, *, keep_integer_bits: bool
) -> list[tuple[str, FixedPointConfig]]:
    configs = []
    for bits in (8, 12, 16, 24, 32):
        state_int_bits = (
            base.state_int_bits if keep_integer_bits else min(base.state_int_bits, bits - 1)
        )
        drive_int_bits = (
            base.drive_int_bits if keep_integer_bits else min(base.drive_int_bits, bits - 1)
        )
        configs.append(
            (
                f"state_{bits}",
                replace(
                    base,
                    state_bits=bits,
                    state_int_bits=state_int_bits,
                    drive_int_bits=drive_int_bits,
                ),
            )
        )
    for bits in (6, 8, 12, 16, 24):
        configs.append((f"param_{bits}", replace(base, param_bits=bits)))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--format", choices=("auto", "manual"))
    parser.add_argument("--calibration-samples", type=int, default=64)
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

    trained_gate = None
    if args.checkpoint is not None:
        run_json = require_checkpoint_run_json(args.checkpoint, args.run_json)
        assert run_json is not None
        trained_gate = load_training_metadata(run_json)

    torch.set_default_dtype(torch.float64)
    model = AdLIFReference(args.checkpoint)
    dataset = SHDDataset(SHD_TEST)
    if trained_gate is not None:
        trained_gate["original_class_zero_init_readout"] = (
            model.original_readout_check(dataset, samples=20)
        )
    stop = len(dataset) if args.samples is None else args.start + args.samples
    if stop > len(dataset) or stop <= args.start:
        raise ValueError("invalid sample range")

    format_mode = args.format or (
        "auto" if args.checkpoint is not None else "manual"
    )
    if format_mode == "auto":
        base_config, auto_format_report = model.auto_fixed_point_config(
            calibration_samples=args.calibration_samples
        )
    else:
        base_config = FixedPointConfig()
        auto_format_report = None
    configs = sweep_configs(
        base_config, keep_integer_bits=format_mode == "auto"
    )
    accumulators = {
        name: {
            "correct": 0,
            "argmax_matches": 0,
            "hidden_matches": [0, 0],
            "hidden_total": [0, 0],
            "layer_confusions": [defaultdict(int), defaultdict(int)],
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
                    add_confusion(
                        accumulator["layer_confusions"][layer_index],
                        double_hidden[layer_index],
                        fixed_hidden[layer_index],
                    )
            print(f"completed {batch_stop}/{stop}", file=sys.stderr, flush=True)

    total = stop - args.start
    results = {}
    for name, config in configs:
        accumulator = accumulators[name]
        matches = sum(accumulator["hidden_matches"])
        decisions = sum(accumulator["hidden_total"])
        combined_confusion = {
            key: sum(
                confusion[key] for confusion in accumulator["layer_confusions"]
            )
            for key in (
                "true_positive",
                "false_positive",
                "false_negative",
                "true_negative",
            )
        }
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
            "layer_spike_metrics_vs_double": [
                {
                    "layer": layer_index,
                    **spike_classification_metrics(**confusion),
                }
                for layer_index, confusion in enumerate(
                    accumulator["layer_confusions"]
                )
            ],
            "hidden_spike_metrics_vs_double": spike_classification_metrics(
                **combined_confusion
            ),
            "argmax_matches_vs_double": accumulator["argmax_matches"],
            "argmax_agreement_vs_double_percent": 100.0
            * accumulator["argmax_matches"]
            / total,
            "saturation_counts": dict(accumulator["stats"]),
            "saturation_counts_by_class": saturation_counts_by_class(
                accumulator["stats"]
            ),
        }

    state_bits = (8, 12, 16, 24, 32)
    param_bits = (6, 8, 12, 16, 24)

    def metric_series(prefix: str, widths: tuple[int, ...], layer: int) -> list[float]:
        return [
            results[f"{prefix}_{bits}"]["layer_spike_metrics_vs_double"][layer][
                "jaccard"
            ]
            for bits in widths
        ]

    def argmax_series(prefix: str, widths: tuple[int, ...]) -> list[float]:
        return [
            results[f"{prefix}_{bits}"]["argmax_agreement_vs_double_percent"]
            / 100.0
            for bits in widths
        ]

    def nondecreasing(values: list[float]) -> bool:
        return all(
            left <= right + MONOTONIC_ABSOLUTE_TOLERANCE
            for left, right in zip(values, values[1:])
        )

    state_jaccard = [metric_series("state", state_bits, layer) for layer in range(2)]
    param_jaccard = [metric_series("param", param_bits, layer) for layer in range(2)]
    state_argmax = argmax_series("state", state_bits)
    param_argmax = argmax_series("param", param_bits)
    monotone = {
        "absolute_fraction_tolerance": MONOTONIC_ABSOLUTE_TOLERANCE,
        "state_layer_jaccard": all(nondecreasing(values) for values in state_jaccard),
        "state_argmax": nondecreasing(state_argmax),
        "param_layer_jaccard": all(nondecreasing(values) for values in param_jaccard),
        "param_argmax": nondecreasing(param_argmax),
        "observed": {
            "state_widths": state_bits,
            "state_layer_jaccard": state_jaccard,
            "state_argmax_agreement": state_argmax,
            "param_widths": param_bits,
            "param_layer_jaccard": param_jaccard,
            "param_argmax_agreement": param_argmax,
        },
    }
    generous_agreement = results["state_32"][
        "hidden_agreement_vs_double_percent"
    ]
    generous_layer_jaccard = [
        metrics["jaccard"]
        for metrics in results["state_32"]["layer_spike_metrics_vs_double"]
    ]
    g3b = {
        "minimum_hidden_agreement_percent": G3B_MIN_HIDDEN_AGREEMENT_PERCENT,
        "minimum_layer_jaccard": G3B_MIN_LAYER_JACCARD,
        "observed_hidden_agreement_percent": generous_agreement,
        "observed_layer_jaccard": generous_layer_jaccard,
        "pass": generous_agreement >= G3B_MIN_HIDDEN_AGREEMENT_PERCENT
        and all(value >= G3B_MIN_LAYER_JACCARD for value in generous_layer_jaccard),
    }
    report = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "model": model.metadata(),
        "format_mode": format_mode,
        "auto_format": auto_format_report,
        "base_fixed_config": base_config.as_dict(),
        "sample_start": args.start,
        "sample_count": total,
        "double": {
            "correct": double_correct,
            "total": total,
            "accuracy_percent": 100.0 * double_correct / total,
        },
        "g3b": g3b,
        "monotone": monotone,
        "results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if trained_gate is not None:
        trained_gate["float64_zero_init_test_accuracy_percent"] = (
            100.0 * double_correct / total
        )
        trained_gate["zero_init_minus_training_test_acc_pp"] = (
            100.0 * double_correct / total
            - float(trained_gate["training_run_test_acc_percent"])
        )
        report["trained_model_gate"] = trained_gate
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not g3b["pass"]:
        raise SystemExit(
            "G3b failed: generous fixed-vs-double hidden agreement "
            f"{generous_agreement}% (minimum "
            f"{G3B_MIN_HIDDEN_AGREEMENT_PERCENT}%), layer Jaccard "
            f"{generous_layer_jaccard} (minimum {G3B_MIN_LAYER_JACCARD})"
        )
    if not all(
        monotone[key]
        for key in (
            "state_layer_jaccard",
            "state_argmax",
            "param_layer_jaccard",
            "param_argmax",
        )
    ):
        raise SystemExit("fixed-point sweep is not monotone")


if __name__ == "__main__":
    main()
