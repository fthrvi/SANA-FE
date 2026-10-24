#!/usr/bin/env python3
"""Compare pinned adLIF reference spikes with the SANA-FE plug-in."""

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

from export_snn import (
    GROUP_HIDDEN0,
    GROUP_HIDDEN1,
    build_network,
    set_input_sample,
    write_architecture,
)
from reference import (
    AdLIFReference,
    DEFAULT_BIAS_INT_BITS,
    DEFAULT_COUPLING_INT_BITS,
    DEFAULT_DECAY_INT_BITS,
    DEFAULT_GAIN_INT_BITS,
    DEFAULT_STATE_INT_BITS,
    FixedPointConfig,
    N_HIDDEN,
    N_STEPS,
    ROOT,
    SHDDataset,
    SHD_TEST,
    require_checkpoint_run_json,
    saturation_counts_by_class,
    spike_classification_metrics,
)


def simulator_spikes(trace) -> list[torch.Tensor]:
    layers = [torch.zeros((N_STEPS, N_HIDDEN), dtype=torch.float64) for _ in range(2)]
    for simulator_step, addresses in enumerate(trace):
        for address in addresses:
            if address.group_name == GROUP_HIDDEN0 and 1 <= simulator_step <= N_STEPS:
                layers[0][simulator_step - 1, int(address.neuron_offset)] = 1.0
            elif address.group_name == GROUP_HIDDEN1 and 2 <= simulator_step <= N_STEPS + 1:
                layers[1][simulator_step - 2, int(address.neuron_offset)] = 1.0
    return layers


def add_confusion(
    accumulator: dict[str, int], expected: torch.Tensor, observed: torch.Tensor
) -> None:
    expected_spike = expected.to(torch.bool)
    observed_spike = observed.to(torch.bool)
    accumulator["true_positive"] += int((expected_spike & observed_spike).sum())
    accumulator["false_positive"] += int((~expected_spike & observed_spike).sum())
    accumulator["false_negative"] += int((expected_spike & ~observed_spike).sum())
    accumulator["true_negative"] += int((~expected_spike & ~observed_spike).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--mode", choices=("double", "fixed"), default="double")
    parser.add_argument("--format", choices=("auto", "manual"))
    parser.add_argument("--calibration-samples", type=int, default=64)
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--drive-int-bits", type=int)
    parser.add_argument("--decay-int-bits", type=int, default=DEFAULT_DECAY_INT_BITS)
    parser.add_argument("--coupling-int-bits", type=int, default=DEFAULT_COUPLING_INT_BITS)
    parser.add_argument("--gain-int-bits", type=int, default=DEFAULT_GAIN_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
    parser.add_argument("--mutation-drop-reset", action="store_true")
    parser.add_argument("--expect-mismatch", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "adlif" / "results" / "spike_match_report.json",
    )
    args = parser.parse_args()
    if args.start < 0 or args.samples <= 0:
        raise ValueError("--start must be nonnegative and --samples positive")

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "build"))
    import sanafe

    torch.set_default_dtype(torch.float64)
    started = time.perf_counter()
    run_json = require_checkpoint_run_json(args.checkpoint, args.run_json)
    model = AdLIFReference(args.checkpoint)
    dataset = SHDDataset(SHD_TEST)
    indices = list(range(args.start, min(args.start + args.samples, len(dataset))))
    if len(indices) != args.samples:
        raise ValueError("Requested sample range exceeds the SHD test set")

    result_dir = args.report.parent
    result_dir.mkdir(parents=True, exist_ok=True)
    mutation_tag = "_dropreset" if args.mutation_drop_reset else ""
    arch_path = result_dir / (
        f"adlif_arch_{args.mode}_s{args.state_bits}_p{args.param_bits}{mutation_tag}.yaml"
    )
    format_mode = args.format or (
        "auto" if args.checkpoint is not None and args.mode == "fixed" else "manual"
    )
    auto_format_report = None
    if format_mode == "auto":
        if args.mode != "fixed":
            raise ValueError("--format auto is only meaningful with --mode fixed")
        config, auto_format_report = model.auto_fixed_point_config(
            calibration_samples=args.calibration_samples,
            state_bits=args.state_bits,
            param_bits=args.param_bits,
        )
    else:
        config = FixedPointConfig(
            state_bits=args.state_bits,
            param_bits=args.param_bits,
            state_int_bits=args.state_int_bits,
            drive_int_bits=args.drive_int_bits,
            decay_int_bits=args.decay_int_bits,
            coupling_int_bits=args.coupling_int_bits,
            gain_int_bits=args.gain_int_bits,
            bias_int_bits=args.bias_int_bits,
        )
    write_architecture(
        arch_path,
        args.mode,
        args.state_bits,
        args.param_bits,
        config.state_int_bits,
        config.drive_int_bits,
        config.decay_int_bits,
        config.coupling_int_bits,
        config.gain_int_bits,
        config.bias_int_bits,
        args.mutation_drop_reset,
    )
    arch = sanafe.load_arch(str(arch_path))
    first_sample, _ = dataset.sample(indices[0])
    build_started = time.perf_counter()
    network = build_network(sanafe, arch, model, first_sample)
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    build_seconds = time.perf_counter() - build_started

    layer_matches = [0, 0]
    layer_total = [0, 0]
    layer_confusions = [defaultdict(int), defaultdict(int)]
    argmax_matches = 0
    task_correct = 0
    double_task_correct = 0
    fixed_double_layer_matches = [0, 0]
    fixed_double_layer_total = [0, 0]
    fixed_double_layer_confusions = [defaultdict(int), defaultdict(int)]
    fixed_double_argmax_matches = 0
    fixed_stats: dict[str, int] = defaultdict(int)
    reference_seconds = 0.0
    simulator_seconds = 0.0
    sample_details = []

    with torch.inference_mode():
        for sample_index in indices:
            sample, label = dataset.sample(sample_index)
            set_input_sample(chip, sample)
            chip.reset()
            reference_started = time.perf_counter()
            reference_output, reference_hidden = model.forward(
                sample.unsqueeze(0),
                arithmetic=args.mode,
                config=config,
                sequential=True,
                fixed_stats=fixed_stats if args.mode == "fixed" else None,
            )
            if args.mode == "fixed":
                double_output, double_hidden = model.forward(
                    sample.unsqueeze(0), arithmetic="double", sequential=True
                )
            else:
                double_output, double_hidden = reference_output, reference_hidden
            reference_seconds += time.perf_counter() - reference_started

            simulator_started = time.perf_counter()
            result = chip.sim(
                N_STEPS + 2,
                timing_model="detailed",
                processing_threads=1,
                scheduler_threads=1,
                spike_trace=True,
            )
            simulator_seconds += time.perf_counter() - simulator_started
            simulated_hidden = simulator_spikes(result["spike_trace"])

            mismatches = []
            for layer_index in range(2):
                expected = reference_hidden[layer_index][0]
                observed = simulated_hidden[layer_index]
                matches = int((expected == observed).sum())
                total = expected.numel()
                layer_matches[layer_index] += matches
                layer_total[layer_index] += total
                add_confusion(
                    layer_confusions[layer_index], expected, observed
                )
                mismatches.append(total - matches)
                fixed_double_layer_matches[layer_index] += int(
                    (reference_hidden[layer_index] == double_hidden[layer_index]).sum()
                )
                fixed_double_layer_total[layer_index] += total
                add_confusion(
                    fixed_double_layer_confusions[layer_index],
                    double_hidden[layer_index],
                    reference_hidden[layer_index],
                )

            simulated_output = model.apply_readout(simulated_hidden[1].unsqueeze(0))
            reference_argmax = int(torch.argmax(reference_output, dim=1)[0])
            simulator_argmax = int(torch.argmax(simulated_output, dim=1)[0])
            double_argmax = int(torch.argmax(double_output, dim=1)[0])
            argmax_matches += int(reference_argmax == simulator_argmax)
            fixed_double_argmax_matches += int(reference_argmax == double_argmax)
            task_correct += int(reference_argmax == label)
            double_task_correct += int(double_argmax == label)
            sample_details.append(
                {
                    "index": sample_index,
                    "label": label,
                    "reference_argmax": reference_argmax,
                    "sanafe_argmax": simulator_argmax,
                    "double_argmax": double_argmax,
                    "layer_mismatches": mismatches,
                }
            )

    total_matches = sum(layer_matches)
    total_decisions = sum(layer_total)
    combined_confusion = {
        key: sum(confusion[key] for confusion in layer_confusions)
        for key in ("true_positive", "false_positive", "false_negative", "true_negative")
    }
    fixed_double_combined_confusion = {
        key: sum(confusion[key] for confusion in fixed_double_layer_confusions)
        for key in ("true_positive", "false_positive", "false_negative", "true_negative")
    }
    run_key = (
        f"{args.mode}_start{args.start}_n{args.samples}_s{args.state_bits}_p{args.param_bits}"
        f"{mutation_tag}"
    )
    run = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "model": model.metadata(),
        "run_json": str(run_json) if run_json is not None else None,
        "mode": args.mode,
        "format_mode": format_mode,
        "mutation_drop_reset": args.mutation_drop_reset,
        "fixed_config": config.as_dict(),
        "auto_format": auto_format_report,
        "sample_start": args.start,
        "sample_count": len(indices),
        "layer_agreement": [
            {
                "layer": index,
                "matches": layer_matches[index],
                "total": layer_total[index],
                "agreement_percent": 100.0 * layer_matches[index] / layer_total[index],
                "spike_metrics": spike_classification_metrics(
                    **layer_confusions[index]
                ),
            }
            for index in range(2)
        ],
        "hidden_matches": total_matches,
        "hidden_total": total_decisions,
        "hidden_agreement_percent": 100.0 * total_matches / total_decisions,
        "hidden_spike_metrics": spike_classification_metrics(
            **combined_confusion
        ),
        "argmax_matches": argmax_matches,
        "argmax_total": len(indices),
        "argmax_agreement_percent": 100.0 * argmax_matches / len(indices),
        "task_correct": task_correct,
        "task_accuracy_percent": 100.0 * task_correct / len(indices),
        "double_task_correct": double_task_correct,
        "double_task_accuracy_percent": 100.0 * double_task_correct / len(indices),
        "fixed_vs_double": {
            "hidden_matches": sum(fixed_double_layer_matches),
            "hidden_total": sum(fixed_double_layer_total),
            "hidden_agreement_percent": 100.0
            * sum(fixed_double_layer_matches)
            / sum(fixed_double_layer_total),
            "argmax_matches": fixed_double_argmax_matches,
            "argmax_total": len(indices),
            "argmax_agreement_percent": 100.0
            * fixed_double_argmax_matches
            / len(indices),
            "layer_spike_metrics": [
                {
                    "layer": index,
                    **spike_classification_metrics(
                        **fixed_double_layer_confusions[index]
                    ),
                }
                for index in range(2)
            ],
            "hidden_spike_metrics": spike_classification_metrics(
                **fixed_double_combined_confusion
            ),
        },
        "saturation_counts": dict(fixed_stats),
        "saturation_counts_by_class": saturation_counts_by_class(fixed_stats),
        "timings_seconds": {
            "network_build_and_map": build_seconds,
            "reference": reference_seconds,
            "sanafe": simulator_seconds,
            "total": time.perf_counter() - started,
        },
        "samples": sample_details,
    }
    report = json.loads(args.report.read_text()) if args.report.exists() else {}
    report.setdefault("runs", {})[run_key] = run
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({run_key: run}, indent=2, sort_keys=True))

    exact = total_matches == total_decisions and argmax_matches == len(indices)
    if args.expect_mismatch:
        if exact:
            raise SystemExit("mutation was not caught: plug-in still matches reference")
    elif not exact:
        raise SystemExit("plug-in/reference gate failed")


if __name__ == "__main__":
    main()
