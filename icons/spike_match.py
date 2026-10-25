#!/usr/bin/env python3
"""Compare C-SiLIF hidden spikes from PyTorch and SANA-FE."""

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

from spike_metrics import (
    add_spike_counts,
    combine_spike_counts,
    empty_spike_counts,
    exact_positive_match,
    spike_counts,
    spike_metrics,
)

from export_snn import (
    GROUP_HIDDEN0,
    GROUP_HIDDEN1,
    ROOT,
    build_network,
    set_input_sample,
    write_architecture,
)
from reference import (
    CSiLIFReference,
    DEFAULT_ALPHA_INT_BITS,
    DEFAULT_BIAS_INT_BITS,
    DEFAULT_GAIN_INT_BITS,
    DEFAULT_STATE_INT_BITS,
    FixedPointConfig,
    N_HIDDEN,
    N_STEPS,
    SHDDataset,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--mode", choices=("double", "fixed"), default="double")
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--alpha-int-bits", type=int, default=DEFAULT_ALPHA_INT_BITS)
    parser.add_argument("--gain-int-bits", type=int, default=DEFAULT_GAIN_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "results" / "spike_match_report.json",
    )
    args = parser.parse_args()
    if args.start < 0 or args.samples <= 0:
        raise ValueError("--start must be nonnegative and --samples must be positive")

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "build"))
    import sanafe

    torch.set_default_dtype(torch.float64)
    started = time.perf_counter()
    model = CSiLIFReference()
    dataset = SHDDataset()
    stop = min(args.start + args.samples, len(dataset))
    indices = list(range(args.start, stop))
    if len(indices) != args.samples:
        raise ValueError("Requested sample range exceeds the SHD test set")

    result_dir = args.report.parent
    result_dir.mkdir(parents=True, exist_ok=True)
    arch_path = result_dir / (
        f"silif_arch_{args.mode}_s{args.state_bits}_p{args.param_bits}.yaml"
    )
    config = FixedPointConfig(
        state_bits=args.state_bits,
        param_bits=args.param_bits,
        state_int_bits=args.state_int_bits,
        alpha_int_bits=args.alpha_int_bits,
        gain_int_bits=args.gain_int_bits,
        bias_int_bits=args.bias_int_bits,
    )
    write_architecture(
        arch_path,
        args.mode,
        args.state_bits,
        args.param_bits,
        args.state_int_bits,
        args.alpha_int_bits,
        args.gain_int_bits,
        args.bias_int_bits,
    )
    arch = sanafe.load_arch(str(arch_path))
    first_sample, _ = dataset.sample(indices[0])
    build_started = time.perf_counter()
    network = build_network(sanafe, arch, model, first_sample)
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    build_seconds = time.perf_counter() - build_started

    plugin_reference_counts = [empty_spike_counts(), empty_spike_counts()]
    argmax_matches = 0
    task_correct = 0
    double_task_correct = 0
    fixed_double_counts = [empty_spike_counts(), empty_spike_counts()]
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
                init="zero",
                arithmetic=args.mode,
                state_bits=args.state_bits,
                param_bits=args.param_bits,
                state_int_bits=args.state_int_bits,
                alpha_int_bits=args.alpha_int_bits,
                gain_int_bits=args.gain_int_bits,
                bias_int_bits=args.bias_int_bits,
                fixed_stats=fixed_stats if args.mode == "fixed" else None,
                sequential=True,
            )
            if args.mode == "fixed":
                double_output, double_hidden = model.forward(
                    sample.unsqueeze(0),
                    init="zero",
                    arithmetic="double",
                    sequential=True,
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
                comparison = spike_counts(expected, observed)
                add_spike_counts(plugin_reference_counts[layer_index], comparison)
                mismatches.append(
                    comparison["false_positives"] + comparison["false_negatives"]
                )
                add_spike_counts(
                    fixed_double_counts[layer_index],
                    spike_counts(double_hidden[layer_index], reference_hidden[layer_index]),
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

    layer_metrics = [spike_metrics(counts) for counts in plugin_reference_counts]
    combined_metrics = spike_metrics(combine_spike_counts(plugin_reference_counts))
    fixed_double_layer_metrics = [spike_metrics(counts) for counts in fixed_double_counts]
    fixed_double_metrics = spike_metrics(combine_spike_counts(fixed_double_counts))
    run_key = (
        f"{args.mode}_s{args.state_bits}_p{args.param_bits}"
    )
    command = shlex.join([sys.executable, *sys.argv])
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    run = {
        "command": command,
        "git_sha": git_sha,
        "mode": args.mode,
        "reference_mode": args.mode,
        "state_bits": args.state_bits,
        "param_bits": args.param_bits,
        "fixed_config": config.as_dict(),
        "sample_start": args.start,
        "sample_count": len(indices),
        "layer_agreement": [
            {
                "layer": index,
                **layer_metrics[index],
            }
            for index in range(2)
        ],
        "hidden_matches": combined_metrics["matches"],
        "hidden_total": combined_metrics["total"],
        "hidden_agreement_percent": combined_metrics["agreement_percent"],
        "hidden_spike_metrics": combined_metrics,
        "argmax_matches": argmax_matches,
        "argmax_total": len(indices),
        "argmax_agreement_percent": 100.0 * argmax_matches / len(indices),
        "task_correct": task_correct,
        "task_accuracy_percent": 100.0 * task_correct / len(indices),
        "double_task_correct": double_task_correct,
        "double_task_accuracy_percent": 100.0 * double_task_correct / len(indices),
        "fixed_vs_double": {
            "layers": [
                {"layer": index, **fixed_double_layer_metrics[index]}
                for index in range(2)
            ],
            "layer_agreement_percent": [
                metrics["agreement_percent"] for metrics in fixed_double_layer_metrics
            ],
            "hidden_matches": fixed_double_metrics["matches"],
            "hidden_total": fixed_double_metrics["total"],
            "hidden_agreement_percent": fixed_double_metrics["agreement_percent"],
            "hidden_spike_metrics": fixed_double_metrics,
            "argmax_matches": fixed_double_argmax_matches,
            "argmax_total": len(indices),
            "argmax_agreement_percent":
                100.0 * fixed_double_argmax_matches / len(indices),
        },
        "saturation_counts": dict(fixed_stats),
        "timings_seconds": {
            "network_build_and_map": build_seconds,
            "reference": reference_seconds,
            "sanafe": simulator_seconds,
            "total": time.perf_counter() - started,
        },
        "samples": sample_details,
    }
    gate_failures = []
    for layer_index, metrics in enumerate(layer_metrics):
        if not exact_positive_match(metrics):
            gate_failures.append(
                f"layer {layer_index} plugin/reference precision and recall are not 1.0"
            )
    if argmax_matches != len(indices):
        gate_failures.append("plugin/reference readout argmax is not exact")
    if args.mode == "fixed" and args.state_bits == 32 and args.param_bits == 24:
        for layer_index, metrics in enumerate(fixed_double_layer_metrics):
            if metrics["jaccard"] < 0.99:
                gate_failures.append(
                    f"layer {layer_index} generous fixed/double Jaccard is below 0.99"
                )
    run["gates"] = {
        "plugin_vs_reference_positive_exact": all(
            exact_positive_match(metrics) for metrics in layer_metrics
        ),
        "plugin_vs_reference_argmax_exact": argmax_matches == len(indices),
        "generous_fixed_vs_double_jaccard_per_layer_at_least_0_99": (
            None
            if args.mode != "fixed" or args.state_bits != 32 or args.param_bits != 24
            else all(metrics["jaccard"] >= 0.99 for metrics in fixed_double_layer_metrics)
        ),
        "failures": gate_failures,
    }
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = {}
    report.setdefault("runs", {})[run_key] = run
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({run_key: run}, indent=2, sort_keys=True))
    if run["gates"]["failures"]:
        raise AssertionError("; ".join(run["gates"]["failures"]))


if __name__ == "__main__":
    main()
