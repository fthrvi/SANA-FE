#!/usr/bin/env python3
"""Run LIF plugin correctness, fixed-quality, sweep, and mutation gates."""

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
    DEFAULT_ALPHA_INT_BITS,
    DEFAULT_BIAS_INT_BITS,
    DEFAULT_STATE_INT_BITS,
    FixedPointConfig,
    LIFReference,
    MODEL_SEED,
    N_HIDDEN,
    N_STEPS,
    ROOT,
    SHDDataset,
    SHD_TEST,
)


def simulator_spikes(trace) -> list[torch.Tensor]:
    layers = [
        torch.zeros((N_STEPS, N_HIDDEN), dtype=torch.float64) for _ in range(2)
    ]
    for simulator_step, addresses in enumerate(trace):
        for address in addresses:
            if address.group_name == GROUP_HIDDEN0 and 1 <= simulator_step <= N_STEPS:
                layers[0][simulator_step - 1, int(address.neuron_offset)] = 1.0
            elif (
                address.group_name == GROUP_HIDDEN1
                and 2 <= simulator_step <= N_STEPS + 1
            ):
                layers[1][simulator_step - 2, int(address.neuron_offset)] = 1.0
    return layers


def _agreement(matches: int, total: int) -> float:
    return 100.0 * matches / total


def _saturation_total(stats: dict[str, int]) -> int:
    return sum(value for key, value in stats.items() if key.endswith("_saturations"))


def sweep_configs() -> list[tuple[str, FixedPointConfig]]:
    configs = []
    for bits in (8, 12, 16, 24, 32):
        configs.append(
            (
                f"state_{bits}",
                FixedPointConfig(
                    state_bits=bits,
                    param_bits=24,
                    state_int_bits=min(DEFAULT_STATE_INT_BITS, bits - 1),
                ),
            )
        )
    for bits in (6, 8, 12, 16, 24):
        configs.append(
            (
                f"param_{bits}",
                FixedPointConfig(
                    state_bits=32,
                    param_bits=bits,
                    bias_int_bits=min(DEFAULT_BIAS_INT_BITS, bits - 1),
                ),
            )
        )
    return configs


def run_sweep(args, model: LIFReference, dataset) -> dict[str, object]:
    stop = args.start + args.samples
    if stop > len(dataset):
        raise ValueError("Requested sweep range exceeds SHD test set")
    configs = sweep_configs()
    accumulators = {
        name: {
            "hidden_matches": [0, 0],
            "hidden_total": [0, 0],
            "argmax_matches": 0,
            "stats": defaultdict(int),
        }
        for name, _ in configs
    }
    mutation_matches = [0, 0]
    mutation_total = [0, 0]
    mutation_argmax_matches = 0
    with torch.inference_mode():
        for start in range(args.start, stop, args.batch_size):
            batch_stop = min(start + args.batch_size, stop)
            samples, _ = dataset.batch(range(start, batch_stop))
            double_output, double_hidden = model.forward(samples)
            double_argmax = torch.argmax(double_output, dim=1)
            mutated_output, mutated_hidden = model.forward(samples, drop_reset=True)
            mutated_argmax = torch.argmax(mutated_output, dim=1)
            mutation_argmax_matches += int((mutated_argmax == double_argmax).sum())
            for layer_index in range(2):
                mutation_matches[layer_index] += int(
                    (mutated_hidden[layer_index] == double_hidden[layer_index]).sum()
                )
                mutation_total[layer_index] += double_hidden[layer_index].numel()
            for name, config in configs:
                accumulator = accumulators[name]
                fixed_output, fixed_hidden = model.forward(
                    samples,
                    arithmetic="fixed",
                    fixed_config=config,
                    fixed_stats=accumulator["stats"],
                )
                fixed_argmax = torch.argmax(fixed_output, dim=1)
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

    results = {}
    for name, config in configs:
        accumulator = accumulators[name]
        matches = sum(accumulator["hidden_matches"])
        total = sum(accumulator["hidden_total"])
        stats = dict(accumulator["stats"])
        results[name] = {
            "config": config.as_dict(),
            "hidden_matches": matches,
            "hidden_total": total,
            "hidden_agreement_vs_double_percent": _agreement(matches, total),
            "argmax_matches_vs_double": accumulator["argmax_matches"],
            "argmax_total": args.samples,
            "argmax_agreement_vs_double_percent": _agreement(
                accumulator["argmax_matches"], args.samples
            ),
            "saturation_total": _saturation_total(stats),
            "saturation_counts": stats,
        }

    axes = {
        "state": [results[f"state_{bits}"] for bits in (8, 12, 16, 24, 32)],
        "param": [results[f"param_{bits}"] for bits in (6, 8, 12, 16, 24)],
    }
    monotone = {}
    for axis, points in axes.items():
        spike_values = [point["hidden_agreement_vs_double_percent"] for point in points]
        argmax_values = [point["argmax_agreement_vs_double_percent"] for point in points]
        monotone[axis] = {
            "hidden_agreement": all(
                right >= left for left, right in zip(spike_values, spike_values[1:])
            ),
            "argmax_agreement": all(
                right >= left for left, right in zip(argmax_values, argmax_values[1:])
            ),
        }
    mutation_hidden_matches = sum(mutation_matches)
    mutation_hidden_total = sum(mutation_total)
    equation_mutation = {
        "name": "drop_reset",
        "hidden_matches": mutation_hidden_matches,
        "hidden_total": mutation_hidden_total,
        "hidden_agreement_vs_double_percent": _agreement(
            mutation_hidden_matches, mutation_hidden_total
        ),
        "argmax_matches_vs_double": mutation_argmax_matches,
        "argmax_total": args.samples,
        "caught": mutation_hidden_matches < mutation_hidden_total,
    }
    state_mutation_caught = (
        results["state_8"]["hidden_agreement_vs_double_percent"]
        < results["state_32"]["hidden_agreement_vs_double_percent"]
    )
    param_mutation_caught = (
        results["param_6"]["hidden_agreement_vs_double_percent"]
        < results["param_24"]["hidden_agreement_vs_double_percent"]
    )
    mutations = {
        "state_bits": state_mutation_caught,
        "param_bits": param_mutation_caught,
        "drop_reset": equation_mutation["caught"],
    }
    # Hidden-spike agreement is the width-sweep metric. Argmax agreement is
    # reported too, but is not a monotonic statistic on a finite random model.
    gate_pass = (
        all(checks["hidden_agreement"] for checks in monotone.values())
        and all(mutations.values())
    )
    return {
        "results": results,
        "monotone": monotone,
        "monotonicity_gate_metric": "hidden_agreement_vs_double_percent",
        "equation_mutation": equation_mutation,
        "mutations_caught": mutations,
        "gate_pass": gate_pass,
        "failure_reasons": []
        if gate_pass
        else ["hidden sweep non-monotone or mutation not caught"],
    }


def run_plugin(args, model: LIFReference, dataset) -> dict[str, object]:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "build"))
    import sanafe

    stop = args.start + args.samples
    if stop > len(dataset):
        raise ValueError("Requested sample range exceeds SHD test set")
    indices = range(args.start, stop)
    config = FixedPointConfig(
        state_bits=args.state_bits,
        param_bits=args.param_bits,
        state_int_bits=args.state_int_bits,
        alpha_int_bits=args.alpha_int_bits,
        bias_int_bits=args.bias_int_bits,
    )
    result_dir = args.report.parent
    result_dir.mkdir(parents=True, exist_ok=True)
    arch_path = result_dir / (
        f"lif_arch_{args.mode}_s{args.state_bits}_p{args.param_bits}"
        f"_reset{int(args.drop_reset)}.yaml"
    )
    write_architecture(
        arch_path,
        args.mode,
        args.state_bits,
        args.param_bits,
        args.state_int_bits,
        args.alpha_int_bits,
        args.bias_int_bits,
        args.drop_reset,
    )
    arch = sanafe.load_arch(str(arch_path))
    first_sample, _ = dataset.sample(args.start)
    build_started = time.perf_counter()
    network = build_network(sanafe, arch, model, first_sample)
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    build_seconds = time.perf_counter() - build_started

    layer_matches = [0, 0]
    layer_total = [0, 0]
    argmax_matches = 0
    fixed_double_matches = [0, 0]
    fixed_double_total = [0, 0]
    fixed_double_argmax = 0
    fixed_stats: dict[str, int] = defaultdict(int)
    reference_seconds = 0.0
    simulator_seconds = 0.0
    samples_report = []

    with torch.inference_mode():
        for sample_index in indices:
            sample, label = dataset.sample(sample_index)
            set_input_sample(chip, sample)
            chip.reset()
            reference_started = time.perf_counter()
            reference_output, reference_hidden = model.forward(
                sample.unsqueeze(0),
                arithmetic=args.mode,
                fixed_config=config,
                fixed_stats=fixed_stats if args.mode == "fixed" else None,
                sequential=True,
            )
            if args.mode == "fixed":
                double_output, double_hidden = model.forward(
                    sample.unsqueeze(0), sequential=True
                )
            else:
                double_output, double_hidden = reference_output, reference_hidden
            reference_seconds += time.perf_counter() - reference_started

            simulator_started = time.perf_counter()
            simulation = chip.sim(
                N_STEPS + 2,
                timing_model="detailed",
                processing_threads=1,
                scheduler_threads=1,
                spike_trace=True,
            )
            simulator_seconds += time.perf_counter() - simulator_started
            simulated_hidden = simulator_spikes(simulation["spike_trace"])
            mismatch_counts = []
            for layer_index in range(2):
                expected = reference_hidden[layer_index][0]
                observed = simulated_hidden[layer_index]
                matches = int((expected == observed).sum())
                total = expected.numel()
                layer_matches[layer_index] += matches
                layer_total[layer_index] += total
                mismatch_counts.append(total - matches)
                fixed_double_matches[layer_index] += int(
                    (reference_hidden[layer_index] == double_hidden[layer_index]).sum()
                )
                fixed_double_total[layer_index] += total

            simulated_output = model.apply_readout(simulated_hidden[1].unsqueeze(0))
            reference_argmax = int(torch.argmax(reference_output, dim=1)[0])
            simulator_argmax = int(torch.argmax(simulated_output, dim=1)[0])
            double_argmax = int(torch.argmax(double_output, dim=1)[0])
            argmax_matches += int(reference_argmax == simulator_argmax)
            fixed_double_argmax += int(reference_argmax == double_argmax)
            samples_report.append(
                {
                    "index": sample_index,
                    "label": label,
                    "reference_argmax": reference_argmax,
                    "sanafe_argmax": simulator_argmax,
                    "double_argmax": double_argmax,
                    "layer_mismatches": mismatch_counts,
                }
            )

    matches = sum(layer_matches)
    total = sum(layer_total)
    fixed_matches = sum(fixed_double_matches)
    fixed_total = sum(fixed_double_total)
    plugin_exact = matches == total and argmax_matches == args.samples
    failure_reasons = []
    if args.drop_reset:
        if plugin_exact:
            failure_reasons.append("drop-reset mutation was not caught")
    elif not plugin_exact:
        failure_reasons.append(
            f"plugin mismatch: {total - matches} spikes, "
            f"{args.samples - argmax_matches} argmaxes"
        )
    if args.mode == "fixed" and not args.drop_reset:
        if args.expect_quality_drop and fixed_matches == fixed_total:
            failure_reasons.append("fixed-width mutation caused no spike changes")
        elif (
            not args.expect_quality_drop
            and _agreement(fixed_matches, fixed_total) < 99.5
        ):
            failure_reasons.append(
                "generous fixed-point spike agreement is below 99.5%"
            )

    return {
        "mode": args.mode,
        "drop_reset_mutation": args.drop_reset,
        "expect_quality_drop": args.expect_quality_drop,
        "gate_pass": not failure_reasons,
        "failure_reasons": failure_reasons,
        "state_bits": args.state_bits,
        "param_bits": args.param_bits,
        "fixed_config": config.as_dict(),
        "sample_start": args.start,
        "sample_count": args.samples,
        "layer_agreement": [
            {
                "layer": index,
                "matches": layer_matches[index],
                "total": layer_total[index],
                "agreement_percent": _agreement(
                    layer_matches[index], layer_total[index]
                ),
            }
            for index in range(2)
        ],
        "hidden_matches": matches,
        "hidden_total": total,
        "hidden_agreement_percent": _agreement(matches, total),
        "argmax_matches": argmax_matches,
        "argmax_total": args.samples,
        "argmax_agreement_percent": _agreement(argmax_matches, args.samples),
        "fixed_vs_double": {
            "hidden_matches": fixed_matches,
            "hidden_total": fixed_total,
            "hidden_agreement_percent": _agreement(fixed_matches, fixed_total),
            "argmax_matches": fixed_double_argmax,
            "argmax_total": args.samples,
            "argmax_agreement_percent": _agreement(
                fixed_double_argmax, args.samples
            ),
        },
        "saturation_total": _saturation_total(dict(fixed_stats)),
        "saturation_counts": dict(fixed_stats),
        "timings_seconds": {
            "network_build_and_map": build_seconds,
            "reference": reference_seconds,
            "sanafe": simulator_seconds,
        },
        "samples": samples_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--mode", choices=("double", "fixed"), default="double")
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--alpha-int-bits", type=int, default=DEFAULT_ALPHA_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
    parser.add_argument("--drop-reset", action="store_true")
    parser.add_argument("--expect-quality-drop", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "lif" / "results" / "spike_match_report.json",
    )
    args = parser.parse_args()
    if args.start < 0 or args.samples <= 0 or args.batch_size <= 0:
        raise ValueError("start must be nonnegative; samples and batch size positive")

    torch.set_default_dtype(torch.float64)
    started = time.perf_counter()
    model = LIFReference(args.checkpoint, args.seed)
    dataset = SHDDataset(SHD_TEST)
    result = (
        run_sweep(args, model, dataset)
        if args.sweep
        else run_plugin(args, model, dataset)
    )
    result.update(
        {
            "command": shlex.join([sys.executable, *sys.argv]),
            "git_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "model_source": model.model_source,
            "seed": args.seed,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = (
        json.loads(args.report.read_text(encoding="utf-8"))
        if args.report.exists()
        else {"runs": {}}
    )
    if args.sweep:
        key = f"sweep_start{args.start}_n{args.samples}"
    else:
        key = (
            f"{args.mode}_start{args.start}_n{args.samples}"
            f"_s{args.state_bits}_p{args.param_bits}"
            f"_reset{int(args.drop_reset)}"
        )
    report.setdefault("runs", {})[key] = result
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: result}, indent=2, sort_keys=True))
    if not result["gate_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
