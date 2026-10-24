#!/usr/bin/env python3
"""Gate SiLIF SANA-FE spikes against double and fixed PyTorch references."""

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
    ROOT,
    build_network,
    set_input_sample,
    write_architecture,
)
from reference import (
    DEFAULT_A_INT_BITS,
    DEFAULT_BIAS_INT_BITS,
    DEFAULT_B_INT_BITS,
    DEFAULT_BN_SAMPLES,
    DEFAULT_DECAY_INT_BITS,
    DEFAULT_SEED,
    DEFAULT_STATE_INT_BITS,
    FixedPointConfig,
    N_HIDDEN,
    N_STEPS,
    SHD_TEST,
    SHDDataset,
    SiLIFReference,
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


def _saturation_total(stats: dict[str, int]) -> int:
    return sum(value for key, value in stats.items() if key.endswith("_saturations"))


def _config(args: argparse.Namespace) -> FixedPointConfig:
    return FixedPointConfig(
        state_bits=args.state_bits,
        param_bits=args.param_bits,
        state_int_bits=args.state_int_bits,
        decay_int_bits=args.decay_int_bits,
        a_int_bits=args.a_int_bits,
        b_int_bits=args.b_int_bits,
        bias_int_bits=args.bias_int_bits,
    )


def run_match(args: argparse.Namespace) -> dict[str, object]:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "build"))
    import sanafe

    started = time.perf_counter()
    model = SiLIFReference(args.checkpoint, args.seed, args.bn_samples)
    dataset = SHDDataset(SHD_TEST)
    stop = args.start + args.samples
    if args.start < 0 or args.samples <= 0 or stop > len(dataset):
        raise ValueError("requested sample range is outside the SHD test set")
    indices = list(range(args.start, stop))
    config = _config(args)
    result_dir = args.report.parent
    result_dir.mkdir(parents=True, exist_ok=True)
    arch_path = result_dir / (
        f"silif_arch_{args.mode}_s{args.state_bits}_p{args.param_bits}.yaml"
    )
    write_architecture(
        arch_path,
        args.mode,
        args.state_bits,
        args.param_bits,
        args.state_int_bits,
        args.decay_int_bits,
        args.a_int_bits,
        args.b_int_bits,
        args.bias_int_bits,
    )
    arch = sanafe.load_arch(str(arch_path))
    first_sample, _ = dataset.sample(indices[0])
    build_started = time.perf_counter()
    network = build_network(sanafe, arch, model, first_sample)
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    build_seconds = time.perf_counter() - build_started

    layer_matches = [0, 0]
    layer_totals = [0, 0]
    argmax_matches = 0
    fixed_double_matches = [0, 0]
    fixed_double_totals = [0, 0]
    fixed_double_argmax = 0
    mutation_matches = [0, 0]
    mutation_totals = [0, 0]
    fixed_stats: dict[str, int] = defaultdict(int)
    sample_details = []
    reference_seconds = 0.0
    simulator_seconds = 0.0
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
            mutant_hidden = None
            if args.mutation_check:
                _, mutant_hidden = model.forward(
                    sample.unsqueeze(0),
                    arithmetic=args.mode,
                    config=config,
                    sequential=True,
                    mutation="drop_reset",
                )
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
            observed_hidden = simulator_spikes(result["spike_trace"])
            mismatches = []
            for layer_index in range(2):
                expected = reference_hidden[layer_index][0]
                observed = observed_hidden[layer_index]
                matches = int((expected == observed).sum())
                total = expected.numel()
                layer_matches[layer_index] += matches
                layer_totals[layer_index] += total
                mismatches.append(total - matches)
                fixed_double_matches[layer_index] += int(
                    (reference_hidden[layer_index] == double_hidden[layer_index]).sum()
                )
                fixed_double_totals[layer_index] += total
                if mutant_hidden is not None:
                    mutation_matches[layer_index] += int(
                        (mutant_hidden[layer_index][0] == observed).sum()
                    )
                    mutation_totals[layer_index] += total
            observed_output = model.apply_readout(observed_hidden[1].unsqueeze(0))
            reference_argmax = int(torch.argmax(reference_output, dim=1)[0])
            observed_argmax = int(torch.argmax(observed_output, dim=1)[0])
            double_argmax = int(torch.argmax(double_output, dim=1)[0])
            argmax_matches += int(reference_argmax == observed_argmax)
            fixed_double_argmax += int(reference_argmax == double_argmax)
            sample_details.append(
                {
                    "index": sample_index,
                    "label": label,
                    "reference_argmax": reference_argmax,
                    "sanafe_argmax": observed_argmax,
                    "double_argmax": double_argmax,
                    "layer_mismatches": mismatches,
                }
            )
    hidden_matches = sum(layer_matches)
    hidden_total = sum(layer_totals)
    fixed_matches = sum(fixed_double_matches)
    fixed_total = sum(fixed_double_totals)
    run = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "provenance": model.provenance,
        "mode": args.mode,
        "fixed_config": config.as_dict(),
        "sample_start": args.start,
        "sample_count": args.samples,
        "layer_agreement": [
            {
                "layer": index,
                "matches": layer_matches[index],
                "total": layer_totals[index],
                "agreement_percent": 100.0 * layer_matches[index] / layer_totals[index],
            }
            for index in range(2)
        ],
        "hidden_matches": hidden_matches,
        "hidden_total": hidden_total,
        "hidden_agreement_percent": 100.0 * hidden_matches / hidden_total,
        "argmax_matches": argmax_matches,
        "argmax_total": args.samples,
        "argmax_agreement_percent": 100.0 * argmax_matches / args.samples,
        "fixed_vs_double": {
            "hidden_matches": fixed_matches,
            "hidden_total": fixed_total,
            "hidden_agreement_percent": 100.0 * fixed_matches / fixed_total,
            "argmax_matches": fixed_double_argmax,
            "argmax_total": args.samples,
            "argmax_agreement_percent": 100.0 * fixed_double_argmax / args.samples,
        },
        "saturation_counts": dict(fixed_stats),
        "saturation_total": _saturation_total(fixed_stats),
        "timings_seconds": {
            "network_build_and_map": build_seconds,
            "reference": reference_seconds,
            "sanafe": simulator_seconds,
            "total": time.perf_counter() - started,
        },
        "samples": sample_details,
    }
    if args.mutation_check:
        mutant_matches = sum(mutation_matches)
        mutant_total = sum(mutation_totals)
        run["drop_reset_mutant_vs_plugin"] = {
            "matches": mutant_matches,
            "total": mutant_total,
            "agreement_percent": 100.0 * mutant_matches / mutant_total,
            "caught": mutant_matches < mutant_total,
        }
    if hidden_matches != hidden_total or argmax_matches != args.samples:
        raise AssertionError("plugin/reference identity gate failed")
    if args.mode == "fixed" and args.state_bits == 32 and args.param_bits == 24:
        if 100.0 * fixed_matches / fixed_total < 99.5:
            raise AssertionError("generous fixed-vs-double spike gate failed")
    if args.mutation_check and sum(mutation_matches) == sum(mutation_totals):
        raise AssertionError("drop-reset equation mutant was not caught")
    return run


def _sweep_configs() -> list[tuple[str, FixedPointConfig]]:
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
        configs.append((f"param_{bits}", FixedPointConfig(state_bits=32, param_bits=bits)))
    return configs


def _nondecreasing(values: list[float], tolerance: float = 0.0) -> bool:
    return all(right + tolerance >= left for left, right in zip(values, values[1:]))


def run_sweep(args: argparse.Namespace) -> dict[str, object]:
    started = time.perf_counter()
    model = SiLIFReference(args.checkpoint, args.seed, args.bn_samples)
    dataset = SHDDataset(SHD_TEST)
    stop = len(dataset) if args.samples is None else args.start + args.samples
    if args.start < 0 or stop <= args.start or stop > len(dataset):
        raise ValueError("invalid sweep sample range")
    configs = _sweep_configs()
    accumulators = {
        name: {
            "hidden_matches": [0, 0],
            "hidden_totals": [0, 0],
            "argmax_matches": 0,
            "stats": defaultdict(int),
        }
        for name, _ in configs
    }
    with torch.inference_mode():
        for batch_start in range(args.start, stop, args.batch_size):
            batch_stop = min(batch_start + args.batch_size, stop)
            x, _ = dataset.batch(range(batch_start, batch_stop))
            double_output, double_hidden = model.forward(x, arithmetic="double")
            double_argmax = torch.argmax(double_output, dim=1)
            for name, config in configs:
                accumulator = accumulators[name]
                fixed_output, fixed_hidden = model.forward(
                    x,
                    arithmetic="fixed",
                    config=config,
                    fixed_stats=accumulator["stats"],
                )
                accumulator["argmax_matches"] += int(
                    (torch.argmax(fixed_output, dim=1) == double_argmax).sum()
                )
                for layer_index in range(2):
                    accumulator["hidden_matches"][layer_index] += int(
                        (fixed_hidden[layer_index] == double_hidden[layer_index]).sum()
                    )
                    accumulator["hidden_totals"][layer_index] += double_hidden[
                        layer_index
                    ].numel()
            print(f"completed {batch_stop}/{stop}", file=sys.stderr, flush=True)
    total = stop - args.start
    results = {}
    for name, config in configs:
        accumulator = accumulators[name]
        matches = sum(accumulator["hidden_matches"])
        decisions = sum(accumulator["hidden_totals"])
        stats = dict(accumulator["stats"])
        results[name] = {
            "config": config.as_dict(),
            "hidden_matches": matches,
            "hidden_total": decisions,
            "hidden_agreement_vs_double_percent": 100.0 * matches / decisions,
            "argmax_matches_vs_double": accumulator["argmax_matches"],
            "argmax_total": total,
            "argmax_agreement_vs_double_percent":
                100.0 * accumulator["argmax_matches"] / total,
            "saturation_counts": stats,
            "saturation_total": _saturation_total(stats),
        }
    monotonic = {}
    for axis, names in (
        ("state", [f"state_{bits}" for bits in (8, 12, 16, 24, 32)]),
        ("param", [f"param_{bits}" for bits in (6, 8, 12, 16, 24)]),
    ):
        hidden = [results[name]["hidden_agreement_vs_double_percent"] for name in names]
        argmax = [results[name]["argmax_agreement_vs_double_percent"] for name in names]
        monotonic[axis] = {
            "hidden_agreement_nondecreasing": _nondecreasing(hidden),
            "argmax_agreement_nondecreasing": _nondecreasing(argmax),
        }
    report = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "provenance": model.provenance,
        "sample_start": args.start,
        "sample_count": total,
        "results": results,
        "monotonic": monotonic,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if not all(all(checks.values()) for checks in monotonic.values()):
        raise AssertionError("fixed-point sweep is not monotone")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bn-samples", type=int, default=DEFAULT_BN_SAMPLES)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--mode", choices=("double", "fixed"), default="double")
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--decay-int-bits", type=int, default=DEFAULT_DECAY_INT_BITS)
    parser.add_argument("--a-int-bits", type=int, default=DEFAULT_A_INT_BITS)
    parser.add_argument("--b-int-bits", type=int, default=DEFAULT_B_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
    parser.add_argument("--mutation-check", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "silif" / "results" / "spike_match_report.json",
    )
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    if args.sweep:
        run = run_sweep(args)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(run, indent=2, sort_keys=True))
        return
    run = run_match(args)
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = {"runs": {}}
    key = f"{args.mode}_start{args.start}_n{args.samples}_s{args.state_bits}_p{args.param_bits}"
    if args.mutation_check:
        key += "_mutation"
    report.setdefault("runs", {})[key] = run
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: run}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
