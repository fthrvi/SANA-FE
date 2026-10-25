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

ICONS_DIR = Path(__file__).resolve().parents[1]
if str(ICONS_DIR) not in sys.path:
    # Keep this script's directory first so unqualified ``reference`` and
    # ``export_snn`` resolve to the SiLIF implementations; the shared metric
    # helper is found in the parent only after those local modules.
    sys.path.append(str(ICONS_DIR))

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
    DEFAULT_A_INT_BITS,
    DEFAULT_BIAS_INT_BITS,
    DEFAULT_B_INT_BITS,
    DEFAULT_AUTORANGE_BATCH_SIZE,
    DEFAULT_AUTORANGE_SAMPLES,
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


def _saturations_by_class(stats: dict[str, int]) -> dict[str, int]:
    grouped = {name: 0 for name in ("state", "decay", "gain", "bias", "drive")}
    for key, value in stats.items():
        if not key.endswith("_saturations"):
            continue
        operation = key.removesuffix("_saturations").split("_", 1)[1]
        if operation in {"alpha", "beta"}:
            grouped["decay"] += value
        elif operation in {"a", "b"}:
            grouped["gain"] += value
        elif operation == "bias":
            grouped["bias"] += value
        elif operation in {
            "input",
            "input_bias",
            "drive",
            "bias_to_drive",
            "w_to_drive",
        }:
            grouped["drive"] += value
        else:
            grouped["state"] += value
    return grouped


def _manual_config(args: argparse.Namespace) -> FixedPointConfig:
    return FixedPointConfig(
        state_bits=args.state_bits,
        param_bits=args.param_bits,
        state_int_bits=args.state_int_bits,
        decay_int_bits=args.decay_int_bits,
        a_int_bits=args.a_int_bits,
        b_int_bits=args.b_int_bits,
        bias_int_bits=args.bias_int_bits,
        drive_int_bits=(
            args.state_int_bits
            if args.drive_int_bits is None
            else args.drive_int_bits
        ),
    )


def _select_config(
    args: argparse.Namespace, model: SiLIFReference
) -> tuple[FixedPointConfig, dict[str, object]]:
    if args.format == "auto":
        config, calibration = model.autorange(
            samples=args.calibration_samples,
            batch_size=args.calibration_batch_size,
            state_bits=args.state_bits,
            param_bits=args.param_bits,
        )
        return config, {"mode": "auto", "calibration": calibration}
    config = _manual_config(args)
    return config, {"mode": "manual", "calibration": None}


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
    config, format_selection = _select_config(args, model)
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
        config.state_int_bits,
        config.decay_int_bits,
        config.a_int_bits,
        config.b_int_bits,
        config.bias_int_bits,
        config.drive_int_bits,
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
    fixed_double_counts = [empty_spike_counts(), empty_spike_counts()]
    fixed_double_argmax = 0
    mutation_counts = [empty_spike_counts(), empty_spike_counts()]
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
                comparison = spike_counts(expected, observed)
                add_spike_counts(plugin_reference_counts[layer_index], comparison)
                mismatches.append(
                    comparison["false_positives"] + comparison["false_negatives"]
                )
                add_spike_counts(
                    fixed_double_counts[layer_index],
                    spike_counts(double_hidden[layer_index], reference_hidden[layer_index]),
                )
                if mutant_hidden is not None:
                    add_spike_counts(
                        mutation_counts[layer_index],
                        spike_counts(mutant_hidden[layer_index][0], observed),
                    )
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
    layer_metrics = [spike_metrics(counts) for counts in plugin_reference_counts]
    combined_metrics = spike_metrics(combine_spike_counts(plugin_reference_counts))
    fixed_double_layer_metrics = [spike_metrics(counts) for counts in fixed_double_counts]
    fixed_double_metrics = spike_metrics(combine_spike_counts(fixed_double_counts))
    run = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "provenance": model.provenance,
        "mode": args.mode,
        "fixed_config": config.as_dict(),
        "format_selection": format_selection,
        "sample_start": args.start,
        "sample_count": args.samples,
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
        "argmax_total": args.samples,
        "argmax_agreement_percent": 100.0 * argmax_matches / args.samples,
        "fixed_vs_double": {
            "layers": [
                {"layer": index, **fixed_double_layer_metrics[index]}
                for index in range(2)
            ],
            "hidden_matches": fixed_double_metrics["matches"],
            "hidden_total": fixed_double_metrics["total"],
            "hidden_agreement_percent": fixed_double_metrics["agreement_percent"],
            "hidden_spike_metrics": fixed_double_metrics,
            "argmax_matches": fixed_double_argmax,
            "argmax_total": args.samples,
            "argmax_agreement_percent": 100.0 * fixed_double_argmax / args.samples,
        },
        "saturation_counts": dict(fixed_stats),
        "saturation_counts_by_class": _saturations_by_class(fixed_stats),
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
        mutation_layer_metrics = [spike_metrics(counts) for counts in mutation_counts]
        mutation_metrics = spike_metrics(combine_spike_counts(mutation_counts))
        run["drop_reset_mutant_vs_plugin"] = {
            **mutation_metrics,
            "layers": [
                {"layer": index, **mutation_layer_metrics[index]}
                for index in range(2)
            ],
            "caught": mutation_metrics["matches"] < mutation_metrics["total"],
        }
    gate_failures = []
    for layer_index, metrics in enumerate(layer_metrics):
        if not exact_positive_match(metrics):
            gate_failures.append(
                f"layer {layer_index} plugin/reference precision and recall are not 1.0"
            )
    if argmax_matches != args.samples:
        gate_failures.append("plugin/reference readout argmax is not exact")
    if args.mode == "fixed" and args.state_bits == 32 and args.param_bits == 24:
        for layer_index, metrics in enumerate(fixed_double_layer_metrics):
            if metrics["jaccard"] < 0.99:
                gate_failures.append(
                    f"layer {layer_index} generous fixed/double Jaccard is below 0.99"
                )
    if args.mutation_check and not run["drop_reset_mutant_vs_plugin"]["caught"]:
        gate_failures.append("drop-reset equation mutant was not caught")
    run["gates"] = {
        "plugin_vs_reference_positive_exact": all(
            exact_positive_match(metrics) for metrics in layer_metrics
        ),
        "plugin_vs_reference_argmax_exact": argmax_matches == args.samples,
        "generous_fixed_vs_double_jaccard_per_layer_at_least_0_99": (
            None
            if args.mode != "fixed" or args.state_bits != 32 or args.param_bits != 24
            else all(metrics["jaccard"] >= 0.99 for metrics in fixed_double_layer_metrics)
        ),
        "drop_reset_mutant_caught": (
            run["drop_reset_mutant_vs_plugin"]["caught"]
            if args.mutation_check
            else None
        ),
        "failures": gate_failures,
    }
    return run


def _sweep_configs(
    base: FixedPointConfig, hold_integer_bits: bool
) -> list[tuple[str, FixedPointConfig]]:
    configs = []
    for bits in (8, 12, 16, 24, 32):
        configs.append(
            (
                f"state_{bits}",
                FixedPointConfig(
                    state_bits=bits,
                    param_bits=base.param_bits,
                    state_int_bits=(
                        base.state_int_bits
                        if hold_integer_bits
                        else min(base.state_int_bits, bits - 1)
                    ),
                    decay_int_bits=base.decay_int_bits,
                    a_int_bits=base.a_int_bits,
                    b_int_bits=base.b_int_bits,
                    bias_int_bits=base.bias_int_bits,
                    drive_int_bits=(
                        base.drive_int_bits
                        if hold_integer_bits
                        else min(base.drive_int_bits, bits - 1)
                    ),
                ),
            )
        )
    for bits in (6, 8, 12, 16, 24):
        configs.append(
            (
                f"param_{bits}",
                FixedPointConfig(
                    state_bits=base.state_bits,
                    param_bits=bits,
                    state_int_bits=base.state_int_bits,
                    decay_int_bits=base.decay_int_bits,
                    a_int_bits=base.a_int_bits,
                    b_int_bits=base.b_int_bits,
                    bias_int_bits=base.bias_int_bits,
                    drive_int_bits=base.drive_int_bits,
                ),
            )
        )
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
    base_config, format_selection = _select_config(args, model)
    configs = _sweep_configs(base_config, hold_integer_bits=args.format == "auto")
    valid_configs = []
    invalid_configs = {}
    for name, config in configs:
        try:
            config.formats()
        except ValueError as error:
            # Auto sweeps deliberately retain the measured integer allocation.
            # If a coarse total width cannot contain that allocation plus its
            # sign bit, report the point as unrepresentable instead of silently
            # shrinking its range or aborting the entire sweep.
            invalid_configs[name] = {
                "status": "unrepresentable",
                "reason": str(error),
                "requested_config": dict(vars(config)),
            }
        else:
            valid_configs.append((name, config))
    accumulators = {
        name: {
            "spike_counts": [empty_spike_counts(), empty_spike_counts()],
            "argmax_matches": 0,
            "stats": defaultdict(int),
        }
        for name, _ in valid_configs
    }
    with torch.inference_mode():
        for batch_start in range(args.start, stop, args.batch_size):
            batch_stop = min(batch_start + args.batch_size, stop)
            x, _ = dataset.batch(range(batch_start, batch_stop))
            double_output, double_hidden = model.forward(x, arithmetic="double")
            double_argmax = torch.argmax(double_output, dim=1)
            for name, config in valid_configs:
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
                    add_spike_counts(
                        accumulator["spike_counts"][layer_index],
                        spike_counts(
                            double_hidden[layer_index], fixed_hidden[layer_index]
                        ),
                    )
            print(f"completed {batch_stop}/{stop}", file=sys.stderr, flush=True)
    total = stop - args.start
    results = dict(invalid_configs)
    for name, config in valid_configs:
        accumulator = accumulators[name]
        layer_metrics = [
            spike_metrics(counts) for counts in accumulator["spike_counts"]
        ]
        combined_metrics = spike_metrics(
            combine_spike_counts(accumulator["spike_counts"])
        )
        stats = dict(accumulator["stats"])
        results[name] = {
            "config": config.as_dict(),
            "hidden_matches": combined_metrics["matches"],
            "hidden_total": combined_metrics["total"],
            "hidden_agreement_vs_double_percent": combined_metrics["agreement_percent"],
            "hidden_spike_metrics_vs_double": combined_metrics,
            "layers_vs_double": [
                {"layer": layer_index, **metrics}
                for layer_index, metrics in enumerate(layer_metrics)
            ],
            "argmax_matches_vs_double": accumulator["argmax_matches"],
            "argmax_total": total,
            "argmax_agreement_vs_double_percent":
                100.0 * accumulator["argmax_matches"] / total,
            "saturation_counts": stats,
            "saturation_counts_by_class": _saturations_by_class(stats),
            "saturation_total": _saturation_total(stats),
        }
    monotonic = {}
    for axis, names in (
        ("state", [f"state_{bits}" for bits in (8, 12, 16, 24, 32)]),
        ("param", [f"param_{bits}" for bits in (6, 8, 12, 16, 24)]),
    ):
        measured_names = [name for name in names if name not in invalid_configs]
        hidden = [
            results[name]["hidden_agreement_vs_double_percent"]
            for name in measured_names
        ]
        argmax = [
            results[name]["argmax_agreement_vs_double_percent"]
            for name in measured_names
        ]
        monotonic[axis] = {
            "measured_points": measured_names,
            "unrepresentable_points": [
                name for name in names if name in invalid_configs
            ],
            "hidden_agreement_nondecreasing": _nondecreasing(hidden),
            "argmax_agreement_nondecreasing": _nondecreasing(argmax),
        }
    report = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "provenance": model.provenance,
        "format_selection": format_selection,
        "base_fixed_config": base_config.as_dict(),
        "sample_start": args.start,
        "sample_count": total,
        "results": results,
        "unrepresentable_points": invalid_configs,
        "monotonic": monotonic,
        "elapsed_seconds": time.perf_counter() - started,
    }
    report["gates"] = {
        "all_requested_points_representable": not invalid_configs,
        "monotonic": all(
            checks["hidden_agreement_nondecreasing"]
            and checks["argmax_agreement_nondecreasing"]
            for checks in monotonic.values()
        ),
        "generous_fixed_vs_double_jaccard_per_layer_at_least_0_99": all(
            layer["jaccard"] >= 0.99
            for layer in results["state_32"]["layers_vs_double"]
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bn-samples", type=int, default=DEFAULT_BN_SAMPLES)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--mode", choices=("double", "fixed"), default="double")
    parser.add_argument("--format", choices=("auto", "manual"), default="auto")
    parser.add_argument(
        "--calibration-samples", type=int, default=DEFAULT_AUTORANGE_SAMPLES
    )
    parser.add_argument(
        "--calibration-batch-size", type=int, default=DEFAULT_AUTORANGE_BATCH_SIZE
    )
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--decay-int-bits", type=int, default=DEFAULT_DECAY_INT_BITS)
    parser.add_argument("--a-int-bits", type=int, default=DEFAULT_A_INT_BITS)
    parser.add_argument("--b-int-bits", type=int, default=DEFAULT_B_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
    parser.add_argument(
        "--drive-int-bits",
        type=int,
        help="manual drive magnitude bits (defaults to --state-int-bits)",
    )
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
        if not run["gates"]["all_requested_points_representable"]:
            raise AssertionError("one or more fixed-point sweep widths are unrepresentable")
        if not run["gates"]["monotonic"]:
            raise AssertionError("fixed-point sweep is not monotone")
        if not run["gates"][
            "generous_fixed_vs_double_jaccard_per_layer_at_least_0_99"
        ]:
            raise AssertionError("generous fixed-vs-double per-layer Jaccard gate failed")
        return
    run = run_match(args)
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = {"runs": {}}
    key = (
        f"{args.mode}_{args.format}_start{args.start}_n{args.samples}"
        f"_s{args.state_bits}_p{args.param_bits}"
    )
    if args.mutation_check:
        key += "_mutation"
    report.setdefault("runs", {})[key] = run
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: run}, indent=2, sort_keys=True))
    if run["gates"]["failures"]:
        raise AssertionError("; ".join(run["gates"]["failures"]))


if __name__ == "__main__":
    main()
