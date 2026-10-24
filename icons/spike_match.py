#!/usr/bin/env python3
"""Compare C-SiLIF hidden spikes from PyTorch and SANA-FE."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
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
from reference import CSiLIFReference, N_HIDDEN, N_STEPS, SHDDataset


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
    parser.add_argument("--reference", choices=("double", "fixed"), default=None)
    parser.add_argument("--state-bits", type=int, default=24)
    parser.add_argument("--param-bits", type=int, default=16)
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "results" / "spike_match_report.json",
    )
    args = parser.parse_args()
    reference_mode = args.reference or args.mode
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
    write_architecture(arch_path, args.mode, args.state_bits, args.param_bits)
    arch = sanafe.load_arch(str(arch_path))
    first_sample, _ = dataset.sample(indices[0])
    build_started = time.perf_counter()
    network = build_network(sanafe, arch, model, first_sample)
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    build_seconds = time.perf_counter() - build_started

    layer_matches = [0, 0]
    layer_total = [0, 0]
    argmax_matches = 0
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
                arithmetic=reference_mode,
                state_bits=args.state_bits,
                param_bits=args.param_bits,
                sequential=True,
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
            simulated_hidden = simulator_spikes(result["spike_trace"])

            mismatches = []
            for layer_index in range(2):
                expected = reference_hidden[layer_index][0]
                observed = simulated_hidden[layer_index]
                matches = int((expected == observed).sum())
                total = expected.numel()
                layer_matches[layer_index] += matches
                layer_total[layer_index] += total
                mismatches.append(total - matches)

            simulated_output = model.apply_readout(simulated_hidden[1].unsqueeze(0))
            reference_argmax = int(torch.argmax(reference_output, dim=1)[0])
            simulator_argmax = int(torch.argmax(simulated_output, dim=1)[0])
            argmax_matches += int(reference_argmax == simulator_argmax)
            sample_details.append(
                {
                    "index": sample_index,
                    "label": label,
                    "reference_argmax": reference_argmax,
                    "sanafe_argmax": simulator_argmax,
                    "layer_mismatches": mismatches,
                }
            )

    total_matches = sum(layer_matches)
    total_decisions = sum(layer_total)
    run_key = (
        f"{args.mode}_s{args.state_bits}_p{args.param_bits}_vs_{reference_mode}"
    )
    command = shlex.join([sys.executable, *sys.argv])
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    run = {
        "command": command,
        "git_sha": git_sha,
        "mode": args.mode,
        "reference_mode": reference_mode,
        "state_bits": args.state_bits,
        "param_bits": args.param_bits,
        "sample_start": args.start,
        "sample_count": len(indices),
        "layer_agreement": [
            {
                "layer": index,
                "matches": layer_matches[index],
                "total": layer_total[index],
                "agreement_percent": 100.0 * layer_matches[index] / layer_total[index],
            }
            for index in range(2)
        ],
        "hidden_matches": total_matches,
        "hidden_total": total_decisions,
        "hidden_agreement_percent": 100.0 * total_matches / total_decisions,
        "argmax_matches": argmax_matches,
        "argmax_total": len(indices),
        "argmax_agreement_percent": 100.0 * argmax_matches / len(indices),
        "timings_seconds": {
            "network_build_and_map": build_seconds,
            "reference": reference_seconds,
            "sanafe": simulator_seconds,
            "total": time.perf_counter() - started,
        },
        "samples": sample_details,
    }
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = {}
    report.setdefault("runs", {})[run_key] = run
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({run_key: run}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
