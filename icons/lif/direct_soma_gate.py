#!/usr/bin/env python3
"""Direct ABI gate for LIFSoma when the full SANA-FE build is unavailable.

This loads the real plug-in factory and drives its virtual soma interface. It
validates recurrence arithmetic but does not validate mapping, graded synapse
delivery, or simulator scheduling; ``spike_match.py`` remains the full gate.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from reference import (
    AUTORANGE_CALIBRATION_BATCH_SIZE,
    AUTORANGE_CALIBRATION_SAMPLES,
    FixedPointConfig,
    FoldedLayer,
    LIFReference,
    MODEL_SEED,
    ROOT,
    SHDDataset,
    SHD_TEST,
    SHD_TRAIN,
)
from spike_metrics import SpikeMetricAccumulator, combined_metrics


def load_bridge(path: Path):
    bridge = ctypes.CDLL(str(path))
    run = bridge.lif_run_layer
    run.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        *([ctypes.c_int] * 6),
        *([np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 3),
        ctypes.c_int,
        ctypes.c_int,
        np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
    ]
    run.restype = ctypes.c_int
    return run


def run_layer(
    run, plugin: Path, model, config, mode, values, layer, drop_reset=False
):
    folded = layer["folded"]
    assert isinstance(folded, FoldedLayer)
    current = model._linear(values, folded.weight, sequential=True).numpy()
    batch, timesteps, neurons = current.shape
    current = np.ascontiguousarray(
        current.transpose(1, 0, 2).reshape(timesteps, batch * neurons)
    )
    alpha = np.ascontiguousarray(
        layer["alpha"].numpy()[None, :].repeat(batch, 0).reshape(-1)
    )
    bias = np.ascontiguousarray(
        folded.bias.numpy()[None, :].repeat(batch, 0).reshape(-1)
    )
    spikes = np.zeros((timesteps, batch * neurons), np.uint8)
    parameter_saturations = ctypes.c_double()
    dynamic_saturations = ctypes.c_double()
    class_saturations = np.zeros(6, np.float64)
    code = run(
        str(plugin).encode(),
        mode.encode(),
        config.state_bits,
        config.state_int_bits,
        config.param_bits,
        config.alpha_int_bits,
        config.bias_int_bits,
        int(drop_reset),
        alpha,
        bias,
        current,
        timesteps,
        batch * neurons,
        spikes,
        ctypes.byref(parameter_saturations),
        ctypes.byref(dynamic_saturations),
        class_saturations,
    )
    if code:
        raise RuntimeError(f"LIF soma bridge failed with code {code}")
    tensor = spikes.reshape(timesteps, batch, neurons).transpose(1, 0, 2)
    return (
        torch.from_numpy(tensor.astype(np.float64)),
        parameter_saturations.value,
        dynamic_saturations.value,
        class_saturations,
    )


def gate(run, plugin, model, dataset, start, samples, batch_size, mode, config):
    metrics = [SpikeMetricAccumulator(), SpikeMetricAccumulator()]
    argmax_matches = 0
    saturations = [0.0, 0.0]
    saturation_classes = {
        name: [0.0, 0.0]
        for name in (
            "state",
            "decay_parameters",
            "gain_parameters",
            "bias",
            "summed_input",
            "drive",
        )
    }
    for batch_start in range(start, start + samples, batch_size):
        batch_stop = min(batch_start + batch_size, start + samples)
        original, _ = dataset.batch(range(batch_start, batch_stop))
        values = original
        observed = []
        for layer_index, layer in enumerate(model.hidden):
            values, parameter, dynamic, classes = run_layer(
                run, plugin, model, config, mode, values, layer
            )
            observed.append(values)
            saturations[layer_index] += parameter + dynamic
            for class_index, name in enumerate(saturation_classes):
                saturation_classes[name][layer_index] += classes[class_index]
        stats = defaultdict(int)
        expected_output, expected = model.forward(
            original,
            arithmetic=mode,
            fixed_config=config,
            fixed_stats=stats,
            sequential=True,
        )
        observed_output = model.apply_readout(observed[-1])
        argmax_matches += int(
            (
                torch.argmax(observed_output, dim=1)
                == torch.argmax(expected_output, dim=1)
            ).sum()
        )
        for index in range(2):
            metrics[index].update(expected[index], observed[index])
    layer_metrics = [metric.as_dict() for metric in metrics]
    return {
        "start": start,
        "samples": samples,
        "mode": mode,
        "fixed_config": config.as_dict(),
        "layer_matches": [metric["matches"] for metric in layer_metrics],
        "layer_totals": [metric["total"] for metric in layer_metrics],
        "layer_spike_metrics": layer_metrics,
        "combined_spike_metrics": combined_metrics(metrics),
        "argmax_matches": argmax_matches,
        "argmax_total": samples,
        "plugin_saturations": saturations,
        "plugin_saturations_by_class_and_layer": saturation_classes,
        "gate_pass": (
            all(
                metric["precision"] == 1.0 and metric["recall"] == 1.0
                for metric in layer_metrics
            )
            and argmax_matches == samples
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument(
        "--format",
        dest="format_mode",
        choices=("auto", "manual"),
        help="default: auto with --checkpoint, manual otherwise",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=AUTORANGE_CALIBRATION_SAMPLES,
    )
    parser.add_argument(
        "--calibration-batch-size",
        type=int,
        default=AUTORANGE_CALIBRATION_BATCH_SIZE,
    )
    parser.add_argument(
        "--bridge",
        type=Path,
        default=ROOT / "build" / "plugins" / "liblif_soma_bridge.so",
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        default=ROOT / "build" / "plugins" / "liblif_soma.so",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "icons" / "lif" / "results" / "direct_soma_report.json",
    )
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    model = LIFReference(args.checkpoint, args.seed)
    dataset = SHDDataset(SHD_TEST)
    run = load_bridge(args.bridge)
    format_mode = args.format_mode or (
        "auto" if args.checkpoint is not None else "manual"
    )
    if format_mode == "auto":
        generous, format_selection = model.auto_fixed_point_config(
            SHDDataset(SHD_TRAIN),
            calibration_samples=args.calibration_samples,
            calibration_batch_size=args.calibration_batch_size,
        )
    else:
        generous = FixedPointConfig()
        format_selection = {
            "strategy": "manual",
            "chosen_config": generous.as_dict(),
        }
    state_mutation = FixedPointConfig(
        state_bits=generous.state_int_bits + 1,
        param_bits=generous.param_bits,
        state_int_bits=generous.state_int_bits,
        alpha_int_bits=generous.alpha_int_bits,
        bias_int_bits=generous.bias_int_bits,
    )
    param_mutation = FixedPointConfig(
        state_bits=generous.state_bits,
        param_bits=max(generous.alpha_int_bits, generous.bias_int_bits) + 1,
        state_int_bits=generous.state_int_bits,
        alpha_int_bits=generous.alpha_int_bits,
        bias_int_bits=generous.bias_int_bits,
    )
    mutation_samples = min(args.samples, 30)
    runs = [
        gate(
            run, args.plugin, model, dataset, 0, args.samples,
            args.batch_size, "double", generous
        ),
        gate(
            run, args.plugin, model, dataset, args.samples, args.samples,
            args.batch_size, "double", generous
        ),
        gate(
            run, args.plugin, model, dataset, 0, args.samples,
            args.batch_size, "fixed", generous
        ),
        gate(
            run, args.plugin, model, dataset, 0, mutation_samples,
            args.batch_size, "fixed", state_mutation
        ),
        gate(
            run, args.plugin, model, dataset, 0, mutation_samples,
            args.batch_size, "fixed", param_mutation
        ),
    ]
    mutation_input, _ = dataset.batch(range(4))
    normal, _, _, _ = run_layer(
        run, args.plugin, model, generous, "double",
        mutation_input, model.hidden[0]
    )
    mutated, _, _, _ = run_layer(
        run, args.plugin, model, generous, "double",
        mutation_input, model.hidden[0], drop_reset=True
    )
    reset_metrics_accumulator = SpikeMetricAccumulator()
    reset_metrics_accumulator.update(normal, mutated)
    reset_metrics = reset_metrics_accumulator.as_dict()
    reset_mismatches = int(reset_metrics["total"] - reset_metrics["matches"])
    report = {
        "qualification": (
            "Direct compiled-soma ABI test; not a substitute for SANA-FE "
            "mapping, graded-synapse, scheduling, or DVS regression gates."
        ),
        "model_source": model.model_source,
        "checkpoint_sha256": getattr(model, "checkpoint_sha256", None),
        "format_selection": format_selection,
        "runs": runs,
        "drop_reset_mutation": {
            "samples": 4,
            "layer0_mismatches": reset_mismatches,
            "spike_metrics": reset_metrics,
            "caught": reset_mismatches > 0,
        },
        "gate_pass": (
            all(run_result["gate_pass"] for run_result in runs)
            and reset_mismatches > 0
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["gate_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
