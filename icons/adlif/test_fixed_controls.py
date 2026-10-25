#!/usr/bin/env python3
"""Regression tests proving adLIF fixed arithmetic and every width knob execute."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

from export_snn import build_network, write_architecture
from reference import (
    AdLIFReference,
    FixedPointConfig,
    N_STEPS,
    ROOT,
    SHDDataset,
    SHD_TEST,
)
from spike_match import simulator_spikes


sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build"))
import sanafe  # noqa: E402


def _run_plugin(
    model: AdLIFReference,
    sample: torch.Tensor,
    directory: Path,
    name: str,
    arithmetic: str,
    config: FixedPointConfig,
) -> list[torch.Tensor]:
    arch_path = directory / f"{name}.yaml"
    write_architecture(
        arch_path,
        arithmetic,
        config.state_bits,
        config.param_bits,
        config.state_int_bits,
        config.drive_int_bits,
        config.decay_int_bits,
        config.coupling_int_bits,
        config.gain_int_bits,
        config.bias_int_bits,
    )
    arch = sanafe.load_arch(str(arch_path))
    network = build_network(sanafe, arch, model, sample)
    chip = sanafe.SpikingChip(arch)
    chip.load(network)
    result = chip.sim(
        N_STEPS + 2,
        timing_model="detailed",
        processing_threads=1,
        scheduler_threads=1,
        spike_trace=True,
    )
    spikes = simulator_spikes(result["spike_trace"])
    del chip, network, arch
    gc.collect()
    return spikes


def _mismatches(left: list[torch.Tensor], right: list[torch.Tensor]) -> int:
    return sum(int((a != b).sum()) for a, b in zip(left, right))


def test_fixed_mode_and_all_width_controls_change_plugin_execution(tmp_path: Path) -> None:
    torch.set_default_dtype(torch.float64)
    model = AdLIFReference()
    sample, _ = SHDDataset(SHD_TEST).sample(0)
    default = FixedPointConfig()
    double_spikes = _run_plugin(
        model, sample, tmp_path, "double", "double", default
    )
    fixed_spikes = _run_plugin(
        model, sample, tmp_path, "fixed", "fixed", default
    )
    assert _mismatches(fixed_spikes, double_spikes) > 0, (
        "fixed mode silently fell back to double"
    )

    mutations = {
        "state_bits": FixedPointConfig(state_bits=8, state_int_bits=7),
        "param_bits": FixedPointConfig(param_bits=6),
        "state_int_bits": FixedPointConfig(state_int_bits=0),
        "drive_int_bits": FixedPointConfig(drive_int_bits=0),
        "decay_int_bits": FixedPointConfig(decay_int_bits=1),
        "coupling_int_bits": FixedPointConfig(coupling_int_bits=0),
        "gain_int_bits": FixedPointConfig(gain_int_bits=0),
        "bias_int_bits": FixedPointConfig(bias_int_bits=0),
    }
    for name, config in mutations.items():
        mutated = _run_plugin(
            model, sample, tmp_path, name, "fixed", config
        )
        assert _mismatches(mutated, fixed_spikes) > 0, (
            f"{name} did not change fixed plug-in spikes"
        )
