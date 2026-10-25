#!/usr/bin/env python3
"""Focused regression tests for the divergence-analysis controls."""

from __future__ import annotations

import torch

from divergence import AutoFormat, SaturationStats, _integer_bits


def test_divergence_auto_range_headroom_rule() -> None:
    assert _integer_bits(0.0) == 0
    assert _integer_bits(1.0) == 1
    assert _integer_bits(773509.9724281554) == 21


def test_state_width_does_not_change_parameter_width() -> None:
    config = AutoFormat(
        state_bits=16,
        param_bits=24,
        state_int_bits=15,
        drive_int_bits=10,
        decay_int_bits=1,
        coupling_int_bits=1,
        gain_int_bits=2,
        bias_int_bits=6,
    )
    formats = config.formats()
    assert formats["state"].bits == formats["drive"].bits == 16
    assert all(
        formats[name].bits == 24
        for name in ("decay", "coupling", "gain", "bias")
    )


def test_saturation_counts_separate_divergent_and_other_neurons() -> None:
    stats = SaturationStats(
        [torch.tensor([True, False, True]), torch.tensor([False])]
    )
    stats.record(
        0,
        "u_accumulate",
        torch.tensor([[True, True, False], [False, True, True]]),
    )
    assert stats.report()["by_neuron_group"] == {
        "divergent": 2,
        "other": 2,
    }
