#!/usr/bin/env python3
"""Regression tests for trained-range formats and clamp coverage."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest
import torch

from reference import (
    AdLIFReference,
    require_checkpoint_run_json,
    saturation_counts_by_class,
)


@pytest.fixture(scope="module")
def model() -> AdLIFReference:
    torch.set_default_dtype(torch.float64)
    return AdLIFReference()


def test_auto_integer_bits_include_one_headroom_bit() -> None:
    assert AdLIFReference._auto_integer_bits(0.0) == 0
    assert AdLIFReference._auto_integer_bits(0.75) == 1
    assert AdLIFReference._auto_integer_bits(1.0) == 1
    assert AdLIFReference._auto_integer_bits(4.41) == 4


def test_saturation_counts_are_reported_per_format_class() -> None:
    stats = defaultdict(int)
    stats.update(
        {
            "layer0_alpha_saturations": 1,
            "layer0_a_saturations": 2,
            "layer0_b_saturations": 3,
            "layer0_bias_saturations": 4,
            "layer0_input_saturations": 5,
            "layer0_u_accumulate_saturations": 6,
        }
    )
    assert saturation_counts_by_class(stats) == {
        "state": 6,
        "input_drive": 5,
        "decay_params": 1,
        "coupling_params": 2,
        "gain_params": 3,
        "bias": 4,
    }


def test_synthetic_checkpoint_exercises_every_clamp(
    model: AdLIFReference,
) -> None:
    report = model.synthetic_clamp_check()
    assert report["baseline_matches_original"]
    assert report["pass"]
    assert all(
        mutation["mismatches"] > 0
        for mutation in report["mutations"].values()
    )


def test_auto_format_rejects_short_calibration(model: AdLIFReference) -> None:
    with pytest.raises(ValueError, match="at least 64 SHD TRAIN samples"):
        model.auto_fixed_point_config(calibration_samples=63)


def test_checkpoint_run_json_is_required_before_load(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run" / "checkpoints" / "best_model.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    with pytest.raises(FileNotFoundError, match="before model load"):
        require_checkpoint_run_json(checkpoint)
