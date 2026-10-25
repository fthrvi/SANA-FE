#!/usr/bin/env python3
"""Fast regression for LIF autorange rules and fixed-width sweep invariants."""

from reference import FixedPointConfig, integer_bits_with_headroom
from spike_match import saturation_counts_by_class, sweep_configs


def main() -> None:
    assert integer_bits_with_headroom(0.0) == 0
    assert integer_bits_with_headroom(0.9607894391523232) == 1
    assert integer_bits_with_headroom(4.411650390703758) == 4
    assert integer_bits_with_headroom(210.33484665484835) == 9

    base = FixedPointConfig(
        state_bits=32,
        param_bits=24,
        state_int_bits=9,
        alpha_int_bits=1,
        bias_int_bits=4,
    )
    configs, widths = sweep_configs(base)
    assert widths == {
        "state": [10, 12, 16, 24, 32],
        "param": [6, 8, 12, 16, 24],
    }
    for _, config in configs:
        assert config.state_int_bits == base.state_int_bits
        assert config.alpha_int_bits == base.alpha_int_bits
        assert config.bias_int_bits == base.bias_int_bits
        config.formats()

    classified = saturation_counts_by_class(
        {
            "layer0_alpha_saturations": 1,
            "layer0_bias_saturations": 2,
            "layer0_input_saturations": 3,
            "layer0_drive_saturations": 4,
            "layer0_potential_saturations": 5,
        }
    )
    assert classified == {
        "state": 5,
        "decay_parameters": 1,
        "gain_parameters": 0,
        "bias": 2,
        "summed_input": 3,
        "drive": 4,
    }


if __name__ == "__main__":
    main()
