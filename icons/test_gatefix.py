#!/usr/bin/env python3
"""Fast regression for fixed-mode selection and every Q-format knob.

This test drives the compiled C-SiLIF and SiLIF plug-ins directly with a tiny
two-neuron network.  Potential traces, rather than an all-neuron agreement
score, make silent fallback to double and ignored format attributes visible.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "build"), str(ROOT / "icons")]

import sanafe  # noqa: E402
from export_snn import write_architecture  # noqa: E402


INPUT_VALUES = [1.0, 0.5, 2.0, 0.0, 1.0, 0.25, 0.0, 2.0]


def _write_test_architecture(path: Path, family: str, config: dict[str, int | str]) -> None:
    if family == "csilif":
        write_architecture(
            path,
            str(config["mode"]),
            int(config["state_bits"]),
            int(config["param_bits"]),
            int(config["state_int_bits"]),
            int(config["alpha_int_bits"]),
            int(config["gain_int_bits"]),
            int(config["bias_int_bits"]),
        )
        return

    # Reuse the same architecture skeleton and switch only the independent
    # soma plug-in/model and its parameter-class attribute names.
    write_architecture(
        path,
        str(config["mode"]),
        int(config["state_bits"]),
        int(config["param_bits"]),
        int(config["state_int_bits"]),
        int(config["decay_int_bits"]),
        int(config["b_int_bits"]),
        int(config["bias_int_bits"]),
    )
    text = path.read_text(encoding="utf-8")
    text = text.replace("libsilif_family.so", "libsilif_soma.so")
    text = text.replace("model: CSiLIF\n", "model: SiLIF\n")
    text = text.replace(
        f"alpha_int_bits: {config['decay_int_bits']}",
        f"decay_int_bits: {config['decay_int_bits']}\n"
        f"                a_int_bits: {config['a_int_bits']}",
    )
    text = text.replace(
        f"gain_int_bits: {config['b_int_bits']}",
        f"b_int_bits: {config['b_int_bits']}\n"
        f"                drive_int_bits: {config['drive_int_bits']}",
    )
    path.write_text(text, encoding="utf-8")


def _potential_trace(
    work: Path, family: str, name: str, config: dict[str, int | str]
) -> list[float]:
    architecture_path = work / f"{family}_{name}.yaml"
    _write_test_architecture(architecture_path, family, config)
    architecture = sanafe.load_arch(str(architecture_path))
    network = sanafe.Network()
    inputs = network.create_neuron_group(
        "input",
        1,
        default_synapse_hw_name="silif_graded_synapse",
        default_dendrite_hw_name="loihi_dendrites",
        soma_hw_name="graded_input",
    )
    target = network.create_neuron_group(
        "target",
        1,
        default_synapse_hw_name="silif_graded_synapse",
        default_dendrite_hw_name="loihi_dendrites",
        soma_hw_name="silif_soma",
        log_spikes=True,
        log_potential=True,
    )
    inputs.map_to_core(architecture.cores()[0])
    target.map_to_core(architecture.cores()[1])
    inputs[0].set_attributes(
        dendrite_attributes={
            "source_id": inputs[0].get_id(),
            "values": INPUT_VALUES,
        }
    )
    if family == "csilif":
        parameters = {
            "alpha_real": "0.8125",
            "alpha_imag": "0.21875",
            "b": "1.71875",
            "bias": "0.15625",
            "start_delay": 1,
        }
    else:
        parameters = {
            "alpha": "0.8125",
            "beta": "0.9375",
            "a": "0.9",
            "b": "1.71875",
            "bias": "0.15625",
            "start_delay": 1,
        }
    target[0].set_attributes(dendrite_attributes=parameters)
    # SiLIF's b term is spike-triggered, so its tiny regression deliberately
    # drives at least one spike; C-SiLIF uses b on every input update.
    weight = "3.0" if family == "silif" else "0.4375"
    inputs.connect_neurons_dense(target, {"w": [weight]})
    chip = sanafe.SpikingChip(architecture)
    chip.load(network)
    result = chip.sim(
        10,
        potential_trace=True,
        processing_threads=1,
        scheduler_threads=1,
    )
    return [float(step[0]) for step in result["potential_trace"]]


class FixedModeGateTest(unittest.TestCase):
    def _assert_family_knobs(
        self,
        family: str,
        double: dict[str, int | str],
        base: dict[str, int | str],
        mutations: dict[str, dict[str, int]],
    ) -> None:
        with tempfile.TemporaryDirectory(
            prefix=f"gatefix-{family}-", dir=ROOT / "build"
        ) as directory:
            work = Path(directory)
            double_trace = _potential_trace(work, family, "double", double)
            base_trace = _potential_trace(work, family, "low_bit", base)
            self.assertNotEqual(
                base_trace,
                double_trace,
                f"{family} fixed mode silently matched double",
            )
            for name, changes in mutations.items():
                config = {**base, **changes}
                trace = _potential_trace(work, family, name, config)
                self.assertNotEqual(
                    trace,
                    base_trace,
                    f"{family} ignored {name}",
                )

    def test_csilif_fixed_mode_and_all_format_knobs(self) -> None:
        common: dict[str, int | str] = {
            "state_bits": 8,
            "param_bits": 6,
            "state_int_bits": 3,
            "alpha_int_bits": 0,
            "gain_int_bits": 1,
            "bias_int_bits": 2,
        }
        self._assert_family_knobs(
            "csilif",
            {**common, "mode": "double"},
            {**common, "mode": "fixed"},
            {
                "state_bits": {"state_bits": 10},
                "param_bits": {"param_bits": 8},
                "state_int_bits": {"state_int_bits": 6},
                "alpha_int_bits": {"alpha_int_bits": 2},
                "gain_int_bits": {"gain_int_bits": 0},
                "bias_int_bits": {"bias_int_bits": 0},
            },
        )

    def test_silif_fixed_mode_and_all_format_knobs(self) -> None:
        common: dict[str, int | str] = {
            "state_bits": 8,
            "param_bits": 6,
            "state_int_bits": 3,
            "decay_int_bits": 0,
            "a_int_bits": 0,
            "b_int_bits": 1,
            "bias_int_bits": 4,
            "drive_int_bits": 3,
        }
        self._assert_family_knobs(
            "silif",
            {**common, "mode": "double"},
            {**common, "mode": "fixed"},
            {
                "state_bits": {"state_bits": 10},
                "param_bits": {"param_bits": 8},
                "state_int_bits": {"state_int_bits": 6},
                "decay_int_bits": {"decay_int_bits": 2},
                "a_int_bits": {"a_int_bits": 5},
                "b_int_bits": {"b_int_bits": 0},
                "bias_int_bits": {"bias_int_bits": 0},
                "drive_int_bits": {"drive_int_bits": 6},
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
