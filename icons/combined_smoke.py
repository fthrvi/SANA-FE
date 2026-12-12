#!/usr/bin/env python3
"""Map one 140->64->20 network per ICONS soma plug-in on one architecture."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCH_PATH = ROOT / "icons" / "combined_smoke_arch.yaml"
DEFAULT_REPORT = ROOT / "icons" / "results" / "combined_smoke_report.json"

PLUGINS = (
    ("lif", "lif_input", "lif_soma", "lif_graded_synapse", "lif_synapse"),
    (
        "silif",
        "silif_input",
        "silif_soma",
        "silif_graded_synapse",
        "silif_synapse",
    ),
    (
        "csilif",
        "csilif_input",
        "csilif_soma",
        "csilif_graded_synapse",
        "csilif_synapse",
    ),
    (
        "adlif",
        "adlif_input",
        "adlif_soma",
        "adlif_graded_synapse",
        "adlif_synapse",
    ),
)


def build_network(sanafe, architecture):
    network = sanafe.Network()
    cores = architecture.cores()
    expected_cores: list[dict[str, object]] = []

    for plugin_index, (name, input_hw, soma_hw, graded_hw, synapse_hw) in enumerate(
        PLUGINS
    ):
        core_base = plugin_index * 3
        inputs = network.create_neuron_group(
            f"{name}_input",
            140,
            default_synapse_hw_name=graded_hw,
            default_dendrite_hw_name="smoke_dendrite",
            soma_hw_name=input_hw,
        )
        hidden = network.create_neuron_group(
            f"{name}_hidden",
            64,
            default_synapse_hw_name=synapse_hw,
            default_dendrite_hw_name="smoke_dendrite",
            soma_hw_name=soma_hw,
        )
        output = network.create_neuron_group(
            f"{name}_output",
            20,
            default_synapse_hw_name=synapse_hw,
            default_dendrite_hw_name="smoke_dendrite",
            soma_hw_name=soma_hw,
        )

        for offset, (group, layer) in enumerate(
            ((inputs, "input"), (hidden, "hidden"), (output, "output"))
        ):
            group.map_to_core(cores[core_base + offset])
            expected_cores.append(
                {
                    "core_id": core_base + offset,
                    "plugin": name,
                    "layer": layer,
                    "mapped_neurons": len(group),
                }
            )

        inputs.connect_neurons_dense(hidden, {"w": [1.0] * (140 * 64)})
        hidden.connect_neurons_dense(output, {"w": [1.0] * (64 * 20)})

    return network, expected_cores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "build"))
    import sanafe

    # The architecture file names plug-ins as @BUILD@/plugins/lib*.so.
    with tempfile.TemporaryDirectory() as tmp:
        arch_file = Path(tmp) / ARCH_PATH.name
        arch_file.write_text(
            ARCH_PATH.read_text().replace("@BUILD@", str(ROOT / "build"))
        )
        architecture = sanafe.load_arch(str(arch_file))
    network, expected_cores = build_network(sanafe, architecture)
    chip = sanafe.SpikingChip(architecture)
    chip.load(network)

    described_cores = {
        core["id"]: core
        for tile in chip.describe()["tiles"]
        for core in tile["cores"]
        if core["mapped_neurons"]
    }
    core_report = []
    for expected in expected_cores:
        core = described_cores[expected["core_id"]]
        assert core["mapped_neurons"] == expected["mapped_neurons"]
        assert core["memory_mode"] == "unified"
        assert core["memory_bits"] == 100000
        charge = core["memory_bits_used"] // core["mapped_neurons"]
        assert charge * core["mapped_neurons"] == core["memory_bits_used"]
        memory_capacity = core["memory_bits"] // charge
        count_capacity = core["max_neurons_supported"]
        if memory_capacity < count_capacity:
            binding_limit = "memory"
        elif count_capacity < memory_capacity:
            binding_limit = "count"
        else:
            binding_limit = "tie"
        row = dict(expected)
        row.update(
            {
                "core_name": core["name"],
                "memory_mode": core["memory_mode"],
                "memory_bits": core["memory_bits"],
                "memory_bits_used": core["memory_bits_used"],
                "bits_per_mapped_neuron": charge,
                "memory_capacity_neurons": memory_capacity,
                "count_capacity_neurons": count_capacity,
                "binding_limit": binding_limit,
                "mapped_soma_counts": core["mapped_soma_counts"],
            }
        )
        core_report.append(row)

    assert len(described_cores) == 12
    assert sum(row["mapped_neurons"] for row in core_report) == 896
    assert all(
        row["binding_limit"] == ("count" if row["layer"] == "input" else "memory")
        for row in core_report
    )
    report = {
        "status": "pass",
        "architecture": str(ARCH_PATH.relative_to(ROOT)),
        "network_shape_per_plugin": [140, 64, 20],
        "plugins": [plugin[0] for plugin in PLUGINS],
        "cores_used": len(described_cores),
        "total_neurons_mapped": 896,
        "cores": core_report,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
