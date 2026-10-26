#!/usr/bin/env python3
"""Reproducible memory-aware SANA-FE sweep for trained ICONS checkpoints.

The module intentionally keeps discovery/validation, architecture generation,
execution, and JSON emission as separate functions.  The small functions are
also the public test surface used by ``test_sweep.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


ROOT = Path(__file__).resolve().parents[2]
SWEEP_ROOT = ROOT / "icons" / "sweep"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_ARCHIVE = Path("<icons-archive>/runs")
DEFAULT_RESULTS = SWEEP_ROOT / "results"
P3_SOURCE = ROOT / "tests" / "unit" / "test_memory_aware_core.cpp"
N_INPUTS = 140
N_STEPS = 250
N_CLASSES = 20
COUNT_CAP = 1024
WEIGHT_BITS = 8
CORE_COUNT = 8
UNIFIED_MEMORY_KIB = 192

# P3's pinned widths are a compact persistent-storage model: 24 bits for each
# dynamic state, 12 bits for each per-neuron parameter (including folded BN
# bias), and one spike bit.  The finished sweep's arithmetic headline is
# intentionally wider (state=32, parameter=24), so the two notions must not be
# silently conflated.  With no --field-bits override we keep the reviewed P3
# constants and the old architecture byte-for-byte.  Once a field is
# overridden, its named arithmetic width also becomes its storage charge.
FIELD_LAYOUT = {
    "LIF": {
        "u": ("state", 24),
        "alpha": ("param", 12),
        "bias": ("param", 12),
    },
    "adLIF": {
        "u": ("state", 24),
        "w": ("state", 24),
        "alpha": ("param", 12),
        "beta": ("param", 12),
        "a": ("param", 12),
        "b": ("param", 12),
        "bias": ("param", 12),
    },
    "SiLIF": {
        "u": ("state", 24),
        "w": ("state", 24),
        "alpha": ("param", 12),
        "beta": ("param", 12),
        "a": ("param", 12),
        "b": ("param", 12),
        "bias": ("param", 12),
    },
    "CSiLIF": {
        "u_real": ("state", 24),
        "u_imag": ("state", 24),
        "alpha_real": ("param", 12),
        "alpha_imag": ("param", 12),
        "b": ("param", 12),
        "bias": ("param", 12),
    },
}
FIELD_FIXED_OVERHEAD = {kind: {"spike": 1} for kind in FIELD_LAYOUT}
DEFAULT_SCALES = {
    "access": 1.0,
    "update": 1.0,
    "synapse": 1.0,
    "network": 1.0,
}

TYPE_ORDER = ("LIF", "adLIF", "SiLIF", "CSiLIF")
WIDTHS = (512, 256, 128, 64)
SEEDS = (9, 15, 17)
STATE_BITS = (12, 16, 24, 32)
PARAM_BITS = (8, 24)

RUN_PATTERNS = {
    "CSiLIF": re.compile(r"^CSiLIF-N(512|256|128|64)-s(9|15|17)$"),
    "SiLIF": re.compile(r"^SiLIF-N(512|256|128|64)-s(9|15|17)$"),
    "adLIF": re.compile(r"^adLIF-N(512|256|128|64)-s(9|15|17)$"),
    "LIF": re.compile(
        r"^LIF-N(512|256|128|64)-s(9|15|17)-lr0\.01-d0\.25$"
    ),
}

CHECKPOINT_SIGNATURES = {
    "LIF": ({"alpha"}, {"beta", "dt", "alpha_img"}),
    "adLIF": ({"alpha", "beta", "a", "b"}, {"dt", "alpha_img"}),
    "SiLIF": ({"dt", "alpha", "beta", "a", "b"}, {"alpha_img"}),
    "CSiLIF": ({"log_log_alpha", "log_dt", "alpha_img", "b"}, {"beta"}),
}

PLUGIN_INFO = {
    "LIF": ("liblif_soma.so", "LIFSoma", "LIFGradedInput", "LIFSynapse"),
    "adLIF": ("libadlif_soma.so", "AdLIF", "GradedInput", "AdLIFSynapse"),
    "SiLIF": ("libsilif_soma.so", "SiLIF", "GradedInput", "CSiLIFSynapse"),
    "CSiLIF": (
        "libsilif_family.so",
        "CSiLIF",
        "GradedInput",
        "CSiLIFSynapse",
    ),
}


@dataclass(frozen=True)
class RunSpec:
    name: str
    model_type: str
    width: int
    seed: int
    tag: str
    directory: Path
    checkpoint: Path
    run_json: Path
    collapse_json: Path
    checkpoint_sha256: str
    training_test_acc: float
    collapsed: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_assignments(
    value: str | None,
    *,
    allowed: Iterable[str] | None = None,
    cast: Any = int,
    option: str,
) -> dict[str, Any]:
    """Parse ``name=value`` comma lists with strict duplicate/name checks."""
    if value is None or not value.strip():
        return {}
    allowed_set = set(allowed) if allowed is not None else None
    result: dict[str, Any] = {}
    for item in value.split(","):
        if "=" not in item:
            raise ValueError(f"{option}: expected name=value, got {item!r}")
        name, raw = (part.strip() for part in item.split("=", 1))
        if not name or name in result:
            raise ValueError(f"{option}: missing or duplicate name {name!r}")
        if allowed_set is not None and name not in allowed_set:
            raise ValueError(
                f"{option}: unknown name {name!r}; expected one of "
                f"{sorted(allowed_set)}"
            )
        try:
            parsed = cast(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{option}: invalid value {raw!r} for {name}") from error
        result[name] = parsed
    return result


def parse_scale_factors(value: str | None) -> dict[str, float]:
    result = dict(DEFAULT_SCALES)
    result.update(
        _parse_assignments(
            value, allowed=DEFAULT_SCALES, cast=float, option="--scale"
        )
    )
    for name, factor in result.items():
        if not math.isfinite(factor) or factor < 0.0:
            raise ValueError(f"--scale: {name} must be finite and non-negative")
    return result


def parse_field_bits(model_type: str, value: str | None) -> dict[str, int]:
    result = _parse_assignments(
        value, allowed=FIELD_LAYOUT[model_type], cast=int, option="--field-bits"
    )
    for name, bits in result.items():
        if not 2 <= bits <= 32:
            raise ValueError(f"--field-bits: {name} width must be in [2, 32]")
    return result


def field_precision(
    model_type: str,
    overrides: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Return P3 persistent field widths and their exact derived charge."""
    overrides = overrides or {}
    fields = {
        name: int(overrides.get(name, default))
        for name, (_kind, default) in FIELD_LAYOUT[model_type].items()
    }
    overhead = dict(FIELD_FIXED_OVERHEAD[model_type])
    return {
        "fields": fields,
        "fixed_overhead": overhead,
        "neuron_bits": sum(fields.values()) + sum(overhead.values()),
        "overrides": dict(overrides),
        "p3_storage_model": "24-bit state, 12-bit parameter, 1-bit spike",
    }


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        loaded = loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint is not a state dict: {path}")
    return loaded


def checkpoint_identity(path: Path) -> tuple[str, int]:
    """Infer neuron family and hidden width from checkpoint tensor structure."""
    state = _load_state(path)
    weight = state.get("snn.0.W.weight")
    second = state.get("snn.1.W.weight")
    if weight is None or second is None or weight.ndim != 2 or second.ndim != 2:
        raise ValueError(f"checkpoint lacks the two expected hidden weights: {path}")
    width = int(weight.shape[0])
    if tuple(weight.shape) != (width, N_INPUTS) or tuple(second.shape) != (
        width,
        width,
    ):
        raise ValueError(
            f"checkpoint hidden shape mismatch: first={tuple(weight.shape)}, "
            f"second={tuple(second.shape)}"
        )
    names = {
        key.removeprefix("snn.0.")
        for key in state
        if key.startswith("snn.0.") and "." not in key.removeprefix("snn.0.")
    }
    matches = []
    for model_type, (required, forbidden) in CHECKPOINT_SIGNATURES.items():
        if required <= names and not (forbidden & names):
            matches.append(model_type)
    if len(matches) != 1:
        raise ValueError(
            f"checkpoint neuron type is ambiguous ({matches}); keys={sorted(names)}"
        )
    return matches[0], width


def _expected_names() -> list[str]:
    names = []
    for model_type in ("CSiLIF", "SiLIF", "adLIF", "LIF"):
        for width in WIDTHS:
            for seed in SEEDS:
                suffix = "-lr0.01-d0.25" if model_type == "LIF" else ""
                names.append(f"{model_type}-N{width}-s{seed}{suffix}")
    return names


def discover_runs(archive: Path = DEFAULT_ARCHIVE) -> list[RunSpec]:
    """Discover exactly the requested 48 runs and validate all provenance."""
    archive = Path(archive)
    missing = [name for name in _expected_names() if not (archive / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)} required run(s): {', '.join(missing)}"
        )
    runs: list[RunSpec] = []
    for name in _expected_names():
        directory = archive / name
        matched_type = next(
            (kind for kind, pattern in RUN_PATTERNS.items() if pattern.fullmatch(name)),
            None,
        )
        if matched_type is None:
            raise ValueError(f"run name does not match an exact sweep pattern: {name}")
        run_path = directory / "run.json"
        collapse_path = directory / "collapse.json"
        checkpoint = directory / "checkpoints" / "best_model.pth"
        for required in (run_path, collapse_path, checkpoint):
            if not required.is_file():
                raise FileNotFoundError(f"required run artifact missing: {required}")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        collapse = json.loads(collapse_path.read_text(encoding="utf-8"))
        if run.get("status") != "ok":
            raise ValueError(f"{name}: run.json status is {run.get('status')!r}, not 'ok'")
        model_type = str(run.get("model"))
        width = int(run.get("nb_hiddens", -1))
        seed = int(run.get("seed", -1))
        name_match = RUN_PATTERNS[matched_type].fullmatch(name)
        assert name_match is not None
        name_width, name_seed = map(int, name_match.groups())
        if (model_type, width, seed) != (matched_type, name_width, name_seed):
            raise ValueError(
                f"{name}: directory says {(matched_type, name_width, name_seed)} "
                f"but run.json says {(model_type, width, seed)}"
            )
        checkpoint_type, checkpoint_width = checkpoint_identity(checkpoint)
        if (checkpoint_type, checkpoint_width) != (model_type, width):
            raise ValueError(
                f"{name}: checkpoint says {(checkpoint_type, checkpoint_width)} "
                f"but run.json says {(model_type, width)}"
            )
        actual_sha = sha256_file(checkpoint)
        recorded_sha = str(run.get("checkpoint_sha256", ""))
        if actual_sha != recorded_sha:
            raise ValueError(
                f"{name}: checkpoint sha256 mismatch: run.json={recorded_sha}, "
                f"actual={actual_sha}"
            )
        expected_tag = "-lr0.01-d0.25" if model_type == "LIF" else ""
        if str(run.get("tag", "")) != expected_tag:
            raise ValueError(
                f"{name}: tag mismatch: expected {expected_tag!r}, "
                f"got {run.get('tag', '')!r}"
            )
        runs.append(
            RunSpec(
                name=name,
                model_type=model_type,
                width=width,
                seed=seed,
                tag=expected_tag,
                directory=directory,
                checkpoint=checkpoint,
                run_json=run_path,
                collapse_json=collapse_path,
                checkpoint_sha256=actual_sha,
                training_test_acc=float(run["test_acc"]),
                collapsed=bool(collapse["collapsed"]),
            )
        )
    if len(runs) != 48:
        raise AssertionError(f"discovery returned {len(runs)} runs, expected 48")
    return runs


def _source_value(
    lines: list[str], pattern: str, cast: Any, description: str
) -> tuple[Any, int]:
    regex = re.compile(pattern)
    matches = []
    for index, line in enumerate(lines, start=1):
        match = regex.search(line)
        if match:
            matches.append((cast(match.group(1)), index))
    if len(matches) != 1:
        raise ValueError(
            f"expected one {description} definition, found {len(matches)}"
        )
    return matches[0]


def read_p3_constants(
    source: Path = P3_SOURCE,
    *,
    memory_mode: str = "unified",
    split_calibration: int | None = None,
    field_bits: dict[str, int] | None = None,
    model_type: str | None = None,
    core_memory_bits: int | None = None,
    split_budget_bits: int | None = None,
    scales: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Read P3 widths/budget/energy from their authoritative C++ test source."""
    if memory_mode not in {"unified", "split"}:
        raise ValueError(f"unsupported memory mode: {memory_mode!r}")
    if memory_mode == "split" and split_calibration is None and split_budget_bits is None:
        raise ValueError("--split-calibration is required with --memory-mode split")
    if field_bits and model_type is None:
        raise ValueError("model_type is required with field_bits")
    source = Path(source)
    lines = source.read_text(encoding="utf-8").splitlines()
    widths: dict[str, int] = {}
    width_lines: dict[str, int] = {}
    source_names = {"CSiLIF": "C-SiLIF"}
    for kind in TYPE_ORDER:
        source_name = source_names.get(kind, kind)
        value, line = _source_value(
            lines,
            rf'\{{"{re.escape(source_name)}",\s*(\d+)\}}',
            int,
            f"{kind} neuron width",
        )
        widths[kind] = value
        width_lines[kind] = line
    kib, unified_budget_line = _source_value(
        lines,
        r"(\d+)UL\s*\*\s*1024UL\s*\*\s*8UL",
        int,
        "unified KiB budget",
    )
    calibration_text, calibration_line = _source_value(
        lines,
        r"for\s*\(const int calibration\s*:\s*\{([^}]+)\}\)",
        str,
        "split calibration set",
    )
    split_calibrations = tuple(
        int(value.strip()) for value in calibration_text.split(",")
    )
    split_multiplier, split_budget_line = _source_value(
        lines,
        r"static_cast<size_t>\(calibration\)\s*\*\s*(\d+)UL",
        int,
        "split budget multiplier",
    )
    if split_calibration is not None and split_calibration not in split_calibrations:
        raise ValueError(
            f"split calibration {split_calibration} is not defined by {source}; "
            f"available values are {split_calibrations}"
        )
    if memory_mode == "split":
        if split_budget_bits is not None:
            memory_bits = int(split_budget_bits)
            memory_provenance = {
                "source": "--split-budget-bits",
                "default_file": str(source.resolve()),
                "default_line": split_budget_line,
            }
        else:
            assert split_calibration is not None
            memory_bits = split_calibration * split_multiplier
            memory_provenance = {
                "file": str(source.resolve()),
                "line": split_budget_line,
                "calibration_line": calibration_line,
                "derivation": f"{split_calibration} * {split_multiplier}",
            }
    else:
        if core_memory_bits is not None:
            memory_bits = int(core_memory_bits)
            memory_provenance = {
                "source": "--core-memory-bits",
                "default_file": str(source.resolve()),
                "default_line": unified_budget_line,
            }
        else:
            memory_bits = kib * 1024 * 8
            memory_provenance = {
                "file": str(source.resolve()), "line": unified_budget_line
            }
    access, access_line = _source_value(
        lines, r"stock_access\s*=\s*([0-9.eE+-]+)", float, "stock access energy"
    )
    update, update_line = _source_value(
        lines, r"stock_update\s*=\s*([0-9.eE+-]+)", float, "stock update energy"
    )
    update_ops = 1
    update_ops_line = next(
        index
        for index, line in enumerate(lines, start=1)
        if '{"n_update_ops", int_attribute(1)}' in line
    )
    precision_by_type = {
        kind: field_precision(kind, field_bits if kind == model_type else None)
        for kind in TYPE_ORDER
    }
    if field_bits:
        assert model_type is not None
        widths[model_type] = precision_by_type[model_type]["neuron_bits"]
    factors = dict(DEFAULT_SCALES)
    if scales:
        factors.update(scales)
    return {
        "source": str(source.resolve()),
        "neuron_bits": widths,
        "memory_mode": memory_mode,
        "split_calibration": split_calibration,
        "split_calibrations": split_calibrations,
        "memory_bits": memory_bits,
        "weight_bits": WEIGHT_BITS,
        "count_cap": COUNT_CAP,
        "field_precision": precision_by_type,
        "energy_access_per_bit": {
            kind: (access / int(_source_value(
                lines,
                rf'\{{"{re.escape(source_names.get(kind, kind))}",\s*(\d+)\}}',
                int,
                f"{kind} neuron width",
            )[0])) * factors["access"]
            for kind in TYPE_ORDER
        },
        "energy_update_per_op": update * factors["update"],
        "scale_factors": factors,
        "n_update_ops": update_ops,
        "provenance": {
            "neuron_bits": {
                kind: {"file": str(source.resolve()), "line": width_lines[kind]}
                for kind in TYPE_ORDER
            },
            "memory_bits": memory_provenance,
            "energy_access_per_bit": {
                "file": str(source.resolve()),
                "line": access_line,
                "derivation": "stock_access / neuron_bits",
            },
            "energy_update_per_op": {
                "file": str(source.resolve()),
                "line": update_line,
            },
            "n_update_ops": {
                "file": str(source.resolve()),
                "line": update_ops_line,
            },
            "weight_bits": {
                "file": str(source.resolve()),
                "line": unified_budget_line + 1,
                "note": "mapped_capacity call immediately following budget",
            },
        },
    }


def _cost_provenance(constants: dict[str, Any], model_type: str) -> dict[str, Any]:
    exporter = ROOT / (
        "icons/export_snn.py"
        if model_type == "CSiLIF"
        else f"icons/{model_type.lower()}/export_snn.py"
    )
    # All four exporters intentionally carry the same Loihi costs.  Record the
    # exact defining lines instead of relying on comments or a copied table.
    wanted = {
        "latency_sync": "latency_sync:",
        "energy_north_hop": "energy_north_hop:",
        "latency_north_hop": "latency_north_hop:",
        "energy_east_hop": "energy_east_hop:",
        "latency_east_hop": "latency_east_hop:",
        "energy_south_hop": "energy_south_hop:",
        "latency_south_hop": "latency_south_hop:",
        "energy_west_hop": "energy_west_hop:",
        "latency_west_hop": "latency_west_hop:",
        "energy_message_in": "energy_message_in:",
        "latency_message_in": "latency_message_in:",
        "energy_access_neuron": "energy_access_neuron: 51.2e-12",
        "latency_access_neuron": "latency_access_neuron: 6.0e-9",
        "energy_update_neuron": "energy_update_neuron: 21.6e-12",
        "latency_update_neuron": "latency_update_neuron: 3.7e-9",
        "energy_spike_out": "energy_spike_out: 69.3e-12",
        "latency_spike_out": "latency_spike_out: 30.0e-9",
        "energy_process_spike": "energy_process_spike: 35.5e-12",
        "latency_process_spike": "latency_process_spike: 3.8e-9",
        "energy_message_out": "energy_message_out:",
        "latency_message_out": "latency_message_out:",
    }
    lines = exporter.read_text(encoding="utf-8").splitlines()
    result = {}
    for key, needle in wanted.items():
        matches = [(i, line.strip()) for i, line in enumerate(lines, 1) if needle in line]
        if not matches:
            raise ValueError(f"{exporter}: cannot locate cost constant {key}")
        line_number, rendered = matches[0]
        value = rendered.split(":", 1)[1].strip().rstrip('"')
        result[key] = {
            "value": value,
            "file": str(exporter.resolve()),
            "line": line_number,
        }
    result.update(
        {
            "memory_mode": {
                "value": constants["memory_mode"],
                **constants["provenance"]["memory_bits"],
            },
            "memory_bits": {
                "value": constants["memory_bits"],
                **constants["provenance"]["memory_bits"],
            },
            "neuron_bits": {
                "value": constants["neuron_bits"][model_type],
                **constants["provenance"]["neuron_bits"][model_type],
            },
            "field_precision": constants["field_precision"][model_type],
            "weight_bits": {
                "value": constants["weight_bits"],
                **constants["provenance"]["weight_bits"],
            },
            "count_cap": {"value": constants["count_cap"], "source": "SPEC-SWEEP"},
            "energy_access_per_bit": {
                "value": constants["energy_access_per_bit"][model_type],
                **constants["provenance"]["energy_access_per_bit"],
            },
            "energy_update_per_op": {
                "value": constants["energy_update_per_op"],
                **constants["provenance"]["energy_update_per_op"],
            },
            "n_update_ops": {
                "value": constants["n_update_ops"],
                **constants["provenance"]["n_update_ops"],
            },
            "scale_factors": dict(constants["scale_factors"]),
        }
    )
    for key in (
        "energy_north_hop", "energy_east_hop", "energy_south_hop",
        "energy_west_hop", "energy_message_in", "energy_message_out",
    ):
        result[key]["scaled_value"] = (
            float(result[key]["value"]) * constants["scale_factors"]["network"]
        )
    result["energy_process_spike"]["scaled_value"] = (
        float(result["energy_process_spike"]["value"])
        * constants["scale_factors"]["synapse"]
    )
    return result


def _format_attributes(model_type: str, precision: dict[str, Any]) -> str:
    mapping = {
        "LIF": ("state_int_bits", "alpha_int_bits", "bias_int_bits"),
        "CSiLIF": (
            "state_int_bits",
            "alpha_int_bits",
            "gain_int_bits",
            "bias_int_bits",
        ),
        "SiLIF": (
            "state_int_bits",
            "decay_int_bits",
            "a_int_bits",
            "b_int_bits",
            "bias_int_bits",
            "drive_int_bits",
        ),
        "adLIF": (
            "state_int_bits",
            "drive_int_bits",
            "decay_int_bits",
            "coupling_int_bits",
            "gain_int_bits",
            "bias_int_bits",
        ),
    }
    rows = []
    for key in mapping[model_type]:
        rows.append(f"                {key}: {int(precision[key])}")
    for key, bits in precision.get("field_bits_overrides", {}).items():
        rows.append(f"                {key}_bits: {int(bits)}")
    return "\n".join(rows)


def write_architecture(
    path: Path,
    model_type: str,
    precision: dict[str, Any],
    *,
    p3_source: Path = P3_SOURCE,
    core_count: int = CORE_COUNT,
    memory_mode: str = "unified",
    split_calibration: int | None = None,
    field_bits: dict[str, int] | None = None,
    scales: dict[str, float] | None = None,
    core_memory_bits: int | None = None,
    split_budget_bits: int | None = None,
) -> dict[str, Any]:
    """Write the common memory-aware architecture and return its constants."""
    constants = read_p3_constants(
        p3_source,
        memory_mode=memory_mode,
        split_calibration=split_calibration,
        field_bits=field_bits,
        model_type=model_type,
        core_memory_bits=core_memory_bits,
        split_budget_bits=split_budget_bits,
        scales=scales,
    )
    plugin_file, soma_model, input_model, synapse_model = PLUGIN_INFO[model_type]
    plugin = (ROOT / "build" / "plugins" / plugin_file).resolve()
    if not plugin.is_file():
        raise FileNotFoundError(f"required built plug-in missing: {plugin}")
    neuron_bits = constants["neuron_bits"][model_type]
    access_per_bit = constants["energy_access_per_bit"][model_type]
    update_per_op = constants["energy_update_per_op"]
    factors = constants["scale_factors"]
    def scaled_text(value: str, factor: float) -> str:
        return value if factor == 1.0 else f"{float(value) * factor:.17g}"
    north_energy = scaled_text("4.2e-12", factors["network"])
    east_energy = scaled_text("3.0e-12", factors["network"])
    message_in_energy = scaled_text("0.0e-12", factors["network"])
    message_out_energy = scaled_text("111.0e-12", factors["network"])
    synapse_energy = scaled_text("35.5e-12", factors["synapse"])
    format_rows = _format_attributes(model_type, precision)
    text = f"""# Generated by icons/sweep/run_sweep.py; do not hand-edit.
architecture:
  name: icons_sweep_{model_type.lower()}
  attributes:
    topology: mesh
    width: 1
    height: 1
    link_buffer_size: 16
    sync_model: table
    latency_sync: {{1: 0.6e-6, 2: 1.0e-6, 4: 1.4e-6, 29: 1.8e-6}}
  tile:
    - name: sweep_tile[0]
      attributes:
        energy_north_hop: {north_energy}
        latency_north_hop: 6.5e-9
        energy_east_hop: {east_energy}
        latency_east_hop: 4.1e-9
        energy_south_hop: {north_energy}
        latency_south_hop: 6.5e-9
        energy_west_hop: {east_energy}
        latency_west_hop: 4.1e-9
      core:
        - name: sweep_core[0..{core_count - 1}]
          attributes:
            buffer_position: soma
            buffer_inside_unit: false
            max_neurons_supported: {COUNT_CAP}
            memory_bits: {constants['memory_bits']}
            memory_mode: {constants['memory_mode']}
          axon_in:
            - name: loihi_in
              attributes:
                energy_message_in: {message_in_energy}
                latency_message_in: 16.0e-9
          soma:
            - name: sweep_soma
              attributes:
                plugin: {plugin}
                model: {soma_model}
                arithmetic: fixed
                state_bits: {int(precision['state_bits'])}
                param_bits: {int(precision['param_bits'])}
{format_rows}
                force_update: true
                neuron_bits: {neuron_bits}
                n_update_ops: {constants['n_update_ops']}
                energy_access_per_bit: {access_per_bit:.17g}
                energy_update_per_op: {update_per_op:.17g}
                energy_access_neuron: 51.2e-12
                latency_access_neuron: 6.0e-9
                energy_update_neuron: 21.6e-12
                latency_update_neuron: 3.7e-9
                energy_spike_out: 69.3e-12
                latency_spike_out: 30.0e-9
            - name: sweep_input
              attributes:
                plugin: {plugin}
                model: {input_model}
                neuron_bits: 1
                energy_access_neuron: 0.0
                latency_access_neuron: 0.0
                energy_update_neuron: 0.0
                latency_update_neuron: 0.0
                energy_spike_out: 0.0
                latency_spike_out: 0.0
          dendrite:
            - name: sweep_dendrite
              attributes:
                model: accumulator
                energy_update: 0.0
                latency_update: 0.0
          synapse:
            - name: sweep_graded_synapse
              attributes:
                plugin: {plugin}
                model: {synapse_model}
                graded: true
                weight_bits: {WEIGHT_BITS}
                energy_process_spike: {synapse_energy}
                latency_process_spike: 3.8e-9
            - name: sweep_synapse
              attributes:
                plugin: {plugin}
                model: {synapse_model}
                graded: false
                weight_bits: {WEIGHT_BITS}
                energy_process_spike: {synapse_energy}
                latency_process_spike: 3.8e-9
          axon_out:
            - name: loihi_out
              attributes:
                energy_message_out: {message_out_energy}
                latency_message_out: 5.1e-9
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return constants


def select_stratified_ids(labels: Iterable[int], per_class: int, seed: int) -> list[int]:
    """Choose a reproducible equal-size sample from every SHD class."""
    import random

    buckets: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        buckets[int(label)].append(index)
    if sorted(buckets) != list(range(N_CLASSES)):
        raise ValueError(f"expected labels 0..{N_CLASSES - 1}, got {sorted(buckets)}")
    rng = random.Random(seed)
    chosen = []
    for label in range(N_CLASSES):
        if len(buckets[label]) < per_class:
            raise ValueError(
                f"class {label} has only {len(buckets[label])} samples, "
                f"cannot select {per_class}"
            )
        chosen.extend(rng.sample(buckets[label], per_class))
    return sorted(chosen)


def write_sample_ids(
    path: Path,
    labels: Iterable[int],
    per_class: int,
    seed: int,
    decision: dict[str, Any],
) -> dict[str, Any]:
    ids = select_stratified_ids(labels, per_class, seed)
    payload = {
        "id": f"shd-test-stratified-{per_class}-per-class-seed-{seed}",
        "seed": seed,
        "per_class": per_class,
        "count": len(ids),
        "sample_ids": ids,
        "decision": decision,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _import_reference(model_type: str, width: int):
    module_name = {
        "CSiLIF": "icons.reference",
        "LIF": "icons.lif.reference",
        "SiLIF": "icons.silif.reference",
        "adLIF": "icons.adlif.reference",
    }[model_type]
    reference_dir = (
        ROOT / "icons"
        if model_type == "CSiLIF"
        else ROOT / "icons" / model_type.lower()
    )
    previous_spike_metrics = sys.modules.pop("spike_metrics", None)
    sys.path.insert(0, str(reference_dir))
    try:
        module = importlib.import_module(module_name)
    finally:
        sys.path.remove(str(reference_dir))
        sys.modules.pop("spike_metrics", None)
        if previous_spike_metrics is not None:
            sys.modules["spike_metrics"] = previous_spike_metrics
    module.N_HIDDEN = width
    return module


def _make_model(run: RunSpec):
    module = _import_reference(run.model_type, run.width)
    if run.model_type == "CSiLIF":
        model = module.CSiLIFReference(run.checkpoint)
    elif run.model_type == "LIF":
        model = module.LIFReference(run.checkpoint, run.seed)
    elif run.model_type == "SiLIF":
        model = module.SiLIFReference(run.checkpoint, run.seed)
    else:
        model = module.AdLIFReference(run.checkpoint, checkpoint_stability=False)
    return module, model


def _integer_bits(max_abs: float) -> int:
    return 0 if max_abs == 0 else max(0, math.ceil(math.log2(max_abs)) + 1)


def _csilif_precision(module, model, state_bits: int, param_bits: int, dataset):
    # C-SiLIF's trained gate uses the established Q8/Q0/Q1/Q2 allocation.  It
    # predates the named autorange helper used by the three later plug-ins.
    required = {
        "state_int_bits": module.DEFAULT_STATE_INT_BITS,
        "alpha_int_bits": module.DEFAULT_ALPHA_INT_BITS,
        "gain_int_bits": module.DEFAULT_GAIN_INT_BITS,
        "bias_int_bits": module.DEFAULT_BIAS_INT_BITS,
    }
    for name, bits in required.items():
        width = state_bits if name == "state_int_bits" else param_bits
        if bits >= width:
            raise ValueError(f"unrepresentable: {name}={bits} needs width > {bits}")
    return {
        "state_bits": state_bits,
        "param_bits": param_bits,
        **required,
        "selection": "C-SiLIF trained-gate allocation",
    }


def _adlif_gate_autorange(module, model, run: RunSpec) -> tuple[dict[str, int], dict[str, Any]]:
    """Reproduce DIVERGENCE.md's full-test-census autorange contract."""
    existing = ROOT / "icons" / "adlif" / "results" / (
        f"divergence_n{run.width}_s{run.seed}.json"
    )
    cache = SWEEP_ROOT / "adlif_autorange" / f"{run.name}.json"
    for candidate in (existing, cache):
        if not candidate.is_file():
            continue
        report = json.loads(candidate.read_text(encoding="utf-8"))
        if report.get("checkpoint_sha256") != run.checkpoint_sha256:
            continue
        auto = report.get("auto_range")
        if not isinstance(auto, dict):
            continue
        return dict(auto["integer_magnitude_bits"]), {
            **auto,
            "source_report": str(candidate),
            "strategy": "DIVERGENCE full-test 1e6 census",
        }

    bound = float(module.CHECKPOINT_STATE_MAGNITUDE_BOUND)
    test = module.SHDDataset(module.SHD_TEST)
    divergent = [torch.zeros(run.width, dtype=torch.bool) for _ in range(2)]
    with torch.inference_mode():
        for start in range(0, len(test), 64):
            stop = min(start + 64, len(test))
            current, _ = test.batch(range(start, stop))
            current = current.to(torch.float64)
            for layer_index, layer in enumerate(model.hidden):
                folded = layer["folded"]
                affine = torch.nn.functional.linear(current, folded.weight, folded.bias)
                u = torch.zeros((current.shape[0], run.width), dtype=torch.float64)
                w = torch.zeros_like(u)
                spike = torch.zeros_like(u)
                maximum = torch.zeros(run.width, dtype=torch.float64)
                spikes = []
                for timestep in range(current.shape[1]):
                    reset = spike
                    w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
                    u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                        affine[:, timestep, :] - w
                    )
                    maximum = torch.maximum(
                        maximum,
                        torch.maximum(torch.abs(u).amax(0), torch.abs(w).amax(0)),
                    )
                    spike = (u > 1.0).to(torch.float64)
                    spikes.append(spike)
                divergent[layer_index] |= maximum > bound
                current = torch.stack(spikes, dim=1)

    train = module.SHDDataset(module.SHD_TRAIN)
    current, _ = train.batch(range(64))
    current = current.to(torch.float64)
    maxima = {
        "state": 0.0, "input_drive": 0.0, "decay_params": 0.0,
        "coupling_params": 0.0, "gain_params": 0.0, "bias": 0.0,
    }
    layer_reports = []
    with torch.inference_mode():
        for layer_index, layer in enumerate(model.hidden):
            folded = layer["folded"]
            summed = torch.nn.functional.linear(current, folded.weight)
            drive = summed + folded.bias
            u = torch.zeros((current.shape[0], run.width), dtype=torch.float64)
            w = torch.zeros_like(u)
            spike = torch.zeros_like(u)
            maximum = torch.zeros(run.width, dtype=torch.float64)
            spikes = []
            for timestep in range(current.shape[1]):
                reset = spike
                w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
                u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                    drive[:, timestep, :] - w
                )
                maximum = torch.maximum(
                    maximum,
                    torch.maximum(torch.abs(u).amax(0), torch.abs(w).amax(0)),
                )
                spike = (u > 1.0).to(torch.float64)
                spikes.append(spike)
            calibration_divergent = maximum > bound
            excluded = divergent[layer_index] | calibration_divergent
            included = ~excluded
            if not bool(included.any()):
                raise ValueError(f"all adLIF layer {layer_index} neurons diverge")
            maxima["state"] = max(maxima["state"], float(maximum[included].max()))
            maxima["input_drive"] = max(
                maxima["input_drive"], float(torch.abs(summed).max()),
                float(torch.abs(drive).max()),
            )
            maxima["decay_params"] = max(
                maxima["decay_params"], float(torch.abs(layer["alpha"]).max()),
                float(torch.abs(layer["beta"]).max()),
            )
            maxima["coupling_params"] = max(
                maxima["coupling_params"], float(torch.abs(layer["a"]).max())
            )
            maxima["gain_params"] = max(
                maxima["gain_params"], float(torch.abs(layer["b"]).max())
            )
            maxima["bias"] = max(maxima["bias"], float(torch.abs(folded.bias).max()))
            layer_reports.append(
                {
                    "layer": layer_index,
                    "full_test_divergent_excluded": int(divergent[layer_index].sum()),
                    "additional_calibration_divergent_excluded": int(
                        (calibration_divergent & ~divergent[layer_index]).sum()
                    ),
                    "included_non_divergent_neurons": int(included.sum()),
                }
            )
            current = torch.stack(spikes, dim=1)
    bits = {name: _integer_bits(value) for name, value in maxima.items()}
    auto = {
        "strategy": "DIVERGENCE full-test 1e6 census",
        "bound": bound,
        "calibration_samples": 64,
        "measured_max_abs": maxima,
        "integer_magnitude_bits": bits,
        "layers": layer_reports,
    }
    payload = {
        "checkpoint": str(run.checkpoint),
        "checkpoint_sha256": run.checkpoint_sha256,
        "auto_range": auto,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(cache)
    auto["source_report"] = str(cache)
    return bits, auto


def _precision_config(
    module, model, model_type: str, state_bits: int, param_bits: int,
    dataset, run: RunSpec,
):
    if model_type == "LIF":
        config, selection = model.auto_fixed_point_config(
            module.SHDDataset(module.SHD_TRAIN),
            state_bits=state_bits,
            param_bits=param_bits,
            calibration_samples=64,
            calibration_batch_size=16,
        )
        result = config.as_dict()
        result.update(
            state_int_bits=config.state_int_bits,
            alpha_int_bits=config.alpha_int_bits,
            bias_int_bits=config.bias_int_bits,
            selection=selection,
        )
        return result
    if model_type == "SiLIF":
        config, selection = model.autorange(
            samples=64, batch_size=16, state_bits=state_bits, param_bits=param_bits
        )
        result = config.as_dict()
        for key in (
            "state_int_bits", "decay_int_bits", "a_int_bits", "b_int_bits",
            "bias_int_bits", "drive_int_bits",
        ):
            result[key] = getattr(config, key)
        result["selection"] = selection
        return result
    if model_type == "CSiLIF":
        return _csilif_precision(module, model, state_bits, param_bits, dataset)

    required, selection = _adlif_gate_autorange(module, model, run)
    parameter_fields = ("decay_params", "coupling_params", "gain_params", "bias")
    for name in parameter_fields:
        if required[name] >= param_bits:
            raise ValueError(
                f"unrepresentable: adLIF {name} needs sign + {required[name]} bits "
                f"at param width {param_bits}"
            )
    state_truncated = required["state"] >= state_bits
    return {
        "state_bits": state_bits,
        "param_bits": param_bits,
        "state_int_bits": min(required["state"], state_bits - 1),
        "drive_int_bits": min(required["input_drive"], state_bits - 1),
        "decay_int_bits": required["decay_params"],
        "coupling_int_bits": required["coupling_params"],
        "gain_int_bits": required["gain_params"],
        "bias_int_bits": required["bias"],
        "overflow": "saturate",
        "auto_range_truncation": {
            "state": state_truncated,
            "input_drive": required["input_drive"] >= state_bits,
        },
        "selection": selection,
    }


def _fixed_config(module, model_type: str, precision: dict[str, Any]):
    kwargs = {"state_bits": precision["state_bits"], "param_bits": precision["param_bits"]}
    fields = {
        "LIF": ("state_int_bits", "alpha_int_bits", "bias_int_bits"),
        "CSiLIF": ("state_int_bits", "alpha_int_bits", "gain_int_bits", "bias_int_bits"),
        "SiLIF": (
            "state_int_bits", "decay_int_bits", "a_int_bits", "b_int_bits",
            "bias_int_bits", "drive_int_bits",
        ),
        "adLIF": (
            "state_int_bits", "drive_int_bits", "decay_int_bits",
            "coupling_int_bits", "gain_int_bits", "bias_int_bits",
        ),
    }[model_type]
    kwargs.update({key: precision[key] for key in fields})
    kwargs.update({
        f"{key}_bits": value
        for key, value in precision.get("field_bits_overrides", {}).items()
    })
    return module.FixedPointConfig(**kwargs)


def _precise(values: torch.Tensor) -> list[str]:
    return [format(float(value), ".17g") for value in values.detach().reshape(-1)]


def _map_layer(
    group, cores, start_core: int, capacity: int, layer: str,
    core_layers: dict[int, str],
) -> int:
    core_index = start_core
    count = 0
    for neuron in group:
        if count == capacity:
            core_index += 1
            count = 0
        neuron.map_to_core(cores[core_index])
        core_layers[core_index] = layer
        count += 1
    return core_index + 1


def _layer_capacity(constants: dict[str, Any], neuron_bits: int, fan_in: int) -> int:
    charge = neuron_bits
    if constants["memory_mode"] == "unified":
        charge += fan_in * constants["weight_bits"]
    return min(constants["count_cap"], constants["memory_bits"] // charge)


def build_network(sanafe, arch, model, model_type: str, width: int, sample: torch.Tensor, constants):
    net = sanafe.Network()
    inputs = net.create_neuron_group(
        "0_input", N_INPUTS,
        default_synapse_hw_name="sweep_graded_synapse",
        default_dendrite_hw_name="sweep_dendrite", soma_hw_name="sweep_input",
    )
    hidden0 = net.create_neuron_group(
        "1_hidden0", width, default_synapse_hw_name="sweep_graded_synapse",
        default_dendrite_hw_name="sweep_dendrite", log_spikes=True,
        soma_hw_name="sweep_soma",
    )
    hidden1 = net.create_neuron_group(
        "2_hidden1", width, default_synapse_hw_name="sweep_synapse",
        default_dendrite_hw_name="sweep_dendrite", log_spikes=True,
        soma_hw_name="sweep_soma",
    )
    cores = arch.cores()
    core_layers: dict[int, str] = {}
    next_core = _map_layer(inputs, cores, 0, COUNT_CAP, "input", core_layers)
    neuron_bits = constants["neuron_bits"][model_type]
    cap0 = _layer_capacity(constants, neuron_bits, N_INPUTS)
    next_core = _map_layer(hidden0, cores, next_core, cap0, "hidden0", core_layers)
    cap1 = _layer_capacity(constants, neuron_bits, width)
    _map_layer(hidden1, cores, next_core, cap1, "hidden1", core_layers)
    for index, neuron in enumerate(inputs):
        neuron.set_attributes(
            dendrite_attributes={
                "source_id": neuron.get_id(),
                "values": sample[:, index].to(torch.int64).tolist(),
            }
        )
    for layer_index, group in enumerate((hidden0, hidden1)):
        layer = model.hidden[layer_index]
        folded = layer["folded"]
        for index, neuron in enumerate(group):
            if model_type == "CSiLIF":
                attrs = {
                    "alpha_real": format(float(layer["alpha_real"][index]), ".17g"),
                    "alpha_imag": format(float(layer["alpha_imag"][index]), ".17g"),
                    "b": format(float(layer["b"][index]), ".17g"),
                }
            elif model_type == "LIF":
                attrs = {"alpha": format(float(layer["alpha"][index]), ".17g")}
            else:
                attrs = {
                    key: format(float(layer[key][index]), ".17g")
                    for key in ("alpha", "beta", "a", "b")
                }
            attrs.update(
                bias=format(float(folded.bias[index]), ".17g"),
                start_delay=layer_index + 1,
            )
            neuron.set_attributes(dendrite_attributes=attrs)
    inputs.connect_neurons_dense(hidden0, {"w": _precise(model.hidden[0]["folded"].weight.T)})
    hidden0.connect_neurons_dense(hidden1, {"w": _precise(model.hidden[1]["folded"].weight.T)})
    return net, core_layers


def set_input_sample(chip, sample: torch.Tensor) -> None:
    for index, neuron in enumerate(chip.mapped_neuron_groups["0_input"]):
        neuron.set_attributes(
            dendrite_attributes={"values": sample[:, index].to(torch.int64).tolist()}
        )


def simulator_spikes(trace, width: int) -> list[torch.Tensor]:
    layers = [torch.zeros((N_STEPS, width), dtype=torch.float64) for _ in range(2)]
    for step, addresses in enumerate(trace):
        for address in addresses:
            if address.group_name == "1_hidden0" and 1 <= step <= N_STEPS:
                layers[0][step - 1, int(address.neuron_offset)] = 1.0
            elif address.group_name == "2_hidden1" and 2 <= step <= N_STEPS + 1:
                layers[1][step - 2, int(address.neuron_offset)] = 1.0
    return layers


def _counts(expected: torch.Tensor, observed: torch.Tensor) -> dict[str, int]:
    expected = expected.to(torch.bool)
    observed = observed.to(torch.bool)
    return {
        "true_positive": int((expected & observed).sum()),
        "false_positive": int((~expected & observed).sum()),
        "false_negative": int((expected & ~observed).sum()),
        "true_negative": int((~expected & ~observed).sum()),
    }


def _add_counts(target: dict[str, int], source: dict[str, int]) -> None:
    for key, value in source.items():
        target[key] += value


def _metrics(counts: dict[str, int]) -> dict[str, Any]:
    tp, fp, fn, tn = (counts[key] for key in (
        "true_positive", "false_positive", "false_negative", "true_negative"
    ))
    total = tp + fp + fn + tn
    union = tp + fp + fn
    return {
        **counts,
        "matches": tp + tn,
        "total": total,
        "agreement": (tp + tn) / total if total else 1.0,
        "jaccard": tp / union if union else 1.0,
    }


def _reference_forward(model, module, model_type: str, x: torch.Tensor, precision, stats):
    config = _fixed_config(module, model_type, precision)
    if model_type == "CSiLIF":
        fixed = model.forward(
            x, init="zero", arithmetic="fixed", sequential=True, fixed_stats=stats,
            state_bits=config.state_bits, param_bits=config.param_bits,
            state_int_bits=config.state_int_bits, alpha_int_bits=config.alpha_int_bits,
            gain_int_bits=config.gain_int_bits, bias_int_bits=config.bias_int_bits,
        )
        double = model.forward(x, init="zero", arithmetic="double", sequential=True)
    elif model_type == "LIF":
        fixed = model.forward(x, arithmetic="fixed", fixed_config=config, fixed_stats=stats, sequential=True)
        double = model.forward(x, arithmetic="double", sequential=True)
    elif model_type == "SiLIF":
        fixed = model.forward(x, arithmetic="fixed", config=config, fixed_stats=stats, sequential=True)
        double = model.forward(x, arithmetic="double", sequential=True)
    else:
        fixed = model.forward(x, arithmetic="fixed", config=config, fixed_stats=stats, sequential=True)
        double = _adlif_double_unchecked(model, x)
    return fixed, double


def _adlif_double_unchecked(model, x: torch.Tensor):
    current = x.to(torch.float64)
    hidden = []
    for layer in model.hidden:
        folded = layer["folded"]
        affine = torch.nn.functional.linear(current, folded.weight, folded.bias)
        u = torch.zeros((current.shape[0], folded.weight.shape[0]), dtype=torch.float64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        spikes = []
        for timestep in range(current.shape[1]):
            reset = spike
            w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
            u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                affine[:, timestep, :] - w
            )
            spike = (u > 1.0).to(torch.float64)
            spikes.append(spike)
        current = torch.stack(spikes, dim=1)
        hidden.append(current)
    return model.apply_readout(current), hidden


def _mapping_report(
    description: dict[str, Any], core_layers: dict[int, str]
) -> dict[str, Any]:
    cores = []
    per_layer: dict[str, int] = defaultdict(int)
    for tile in description["tiles"]:
        for core in tile["cores"]:
            mapped = int(core["mapped_neurons"])
            if not mapped:
                continue
            counts = dict(core["mapped_soma_counts"])
            layer = core_layers[int(core["id"])]
            charge = int(core["memory_bits_used"]) // mapped
            memory_capacity = int(core["memory_bits"]) // charge
            count_capacity = int(core["max_neurons_supported"])
            # At equality memory is still a binding constraint: one more
            # neuron would exceed both limits.  This matters for the P3
            # split-49 LIF calibration, which exactly fills both at 1,024.
            if memory_capacity <= count_capacity:
                binding = "memory"
            else:
                binding = "count"
            row = {
                "id": int(core["id"]),
                "name": core["name"],
                "layer": layer,
                "mapped_neurons": mapped,
                "memory_bits": int(core["memory_bits"]),
                "memory_bits_used": int(core["memory_bits_used"]),
                "max_neurons_supported": count_capacity,
                "mapped_soma_counts": counts,
                "binding_limit": binding,
            }
            cores.append(row)
            per_layer[layer] += 1
    return {"total": len(cores), "per_layer": dict(per_layer), "cores": cores}


def _git_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _base_output(
    run: RunSpec,
    precision: dict[str, Any],
    sample_set: dict[str, Any],
    command: str,
    *,
    memory_mode: str = "unified",
    memory_bits: int | None = None,
    split_calibration: int | None = None,
    field_bits: dict[str, int] | None = None,
    scales: dict[str, float] | None = None,
):
    return {
        "schema_version": 1,
        "run_name": run.name,
        "type": run.model_type,
        "width": run.width,
        "seed": run.seed,
        "tag": run.tag,
        "collapsed": run.collapsed,
        "checkpoint": {
            "path": str(run.checkpoint),
            "sha256": run.checkpoint_sha256,
            "run_json": str(run.run_json),
        },
        "training_test_acc": run.training_test_acc,
        "precision": precision,
        "memory_mode": memory_mode,
        "memory_bits": memory_bits,
        "split_calibration": split_calibration,
        "field_bits": dict(field_bits or {}),
        "scale_factors": dict(scales or DEFAULT_SCALES),
        "sample_set": {
            "id": sample_set["id"],
            "count": len(sample_set["sample_ids"]),
            "sample_ids": sample_set["sample_ids"],
        },
        "git_sha": _git_sha(),
        "command": command,
    }


def failed_output(
    path: Path,
    run: RunSpec,
    error: BaseException,
    *,
    precision: dict[str, Any] | None = None,
    sample_set: dict[str, Any] | None = None,
    command: str = "",
    status: str = "failed",
    memory_mode: str = "unified",
    memory_bits: int | None = None,
    split_calibration: int | None = None,
    field_bits: dict[str, int] | None = None,
    scales: dict[str, float] | None = None,
) -> dict[str, Any]:
    payload = _base_output(
        run,
        precision or {},
        sample_set or {"id": "unknown", "sample_ids": []},
        command,
        memory_mode=memory_mode,
        memory_bits=memory_bits,
        split_calibration=split_calibration,
        field_bits=field_bits,
        scales=scales,
    )
    payload.update(
        status=status,
        error={"type": type(error).__name__, "message": str(error)},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def run_one(
    run: RunSpec,
    sample_set: dict[str, Any],
    output: Path,
    *,
    state_bits: int = 32,
    param_bits: int = 24,
    p3_source: Path = P3_SOURCE,
    command: str = "",
    memory_mode: str = "unified",
    split_calibration: int | None = None,
    field_bits: dict[str, int] | None = None,
    scales: dict[str, float] | None = None,
    core_memory_bits: int | None = None,
    split_budget_bits: int | None = None,
) -> dict[str, Any]:
    """Execute one checkpoint/precision point and atomically write its JSON."""
    started = time.perf_counter()
    precision: dict[str, Any] = {"state_bits": state_bits, "param_bits": param_bits}
    memory_bits: int | None = None
    try:
        requested_constants = read_p3_constants(
            p3_source,
            memory_mode=memory_mode,
            split_calibration=split_calibration,
            field_bits=field_bits,
            model_type=run.model_type,
            core_memory_bits=core_memory_bits,
            split_budget_bits=split_budget_bits,
            scales=scales,
        )
        memory_bits = requested_constants["memory_bits"]
        sys.path.insert(0, str(ROOT / "build"))
        import sanafe

        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(max(1, min(8, int(os.environ.get("OMP_NUM_THREADS", "1")))))
        module, model = _make_model(run)
        dataset = module.SHDDataset(module.SHD_TEST)
        precision = _precision_config(
            module, model, run.model_type, state_bits, param_bits, dataset, run
        )
        precision["overflow"] = "saturate" if run.model_type == "adLIF" else "refuse"
        precision["field_bits_overrides"] = dict(field_bits or {})
        precision["field_precision"] = requested_constants["field_precision"][run.model_type]
        arch_path = output.with_suffix(".arch.yaml")
        neuron_bits = requested_constants["neuron_bits"][run.model_type]
        cap0 = _layer_capacity(requested_constants, neuron_bits, N_INPUTS)
        cap1 = _layer_capacity(requested_constants, neuron_bits, run.width)
        if cap0 < 1 or cap1 < 1:
            raise ValueError("core memory budget cannot fit one hidden neuron")
        required_cores = 1 + math.ceil(run.width / cap0) + math.ceil(run.width / cap1)
        constants = write_architecture(
            arch_path,
            run.model_type,
            precision,
            p3_source=p3_source,
            memory_mode=memory_mode,
            split_calibration=split_calibration,
            field_bits=field_bits,
            scales=scales,
            core_memory_bits=core_memory_bits,
            split_budget_bits=split_budget_bits,
            core_count=max(CORE_COUNT, required_cores),
        )
        arch_sha = sha256_file(arch_path)
        first, _ = dataset.sample(sample_set["sample_ids"][0])
        build_started = time.perf_counter()
        network, core_layers = build_network(
            sanafe, sanafe.load_arch(str(arch_path)), model, run.model_type,
            run.width, first, constants,
        )
        arch = sanafe.load_arch(str(arch_path))
        # Network mappings hold addresses, so loading against a second parsed
        # architecture is valid and avoids any accidental state from creation.
        chip = sanafe.SpikingChip(arch)
        chip.load(network)
        build_seconds = time.perf_counter() - build_started
        mapping = _mapping_report(chip.describe(), core_layers)

        plugin_fixed = [defaultdict(int), defaultdict(int)]
        plugin_double = [defaultdict(int), defaultdict(int)]
        argmax_fixed = 0
        argmax_double = 0
        correct = 0
        fixed_stats: dict[str, int] = defaultdict(int)
        energy = defaultdict(float)
        latency = 0.0
        layer_spikes = [0, 0]
        sim_seconds = 0.0
        ref_seconds = 0.0
        samples = []
        with torch.inference_mode():
            for sample_id in sample_set["sample_ids"]:
                sample, label = dataset.sample(sample_id)
                set_input_sample(chip, sample)
                chip.reset()
                ref_started = time.perf_counter()
                (fixed_output, fixed_hidden), (double_output, double_hidden) = _reference_forward(
                    model, module, run.model_type, sample.unsqueeze(0), precision, fixed_stats
                )
                ref_seconds += time.perf_counter() - ref_started
                sim_started = time.perf_counter()
                sim = chip.sim(
                    N_STEPS + 2, timing_model="detailed", processing_threads=1,
                    scheduler_threads=1, spike_trace=True,
                )
                sim_seconds += time.perf_counter() - sim_started
                observed = simulator_spikes(sim["spike_trace"], run.width)
                for layer_index in range(2):
                    _add_counts(plugin_fixed[layer_index], _counts(fixed_hidden[layer_index][0], observed[layer_index]))
                    _add_counts(plugin_double[layer_index], _counts(double_hidden[layer_index][0], observed[layer_index]))
                    layer_spikes[layer_index] += int(observed[layer_index].sum())
                sanafe_output = model.apply_readout(observed[1].unsqueeze(0))
                observed_argmax = int(torch.argmax(sanafe_output, dim=1)[0])
                fixed_argmax = int(torch.argmax(fixed_output, dim=1)[0])
                double_argmax = int(torch.argmax(double_output, dim=1)[0])
                correct += int(observed_argmax == int(label))
                argmax_fixed += int(observed_argmax == fixed_argmax)
                argmax_double += int(observed_argmax == double_argmax)
                for key, value in sim["energy"].items():
                    energy[key] += float(value)
                latency += float(sim["sim_time"])
                samples.append(
                    {
                        "id": sample_id, "label": int(label),
                        "sanafe_argmax": observed_argmax,
                        "fixed_argmax": fixed_argmax, "float64_argmax": double_argmax,
                    }
                )
        count = len(sample_set["sample_ids"])
        payload = _base_output(
            run,
            precision,
            sample_set,
            command,
            memory_mode=memory_mode,
            memory_bits=memory_bits,
            split_calibration=split_calibration,
            field_bits=field_bits,
            scales=constants["scale_factors"],
        )
        payload.update(
            status="ok",
            architecture={"path": str(arch_path), "sha256": arch_sha},
            cost_model=_cost_provenance(constants, run.model_type),
            cores_used=mapping,
            energy={
                "total_j": dict(energy),
                "per_inference_j": {key: value / count for key, value in energy.items()},
            },
            time_steps_per_inference=N_STEPS + 2,
            simulated_latency={"total_s": latency, "per_inference_s": latency / count},
            spikes_per_inference={
                "layers": [value / count for value in layer_spikes],
                "total": sum(layer_spikes) / count,
            },
            sanafe_accuracy={"correct": correct, "total": count, "fraction": correct / count},
            fixed_reference_agreement={
                "argmax_matches": argmax_fixed, "argmax_fraction": argmax_fixed / count,
                "layers": [_metrics(dict(row)) for row in plugin_fixed],
            },
            float64_reference_agreement={
                "argmax_matches": argmax_double, "argmax_fraction": argmax_double / count,
                "layers": [_metrics(dict(row)) for row in plugin_double],
                "spike_jaccard": sum(
                    _metrics(dict(row))["jaccard"] for row in plugin_double
                ) / 2.0,
            },
            saturation_event_counts={
                "total": sum(value for key, value in fixed_stats.items() if key.endswith("saturations")),
                "by_operation": dict(fixed_stats),
                "source": "independent fixed reference",
            },
            timings_seconds={
                "wall": time.perf_counter() - started,
                "network_build_and_map": build_seconds,
                "reference": ref_seconds,
                "sanafe": sim_seconds,
            },
            samples=samples,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(output)
        return payload
    except Exception as error:
        status = "unrepresentable" if "unrepresentable:" in str(error) else "failed"
        return failed_output(
            output, run, error, precision=precision, sample_set=sample_set,
            command=command, status=status, memory_mode=memory_mode,
            memory_bits=memory_bits, split_calibration=split_calibration,
            field_bits=field_bits, scales=scales,
        )


def _load_sample_set(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("sample_ids"):
        raise ValueError(f"sample set has no IDs: {path}")
    return data


def _run_selected(args, runs: list[RunSpec]) -> int:
    sample_set = _load_sample_set(args.sample_ids)
    scales = parse_scale_factors(args.scale)
    memory_constants = read_p3_constants(
        args.p3_source,
        memory_mode=args.memory_mode,
        split_calibration=args.split_calibration,
        core_memory_bits=(
            int(round(args.core_memory_kib * 1024 * 8))
            if args.core_memory_kib is not None else None
        ),
        split_budget_bits=args.split_budget_bits,
        scales=scales,
    )
    selected = [run for run in runs if args.name is None or run.name in args.name]
    if args.seed9_only:
        selected = [run for run in selected if run.seed == 9]
    failures = 0
    command = shlex.join([sys.executable, *sys.argv])
    tasks: list[tuple[RunSpec, int, int, Path]] = []
    for run in selected:
        points = [(32, 24, "headline")]
        if args.bit_sweep:
            points.extend((state, param, "bits") for state in STATE_BITS for param in PARAM_BITS)
        for state, param, kind in points:
            if kind == "headline":
                output = args.results / f"{run.name}.json"
            else:
                output = args.results / "bit_sweep" / f"{run.name}--s{state}-p{param}.json"
            if output.exists() and not args.force:
                print(f"skip existing {output}", file=sys.stderr)
                continue
            tasks.append((run, state, param, output))

    def worker(task: tuple[RunSpec, int, int, Path]) -> tuple[Path, dict[str, Any]]:
        run, state, param, output = task
        parse_field_bits(run.model_type, args.field_bits)
        worker_env = os.environ.copy()
        worker_env.update(
            CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        )
        child = [
            sys.executable, str(Path(__file__).resolve()),
            "--archive", str(args.archive), "--results", str(args.results),
            "--p3-source", str(args.p3_source),
            "--memory-mode", args.memory_mode,
        ]
        if args.split_calibration is not None:
            child.extend(["--split-calibration", str(args.split_calibration)])
        if args.field_bits:
            child.extend(["--field-bits", args.field_bits])
        if args.scale:
            child.extend(["--scale", args.scale])
        if args.core_memory_kib is not None:
            child.extend(["--core-memory-kib", str(args.core_memory_kib)])
        if args.split_budget_bits is not None:
            child.extend(["--split-budget-bits", str(args.split_budget_bits)])
        child.extend([
            "single",
            "--sample-ids", str(args.sample_ids), "--name", run.name,
            "--state-bits", str(state), "--param-bits", str(param),
            "--output", str(output), "--command", command,
        ])
        completed = subprocess.run(
            child, cwd=ROOT, text=True, capture_output=True, check=False,
            env=worker_env,
        )
        if completed.returncode and not output.exists():
            failed_output(
                output, run,
                RuntimeError(
                    f"isolated worker exited {completed.returncode}: "
                    f"{completed.stderr[-4000:]}"
                ),
                precision={"state_bits": state, "param_bits": param},
                sample_set=sample_set, command=command,
                memory_mode=args.memory_mode,
                memory_bits=memory_constants["memory_bits"],
                split_calibration=args.split_calibration,
                field_bits=parse_field_bits(run.model_type, args.field_bits),
                scales=scales,
            )
        return output, json.loads(output.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(worker, task) for task in tasks]
        for future in as_completed(futures):
            output, result = future.result()
            print(f"{result['status']}: {output}", file=sys.stderr, flush=True)
            failures += result["status"] == "failed"
    return failures


def _write_inventory(path: Path, runs: list[RunSpec]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(run) | {
            "directory": str(run.directory), "checkpoint": str(run.checkpoint),
            "run_json": str(run.run_json), "collapse_json": str(run.collapse_json),
        } for run in runs], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def measure_and_decide(
    runs: list[RunSpec],
    labels: Iterable[int],
    *,
    output: Path,
    sample_output: Path,
    p3_source: Path = P3_SOURCE,
    budget_hours: float = 8.0,
    seed: int = 20261024,
) -> dict[str, Any]:
    """Time one N512 sample per family and make the specified 8-hour decision."""
    labels = list(labels)
    measurements: dict[str, Any] = {}
    seconds_by_type: dict[str, float] = {}
    timing_dir = output.parent / "timing_results"
    for model_type in TYPE_ORDER:
        run = next(
            item for item in runs
            if item.model_type == model_type and item.width == 512 and item.seed == 9
        )
        timing_sample = output.parent / "timing_sample_ids.json"
        timing_sample.write_text(
            json.dumps({"id": "timing-sample-0", "sample_ids": [0]}) + "\n",
            encoding="utf-8",
        )
        result_path = timing_dir / f"{run.name}.json"
        child = [
            sys.executable, str(Path(__file__).resolve()),
            "--archive", str(run.directory.parent), "--p3-source", str(p3_source),
            "single", "--sample-ids", str(timing_sample), "--name", run.name,
            "--state-bits", "32", "--param-bits", "24",
            "--output", str(result_path),
            "--command", "timing preflight from icons/sweep/run_sweep.py",
        ]
        completed = subprocess.run(
            child, cwd=ROOT, text=True, capture_output=True, check=False
        )
        if not result_path.exists():
            raise RuntimeError(
                f"timing worker for {model_type} exited {completed.returncode}: "
                f"{completed.stderr[-4000:]}"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["status"] != "ok":
            raise RuntimeError(
                f"timing run failed for {model_type}: {result.get('error')}"
            )
        seconds = float(result["timings_seconds"]["sanafe"])
        seconds_by_type[model_type] = seconds
        measurements[model_type] = {
            "run_name": run.name,
            "sample_id": 0,
            "sanafe_wall_seconds": seconds,
            "total_wall_seconds": result["timings_seconds"]["wall"],
            "result": str(result_path),
        }
    full_samples = len(labels)
    full_headline_seconds = sum(seconds_by_type.values()) * len(WIDTHS) * len(SEEDS) * full_samples
    validation_seconds = sum(seconds_by_type.values()) * 2 * full_samples
    budget_seconds = budget_hours * 3600.0
    if full_headline_seconds <= budget_seconds:
        mode = "full"
        per_class = min(Counter(int(label) for label in labels).values())
        reason = "estimated 48-run headline fits within the configured budget"
    else:
        mode = "stratified_subset_plus_full_seed9_n512_n64_validation"
        remaining = max(0.0, budget_seconds - validation_seconds)
        per_class = max(
            1,
            int(remaining // (sum(seconds_by_type.values()) * len(WIDTHS) * len(SEEDS) * N_CLASSES)),
        )
        per_class = min(per_class, min(Counter(int(label) for label in labels).values()))
        reason = (
            "estimated 48-run full test exceeds budget; subset size uses the "
            "remaining budget after the mandated full validation runs"
        )
    decision = {
        "mode": mode,
        "reason": reason,
        "budget_hours": budget_hours,
        "measurements": measurements,
        "estimated_full_headline_hours": full_headline_seconds / 3600.0,
        "estimated_full_validation_hours": validation_seconds / 3600.0,
        "selected_per_class": per_class,
        "validation_runs": [
            item.name for item in runs
            if item.seed == 9 and item.width in {512, 64}
        ] if mode != "full" else [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_sample_ids(sample_output, labels, per_class, seed, decision)
    return decision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--p3-source", type=Path, default=P3_SOURCE)
    parser.add_argument(
        "--memory-mode", choices=("unified", "split"), default="unified"
    )
    parser.add_argument("--split-calibration", type=int, choices=(49, 64))
    parser.add_argument(
        "--field-bits",
        help="comma-separated per-neuron field widths, e.g. u=16,w=12",
    )
    parser.add_argument(
        "--scale",
        help="comma-separated cost factors: access,update,synapse,network",
    )
    parser.add_argument("--core-memory-kib", type=float)
    parser.add_argument("--split-budget-bits", type=int)
    sub = parser.add_subparsers(dest="action", required=True)

    discover = sub.add_parser("discover")
    discover.add_argument("--output", type=Path, default=SWEEP_ROOT / "inventory.json")

    samples = sub.add_parser("samples")
    samples.add_argument("--per-class", type=int)
    samples.add_argument("--full", action="store_true")
    samples.add_argument("--seed", type=int, default=20261024)
    samples.add_argument("--output", type=Path, default=SWEEP_ROOT / "sample_ids.json")
    samples.add_argument("--decision-json", type=Path)

    timing = sub.add_parser("timing")
    timing.add_argument("--budget-hours", type=float, default=8.0)
    timing.add_argument("--seed", type=int, default=20261024)
    timing.add_argument("--output", type=Path, default=SWEEP_ROOT / "timing.json")
    timing.add_argument("--sample-output", type=Path, default=SWEEP_ROOT / "sample_ids.json")

    execute = sub.add_parser("run")
    execute.add_argument("--sample-ids", type=Path, default=SWEEP_ROOT / "sample_ids.json")
    execute.add_argument("--name", action="append")
    execute.add_argument("--seed9-only", action="store_true")
    execute.add_argument("--bit-sweep", action="store_true")
    execute.add_argument("--force", action="store_true")
    execute.add_argument("--jobs", type=int, default=1, choices=range(1, 9))

    single = sub.add_parser("single")
    single.add_argument("--sample-ids", type=Path, required=True)
    single.add_argument("--name", required=True)
    single.add_argument("--state-bits", type=int, required=True)
    single.add_argument("--param-bits", type=int, required=True)
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--command", default="")

    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.memory_mode == "split" and args.split_calibration is None:
        if args.split_budget_bits is None:
            parser.error(
                "--split-calibration or --split-budget-bits is required with "
                "--memory-mode split"
            )
    if args.memory_mode == "unified" and args.split_calibration is not None:
        parser.error("--split-calibration is only valid with --memory-mode split")
    if args.memory_mode == "unified" and args.split_budget_bits is not None:
        parser.error("--split-budget-bits is only valid with --memory-mode split")
    if args.memory_mode == "split" and args.core_memory_kib is not None:
        parser.error("--core-memory-kib is only valid with --memory-mode unified")
    if args.core_memory_kib is not None and args.core_memory_kib <= 0:
        parser.error("--core-memory-kib must be positive")
    if args.split_budget_bits is not None and args.split_budget_bits <= 0:
        parser.error("--split-budget-bits must be positive")
    try:
        parse_scale_factors(args.scale)
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    args = parse_args()

    runs = discover_runs(args.archive)
    if args.action == "discover":
        _write_inventory(args.output, runs)
        print(f"validated {len(runs)} runs; wrote {args.output}")
        return
    if args.action == "single":
        run = next((item for item in runs if item.name == args.name), None)
        if run is None:
            raise ValueError(f"unknown exact run name: {args.name}")
        result = run_one(
            run, _load_sample_set(args.sample_ids), args.output,
            state_bits=args.state_bits, param_bits=args.param_bits,
            p3_source=args.p3_source, command=args.command,
            memory_mode=args.memory_mode,
            split_calibration=args.split_calibration,
            field_bits=parse_field_bits(run.model_type, args.field_bits),
            scales=parse_scale_factors(args.scale),
            core_memory_bits=(
                int(round(args.core_memory_kib * 1024 * 8))
                if args.core_memory_kib is not None else None
            ),
            split_budget_bits=args.split_budget_bits,
        )
        raise SystemExit(1 if result["status"] == "failed" else 0)
    module = _import_reference("CSiLIF", 512)
    dataset = module.SHDDataset(module.SHD_TEST)
    if args.action == "timing":
        decision = measure_and_decide(
            runs, dataset.labels, output=args.output,
            sample_output=args.sample_output, p3_source=args.p3_source,
            budget_hours=args.budget_hours, seed=args.seed,
        )
        print(json.dumps(decision, indent=2, sort_keys=True))
        return
    if args.action == "samples":
        decision = (
            json.loads(args.decision_json.read_text(encoding="utf-8"))
            if args.decision_json else {"method": "explicit --per-class"}
        )
        if args.full:
            payload = {
                "id": "shd-test-full-2264",
                "seed": None,
                "per_class": None,
                "count": len(dataset),
                "sample_ids": list(range(len(dataset))),
                "decision": decision,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            if args.per_class is None:
                raise ValueError("samples requires --per-class or --full")
            payload = write_sample_ids(
                args.output, dataset.labels, args.per_class, args.seed, decision
            )
        print(f"wrote {payload['count']} sample IDs to {args.output}")
        return
    failures = _run_selected(args, runs)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
