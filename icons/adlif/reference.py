#!/usr/bin/env python3
"""Deterministic float64 and fixed-point reference for pinned ``adLIF``.

When no checkpoint is supplied, the original pinned SNN classes are
initialized with seed 13 and their BatchNorm running statistics are calibrated
in one pass over the first 256 SHD training samples.  Hardware inference is
zero-initialized; the upstream equations are checked independently by forcing
the original class's three ``torch.rand`` state initializers to zero.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
# Checkout of the upstream SiLIF training code (not vendored); set SILIF_REPO.
PINNED_REPOSITORY = Path(
    os.environ.get("SILIF_REPO", Path.home() / ".cache/silif/SSM-inspired-LIF")
)
SHD_TRAIN = PINNED_REPOSITORY / "data" / "SHD" / "shd_train.h5"
SHD_TEST = PINNED_REPOSITORY / "data" / "SHD" / "shd_test.h5"
N_STEPS = 250
N_INPUTS = 140
N_HIDDEN = 512
N_CLASSES = 20
MODEL_SEED = 13
CALIBRATION_SEED = 14
CALIBRATION_SAMPLES = 256
BN_EPS = 1.0e-5
DEFAULT_STATE_INT_BITS = 8
DEFAULT_DRIVE_INT_BITS = 8
DEFAULT_DECAY_INT_BITS = 0
DEFAULT_COUPLING_INT_BITS = 1
DEFAULT_GAIN_INT_BITS = 1
DEFAULT_BIAS_INT_BITS = 4
CHECKPOINT_STATE_MAGNITUDE_BOUND = 1.0e6
CHECKPOINT_STABILITY_SAMPLES = 30


class UnstableCheckpointError(RuntimeError):
    """Raised before a numerically unstable checkpoint can enter a gate."""


def spike_classification_metrics(
    true_positive: int,
    false_positive: int,
    false_negative: int,
    true_negative: int,
) -> dict[str, int | float]:
    """Return positive-class spike metrics plus the all-silent baseline."""
    total = true_positive + false_positive + false_negative + true_negative
    reference_spikes = true_positive + false_negative
    observed_spikes = true_positive + false_positive

    def ratio(numerator: int, denominator: int, both_empty: bool = False) -> float:
        if denominator:
            return numerator / denominator
        return 1.0 if both_empty else 0.0

    precision = ratio(
        true_positive,
        observed_spikes,
        both_empty=reference_spikes == 0,
    )
    recall = ratio(
        true_positive,
        reference_spikes,
        both_empty=observed_spikes == 0,
    )
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": ratio(
            2 * true_positive,
            2 * true_positive + false_positive + false_negative,
            both_empty=reference_spikes == observed_spikes == 0,
        ),
        "jaccard": ratio(
            true_positive,
            true_positive + false_positive + false_negative,
            both_empty=reference_spikes == observed_spikes == 0,
        ),
        "reference_firing_rate": ratio(reference_spikes, total),
        "observed_firing_rate": ratio(observed_spikes, total),
        "silent_baseline_agreement": ratio(total - reference_spikes, total),
    }


def saturation_counts_by_class(stats: dict[str, int]) -> dict[str, int]:
    """Aggregate detailed fixed-point counters into the format classes."""
    result = {
        "state": 0,
        "input_drive": 0,
        "decay_params": 0,
        "coupling_params": 0,
        "gain_params": 0,
        "bias": 0,
    }
    for key, count in stats.items():
        if not key.endswith("_saturations"):
            continue
        operation = key.removesuffix("_saturations").split("_", 1)[-1]
        if operation in {"alpha", "beta"}:
            category = "decay_params"
        elif operation == "a":
            category = "coupling_params"
        elif operation == "b":
            category = "gain_params"
        elif operation == "bias":
            category = "bias"
        elif operation in {"input", "drive", "bias_to_drive"}:
            category = "input_drive"
        else:
            category = "state"
        result[category] += count
    return result


def _load_base_helpers():
    path = ROOT / "icons" / "reference.py"
    spec = importlib.util.spec_from_file_location("_silif_reference_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared reference helpers: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_BASE = _load_base_helpers()
SHDDataset = _BASE.SHDDataset


def require_checkpoint_run_json(
    checkpoint: Path | None, run_json: Path | None = None
) -> Path | None:
    """Validate trained-run provenance before any checkpoint model load."""
    if checkpoint is None:
        return None
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    metadata = (
        Path(run_json)
        if run_json is not None
        else checkpoint.parent.parent / "run.json"
    )
    if not metadata.is_file():
        raise FileNotFoundError(
            f"run metadata must exist before model load: {metadata}"
        )
    return metadata


@dataclass(frozen=True)
class FoldedLayer:
    weight: torch.Tensor
    bias: torch.Tensor


@dataclass(frozen=True)
class FixedFormat:
    bits: int
    integer_bits: int

    def __post_init__(self) -> None:
        if not 2 <= self.bits <= 32:
            raise ValueError("fixed-point width must be in [2, 32]")
        if not 0 <= self.integer_bits < self.bits:
            raise ValueError("integer magnitude bits must be in [0, width - 1]")

    @property
    def fractional_bits(self) -> int:
        return self.bits - 1 - self.integer_bits

    @property
    def scale(self) -> int:
        return 1 << self.fractional_bits

    @property
    def minimum(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def maximum(self) -> int:
        return (1 << (self.bits - 1)) - 1

    def as_dict(self) -> dict[str, int | float]:
        return {
            "total_bits": self.bits,
            "sign_bits": 1,
            "integer_magnitude_bits": self.integer_bits,
            "fractional_bits": self.fractional_bits,
            "minimum": self.minimum / self.scale,
            "maximum": self.maximum / self.scale,
            "quantum": 1.0 / self.scale,
        }


@dataclass(frozen=True)
class FixedPointConfig:
    state_bits: int = 32
    param_bits: int = 24
    state_int_bits: int = DEFAULT_STATE_INT_BITS
    drive_int_bits: int | None = None
    decay_int_bits: int = DEFAULT_DECAY_INT_BITS
    coupling_int_bits: int = DEFAULT_COUPLING_INT_BITS
    gain_int_bits: int = DEFAULT_GAIN_INT_BITS
    bias_int_bits: int = DEFAULT_BIAS_INT_BITS
    u_bits: int | None = None
    w_bits: int | None = None
    alpha_bits: int | None = None
    beta_bits: int | None = None
    a_bits: int | None = None
    b_bits: int | None = None
    bias_bits: int | None = None

    def __post_init__(self) -> None:
        if self.drive_int_bits is None:
            object.__setattr__(self, "drive_int_bits", self.state_int_bits)

    def formats(self) -> dict[str, FixedFormat]:
        return {
            "u": FixedFormat(self.u_bits or self.state_bits, self.state_int_bits),
            "w": FixedFormat(self.w_bits or self.state_bits, self.state_int_bits),
            "drive": FixedFormat(self.state_bits, self.drive_int_bits),
            "alpha": FixedFormat(self.alpha_bits or self.param_bits, self.decay_int_bits),
            "beta": FixedFormat(self.beta_bits or self.param_bits, self.decay_int_bits),
            "coupling": FixedFormat(self.a_bits or self.param_bits, self.coupling_int_bits),
            "gain": FixedFormat(self.b_bits or self.param_bits, self.gain_int_bits),
            "bias": FixedFormat(self.bias_bits or self.param_bits, self.bias_int_bits),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "state_bits": self.state_bits,
            "param_bits": self.param_bits,
            "formats": {name: fmt.as_dict() for name, fmt in self.formats().items()},
        }


def _load_pinned_module():
    module_path = PINNED_REPOSITORY / "models" / "snns.py"
    spec = importlib.util.spec_from_file_location("_pinned_adlif_snns", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pinned model module: {module_path}")
    remove_stub = False
    try:
        import einops  # noqa: F401
    except ImportError:
        stub = types.ModuleType("einops")

        def unavailable(*_args, **_kwargs):
            raise RuntimeError("einops is unavailable for this unused model path")

        stub.rearrange = unavailable
        stub.repeat = unavailable
        sys.modules["einops"] = stub
        remove_stub = True
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if remove_stub:
            del sys.modules["einops"]
    return module


def _fold_batch_norm(layer: torch.nn.Module) -> FoldedLayer:
    weight = layer.W.weight.detach().to(device="cpu", dtype=torch.float64)
    norm = layer.norm
    mean = norm.running_mean.detach().to(dtype=torch.float64)
    var = norm.running_var.detach().to(dtype=torch.float64)
    gamma = norm.weight.detach().to(dtype=torch.float64)
    beta = norm.bias.detach().to(dtype=torch.float64)
    scale = gamma / torch.sqrt(var + norm.eps)
    return FoldedLayer(scale[:, None] * weight, beta - scale * mean)


class AdLIFReference:
    """Pinned adLIF network with explicit zero-init hardware semantics."""

    def __init__(
        self,
        checkpoint: Path | None = None,
        *,
        clamp_mutations: frozenset[str] = frozenset(),
        checkpoint_stability: bool = True,
    ):
        unknown_mutations = clamp_mutations - {"alpha", "beta", "a", "b"}
        if unknown_mutations:
            raise ValueError(f"unknown clamp mutations: {sorted(unknown_mutations)}")
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.clamp_mutations = clamp_mutations
        self.original_model = self._make_original_model()
        if self.checkpoint is None:
            self._calibrate_batch_norm()
            self.model_source = "seeded_random_init_bn_calibrated"
        else:
            loaded = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            state = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else loaded
            self.original_model.load_state_dict(state, strict=True)
            self.model_source = f"checkpoint:{self.checkpoint}"
        self.original_model = self.original_model.to(
            device="cpu", dtype=torch.float64
        ).eval()
        self.state_sha256 = self._state_hash()

        self.hidden: list[dict[str, torch.Tensor | FoldedLayer]] = []
        for layer in self.original_model.snn[:2]:
            self.hidden.append(
                {
                    "folded": _fold_batch_norm(layer),
                    "alpha": self._maybe_clamp(
                        "alpha", layer.alpha.detach(), math.exp(-1.0 / 5.0),
                        math.exp(-1.0 / 25.0),
                    ),
                    "beta": self._maybe_clamp(
                        "beta", layer.beta.detach(), math.exp(-1.0 / 30.0),
                        math.exp(-1.0 / 120.0),
                    ),
                    "a": self._maybe_clamp("a", layer.a.detach(), -1.0, 1.0),
                    "b": self._maybe_clamp("b", layer.b.detach(), 0.0, 2.0),
                }
            )
        readout = self.original_model.snn[2]
        self.readout = {
            "folded": _fold_batch_norm(readout),
            "alpha": torch.clamp(
                readout.alpha.detach(), min=math.exp(-1.0 / 5.0),
                max=math.exp(-1.0 / 25.0),
            ),
        }
        self.checkpoint_stability: dict[str, object] | None = None
        if self.checkpoint is not None and checkpoint_stability:
            samples, _ = SHDDataset(SHD_TEST).batch(
                range(CHECKPOINT_STABILITY_SAMPLES)
            )
            self.checkpoint_stability = self.state_magnitude_report(
                samples,
                sample_start=0,
                bound=CHECKPOINT_STATE_MAGNITUDE_BOUND,
            )
            if not self.checkpoint_stability["stable"]:
                offender = self.checkpoint_stability["first_offender"]
                raise UnstableCheckpointError(
                    "unstable checkpoint refused by deterministic preflight: "
                    f"{offender}; bound={CHECKPOINT_STATE_MAGNITUDE_BOUND:.17g}"
                )

    def _maybe_clamp(
        self, name: str, value: torch.Tensor, minimum: float, maximum: float
    ) -> torch.Tensor:
        if name in self.clamp_mutations:
            return value
        return torch.clamp(value, min=minimum, max=maximum)

    @staticmethod
    def _make_original_model() -> torch.nn.Module:
        module = _load_pinned_module()
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            torch.manual_seed(MODEL_SEED)
            model = module.SNN(
                input_shape=(CALIBRATION_SAMPLES, None, N_INPUTS),
                layer_sizes=[N_HIDDEN, N_HIDDEN, N_CLASSES],
                neuron_type="adLIF",
                dropout=0.25,
                normalization="batchnorm",
                use_bias=False,
                bidirectional=False,
                use_readout_layer=True,
                extra_features=None,
            )
        finally:
            torch.set_default_dtype(previous_dtype)
        return model.to(device="cpu", dtype=torch.float32)

    def _calibrate_batch_norm(self) -> None:
        dataset = SHDDataset(SHD_TRAIN)
        samples, _ = dataset.batch(range(CALIBRATION_SAMPLES))
        for layer in self.original_model.snn:
            layer.norm.momentum = 1.0
            layer.norm.reset_running_stats()
        self.original_model.train()
        torch.manual_seed(CALIBRATION_SEED)
        with torch.inference_mode():
            self.original_model(samples.to(dtype=torch.float32))
        self.original_model.eval()

    def _state_hash(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.original_model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def metadata(self) -> dict[str, object]:
        extrema: dict[str, list[float]] = {}
        for key in ("alpha", "beta", "a", "b"):
            values = torch.cat([layer[key] for layer in self.hidden])
            extrema[key] = [float(values.min()), float(values.max())]
        biases = torch.cat(
            [layer["folded"].bias for layer in self.hidden]  # type: ignore[union-attr]
        )
        extrema["folded_bias"] = [float(biases.min()), float(biases.max())]
        result = {
            "source": self.model_source,
            "model_seed": MODEL_SEED,
            "calibration_seed": CALIBRATION_SEED,
            "calibration_samples": CALIBRATION_SAMPLES,
            "calibration_split": str(SHD_TRAIN),
            "state_sha256": self.state_sha256,
            "parameter_extrema": extrema,
        }
        if self.checkpoint is not None:
            result["checkpoint_state_magnitude_bound"] = (
                CHECKPOINT_STATE_MAGNITUDE_BOUND
            )
            result["checkpoint_stability_samples"] = CHECKPOINT_STABILITY_SAMPLES
            result["checkpoint_stability"] = self.checkpoint_stability
        return result

    @staticmethod
    def _auto_integer_bits(max_abs: float) -> int:
        if not math.isfinite(max_abs) or max_abs < 0.0:
            raise ValueError(f"invalid measured maximum: {max_abs}")
        if max_abs == 0.0:
            return 0
        # The returned magnitude bits exclude the sign.  One magnitude bit
        # beyond ceil(log2(max)) is the required headroom bit.
        return max(0, math.ceil(math.log2(max_abs)) + 1)

    def auto_fixed_point_config(
        self,
        *,
        calibration_samples: int = 64,
        state_bits: int = 32,
        param_bits: int = 24,
        dataset: SHDDataset | None = None,
    ) -> tuple[FixedPointConfig, dict[str, object]]:
        """Choose signed Q formats from parameters and SHD TRAIN dynamics."""
        if calibration_samples < 64:
            raise ValueError("auto format requires at least 64 SHD TRAIN samples")
        calibration = dataset or SHDDataset(SHD_TRAIN)
        if calibration_samples > len(calibration):
            raise ValueError("auto-format calibration exceeds the SHD TRAIN set")
        samples, _ = calibration.batch(range(calibration_samples))
        current_input = samples.to(device="cpu", dtype=torch.float64)

        maxima = {
            "state": 0.0,
            "input_drive": 0.0,
            "decay_params": 0.0,
            "coupling_params": 0.0,
            "gain_params": 0.0,
            "bias": 0.0,
        }
        raw_parameter_maxima = {
            "decay_params": 0.0,
            "coupling_params": 0.0,
            "gain_params": 0.0,
        }
        layer_reports: list[dict[str, object]] = []
        with torch.inference_mode():
            for layer_index, (layer, original_layer) in enumerate(
                zip(self.hidden, self.original_model.snn[:2])
            ):
                folded = layer["folded"]
                assert isinstance(folded, FoldedLayer)
                current = self._linear(current_input, folded.weight, True)
                drive = current + folded.bias
                u = torch.zeros(
                    (current.shape[0], folded.weight.shape[0]), dtype=torch.float64
                )
                w = torch.zeros_like(u)
                spike = torch.zeros_like(u)
                max_u = 0.0
                max_w = 0.0
                spikes = []
                for timestep in range(current.shape[1]):
                    reset = spike
                    w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
                    u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                        drive[:, timestep, :] - w
                    )
                    self._refuse_unstable_checkpoint_state(
                        u, w, layer, layer_index, timestep
                    )
                    max_u = max(max_u, float(torch.abs(u).max()))
                    max_w = max(max_w, float(torch.abs(w).max()))
                    spike = (u > 1.0).to(torch.float64)
                    spikes.append(spike)

                effective_decay = max(
                    float(torch.abs(layer["alpha"]).max()),
                    float(torch.abs(layer["beta"]).max()),
                )
                effective_coupling = float(torch.abs(layer["a"]).max())
                effective_gain = float(torch.abs(layer["b"]).max())
                bias_max = float(torch.abs(folded.bias).max())
                input_max = float(torch.abs(current).max())
                drive_max = float(torch.abs(drive).max())
                raw_decay = max(
                    float(torch.abs(original_layer.alpha).max()),
                    float(torch.abs(original_layer.beta).max()),
                )
                raw_coupling = float(torch.abs(original_layer.a).max())
                raw_gain = float(torch.abs(original_layer.b).max())
                maxima["state"] = max(maxima["state"], max_u, max_w)
                maxima["input_drive"] = max(
                    maxima["input_drive"], input_max, drive_max
                )
                maxima["decay_params"] = max(
                    maxima["decay_params"], effective_decay
                )
                maxima["coupling_params"] = max(
                    maxima["coupling_params"], effective_coupling
                )
                maxima["gain_params"] = max(
                    maxima["gain_params"], effective_gain
                )
                maxima["bias"] = max(maxima["bias"], bias_max)
                raw_parameter_maxima["decay_params"] = max(
                    raw_parameter_maxima["decay_params"], raw_decay
                )
                raw_parameter_maxima["coupling_params"] = max(
                    raw_parameter_maxima["coupling_params"], raw_coupling
                )
                raw_parameter_maxima["gain_params"] = max(
                    raw_parameter_maxima["gain_params"], raw_gain
                )
                layer_reports.append(
                    {
                        "layer": layer_index,
                        "max_abs_state_u": max_u,
                        "max_abs_state_w": max_w,
                        "max_abs_summed_input": input_max,
                        "max_abs_drive_with_folded_bias": drive_max,
                        "max_abs_folded_bias": bias_max,
                        "effective_parameter_max_abs": {
                            "decay_params": effective_decay,
                            "coupling_params": effective_coupling,
                            "gain_params": effective_gain,
                        },
                        "raw_checkpoint_parameter_max_abs": {
                            "decay_params": raw_decay,
                            "coupling_params": raw_coupling,
                            "gain_params": raw_gain,
                        },
                    }
                )
                current_input = torch.stack(spikes, dim=1)

        integer_bits = {
            name: self._auto_integer_bits(max_abs)
            for name, max_abs in maxima.items()
        }
        widths = {
            "state": state_bits,
            "input_drive": state_bits,
            "decay_params": param_bits,
            "coupling_params": param_bits,
            "gain_params": param_bits,
            "bias": param_bits,
        }
        for name, magnitude_bits in integer_bits.items():
            if magnitude_bits >= widths[name]:
                raise ValueError(
                    f"auto format for {name} needs sign + {magnitude_bits} "
                    f"magnitude bits, but width is {widths[name]}"
                )
        config = FixedPointConfig(
            state_bits=state_bits,
            param_bits=param_bits,
            state_int_bits=integer_bits["state"],
            drive_int_bits=integer_bits["input_drive"],
            decay_int_bits=integer_bits["decay_params"],
            coupling_int_bits=integer_bits["coupling_params"],
            gain_int_bits=integer_bits["gain_params"],
            bias_int_bits=integer_bits["bias"],
        )
        report = {
            "mode": "auto",
            "calibration_split": str(SHD_TRAIN),
            "calibration_sample_start": 0,
            "calibration_sample_count": calibration_samples,
            "integer_bit_rule": (
                "magnitude bits (sign excluded) = "
                "max(0, ceil(log2(max_abs)) + 1 headroom bit)"
            ),
            "measured_max_abs": maxima,
            "raw_checkpoint_parameter_max_abs": raw_parameter_maxima,
            "chosen_formats": config.as_dict()["formats"],
            "layers": layer_reports,
        }
        return config, report

    def bn_fold_max_abs_diff(self, seed: int = 9) -> float:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        maximum = 0.0
        for index, layer in enumerate(self.original_model.snn):
            x = torch.randn(
                (3, 7, layer.W.weight.shape[1]),
                dtype=torch.float64,
                generator=generator,
            )
            linear = F.linear(x, layer.W.weight)
            unfolded = F.batch_norm(
                linear.reshape(-1, layer.W.weight.shape[0]),
                layer.norm.running_mean,
                layer.norm.running_var,
                layer.norm.weight,
                layer.norm.bias,
                training=False,
                momentum=0.0,
                eps=layer.norm.eps,
            ).reshape_as(linear)
            folded = self.hidden[index]["folded"] if index < 2 else self.readout["folded"]
            assert isinstance(folded, FoldedLayer)
            actual = F.linear(x, folded.weight, folded.bias)
            maximum = max(
                maximum,
                float(torch.max(torch.abs(unfolded - actual)).detach()),
            )
        return maximum

    @staticmethod
    def _linear(x: torch.Tensor, weight: torch.Tensor, sequential: bool) -> torch.Tensor:
        if not sequential:
            return F.linear(x, weight)
        output = torch.zeros(
            (*x.shape[:-1], weight.shape[0]), dtype=torch.float64, device="cpu"
        )
        for source in range(weight.shape[1]):
            output += x[..., source, None] * weight[:, source]
        return output

    def _double_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        sequential: bool,
        layer_index: int,
    ) -> torch.Tensor:
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        u = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.float64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = spike
            w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
            u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                current[:, timestep, :] + folded.bias - w
            )
            self._refuse_unstable_checkpoint_state(
                u, w, layer, layer_index, timestep
            )
            spike = (u > 1.0).to(torch.float64)
            spikes.append(spike)
        return torch.stack(spikes, dim=1)

    def _refuse_unstable_checkpoint_state(
        self,
        u: torch.Tensor,
        w: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        layer_index: int,
        timestep: int,
    ) -> None:
        if self.checkpoint is None:
            return
        for state_name, state in (("u", u), ("w", w)):
            magnitude = torch.abs(state)
            finite = torch.isfinite(magnitude)
            if (
                bool(finite.all())
                and float(magnitude.max()) <= CHECKPOINT_STATE_MAGNITUDE_BOUND
            ):
                continue
            checked = torch.where(
                finite,
                magnitude,
                torch.full_like(magnitude, float("inf")),
            )
            flat_index = int(torch.argmax(checked))
            neuron = flat_index % state.shape[1]
            batch_row = flat_index // state.shape[1]
            value = float(state.reshape(-1)[flat_index])
            raise UnstableCheckpointError(
                "unstable checkpoint refused during gate execution: "
                f"layer={layer_index}, state={state_name}, timestep={timestep}, "
                f"batch_row={batch_row}, neuron={neuron}, value={value:.17g}, "
                f"a={float(layer['a'][neuron]):.17g}, "
                f"b={float(layer['b'][neuron]):.17g}, "
                f"bound={CHECKPOINT_STATE_MAGNITUDE_BOUND:.17g}"
            )

    def state_magnitude_report(
        self,
        x: torch.Tensor,
        sample_start: int = 0,
        bound: float = CHECKPOINT_STATE_MAGNITUDE_BOUND,
    ) -> dict[str, object]:
        """Measure double-state growth and identify every neuron over ``bound``."""
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError("state magnitude bound must be finite and positive")
        current_input = x.to(device="cpu", dtype=torch.float64)
        layer_reports: list[dict[str, object]] = []
        first_offender: dict[str, object] | None = None
        with torch.inference_mode():
            for layer_index, layer in enumerate(self.hidden):
                folded = layer["folded"]
                assert isinstance(folded, FoldedLayer)
                # Match the simulator's explicit ascending source order so the
                # checkpoint decision is independent of BLAS reduction order.
                current = self._linear(current_input, folded.weight, True)
                u = torch.zeros(
                    (current.shape[0], folded.weight.shape[0]), dtype=torch.float64
                )
                w = torch.zeros_like(u)
                spike = torch.zeros_like(u)
                max_u = torch.zeros(folded.weight.shape[0], dtype=torch.float64)
                max_w = torch.zeros_like(max_u)
                nonfinite_u = torch.zeros(
                    folded.weight.shape[0], dtype=torch.bool
                )
                nonfinite_w = torch.zeros_like(nonfinite_u)
                worst = {
                    "magnitude": 0.0,
                    "state": "u",
                    "sample": sample_start,
                    "timestep": 0,
                    "neuron": 0,
                    "value": 0.0,
                }
                spikes = []
                for timestep in range(current.shape[1]):
                    reset = spike
                    w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
                    u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                        current[:, timestep, :] + folded.bias - w
                    )
                    for state_name, state, maxima, nonfinite in (
                        ("u", u, max_u, nonfinite_u),
                        ("w", w, max_w, nonfinite_w),
                    ):
                        magnitude = torch.abs(state)
                        finite = torch.isfinite(magnitude)
                        nonfinite.logical_or_(~torch.all(finite, dim=0))
                        checked = torch.where(
                            finite,
                            magnitude,
                            torch.full_like(magnitude, float("inf")),
                        )
                        maxima.copy_(
                            torch.maximum(maxima, torch.amax(checked, dim=0))
                        )
                        candidate = float(checked.max())
                        if candidate > worst["magnitude"]:
                            flat_index = int(torch.argmax(checked))
                            neuron = flat_index % state.shape[1]
                            batch_row = flat_index // state.shape[1]
                            worst = {
                                "magnitude": candidate,
                                "state": state_name,
                                "sample": sample_start + batch_row,
                                "timestep": timestep,
                                "neuron": neuron,
                                "value": float(state.reshape(-1)[flat_index]),
                            }
                    spike = (u > 1.0).to(torch.float64)
                    spikes.append(spike)

                unstable = torch.nonzero(
                    torch.maximum(max_u, max_w) > bound, as_tuple=False
                ).reshape(-1)
                unstable_neurons = [
                    {
                        "neuron": int(neuron),
                        "a": float(layer["a"][neuron]),
                        "b": float(layer["b"][neuron]),
                        "max_abs_u": float(max_u[neuron]),
                        "max_abs_w": float(max_w[neuron]),
                        "nonfinite_u": bool(nonfinite_u[neuron]),
                        "nonfinite_w": bool(nonfinite_w[neuron]),
                    }
                    for neuron in unstable.tolist()
                ]
                worst_neuron = int(worst["neuron"])
                worst["a"] = float(layer["a"][worst_neuron])
                worst["b"] = float(layer["b"][worst_neuron])
                layer_report = {
                    "layer": layer_index,
                    "max_abs_u": float(max_u.max()),
                    "max_abs_w": float(max_w.max()),
                    "worst": worst,
                    "unstable_neuron_count": len(unstable_neurons),
                    "unstable_neurons": unstable_neurons,
                }
                layer_reports.append(layer_report)
                if first_offender is None and unstable_neurons:
                    first_offender = {
                        "layer": layer_index,
                        **unstable_neurons[0],
                    }
                current_input = torch.stack(spikes, dim=1)

        return {
            "bound": bound,
            "sample_start": sample_start,
            "sample_count": x.shape[0],
            "stable": first_offender is None,
            "first_offender": first_offender,
            "layers": layer_reports,
        }

    @staticmethod
    def _round_away(value: torch.Tensor) -> torch.Tensor:
        return torch.sign(value) * torch.floor(torch.abs(value) + 0.5)

    @classmethod
    def _quantize(
        cls,
        value: torch.Tensor,
        fmt: FixedFormat,
        stats: dict[str, int] | None,
        key: str,
    ) -> torch.Tensor:
        rounded = cls._round_away(value * fmt.scale)
        if stats is not None:
            stats[f"{key}_values"] += value.numel()
            stats[f"{key}_saturations"] += int(
                ((rounded < fmt.minimum) | (rounded > fmt.maximum)).sum()
            )
        return torch.clamp(rounded, fmt.minimum, fmt.maximum).to(torch.int64)

    @staticmethod
    def _saturate(
        value: torch.Tensor,
        fmt: FixedFormat,
        stats: dict[str, int] | None,
        key: str,
    ) -> torch.Tensor:
        if stats is not None:
            stats[f"{key}_operations"] += value.numel()
            stats[f"{key}_saturations"] += int(
                ((value < fmt.minimum) | (value > fmt.maximum)).sum()
            )
        return torch.clamp(value, fmt.minimum, fmt.maximum)

    @staticmethod
    def _round_divide(value: torch.Tensor, denominator: int) -> torch.Tensor:
        magnitude = (torch.abs(value) + denominator // 2) // denominator
        return torch.where(value < 0, -magnitude, magnitude)

    def _fixed_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        config: FixedPointConfig,
        sequential: bool,
        stats: dict[str, int] | None,
        layer_index: int,
    ) -> torch.Tensor:
        formats = config.formats()
        u_fmt = formats["u"]
        w_fmt = formats["w"]
        drive_fmt = formats["drive"]
        alpha_fmt = formats["alpha"]
        beta_fmt = formats["beta"]
        coupling_fmt = formats["coupling"]
        gain_fmt = formats["gain"]
        bias_fmt = formats["bias"]
        prefix = f"layer{layer_index}"
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        alpha = self._quantize(layer["alpha"], alpha_fmt, stats, f"{prefix}_alpha")
        beta = self._quantize(layer["beta"], beta_fmt, stats, f"{prefix}_beta")
        coupling = self._quantize(layer["a"], coupling_fmt, stats, f"{prefix}_a")
        gain = self._quantize(layer["b"], gain_fmt, stats, f"{prefix}_b")
        bias = self._quantize(folded.bias, bias_fmt, stats, f"{prefix}_bias")
        bias_drive = self._saturate(
            self._round_divide(bias * drive_fmt.scale, bias_fmt.scale),
            drive_fmt,
            stats,
            f"{prefix}_bias_to_drive",
        )

        def convert(value, source, target, key):
            shift = source.fractional_bits - target.fractional_bits
            converted = self._round_divide(value, 1 << shift) if shift >= 0 else value * (1 << -shift)
            return self._saturate(converted, target, stats, key)

        def multiply(left, right, left_fmt, right_fmt, target, key):
            shift = left_fmt.fractional_bits + right_fmt.fractional_bits - target.fractional_bits
            product = left * right
            converted = self._round_divide(product, 1 << shift) if shift >= 0 else product * (1 << -shift)
            return self._saturate(converted, target, stats, key)

        u = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.int64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = spike.to(torch.int64) * u_fmt.scale
            input_fixed = self._quantize(
                current[:, timestep, :], drive_fmt, stats, f"{prefix}_input"
            )
            drive = self._saturate(
                input_fixed + bias_drive, drive_fmt, stats, f"{prefix}_drive"
            )
            drive_u = convert(drive, drive_fmt, u_fmt, f"{prefix}_drive_to_state")
            w_beta = multiply(beta, w, beta_fmt, w_fmt, w_fmt, f"{prefix}_w_beta")
            w_a = multiply(coupling, u, coupling_fmt, u_fmt, w_fmt, f"{prefix}_w_a")
            w_b = multiply(gain, reset, gain_fmt, u_fmt, w_fmt, f"{prefix}_w_b")
            w = self._saturate(
                self._saturate(
                    w_beta + w_a, w_fmt, stats, f"{prefix}_w_accumulate_a"
                )
                + w_b,
                w_fmt,
                stats,
                f"{prefix}_w_accumulate_b",
            )
            u_reset = self._saturate(
                u - reset, u_fmt, stats, f"{prefix}_u_reset"
            )
            w_u = convert(w, w_fmt, u_fmt, f"{prefix}_w_to_u")
            drive_minus_w = self._saturate(
                drive_u - w_u, u_fmt, stats, f"{prefix}_drive_minus_w"
            )
            u_decay = multiply(alpha, u_reset, alpha_fmt, u_fmt, u_fmt, f"{prefix}_u_decay")
            u_drive = multiply(
                alpha_fmt.scale - alpha,
                drive_minus_w,
                alpha_fmt,
                u_fmt,
                u_fmt,
                f"{prefix}_u_drive",
            )
            u = self._saturate(
                u_decay + u_drive, u_fmt, stats, f"{prefix}_u_accumulate"
            )
            spike = u > u_fmt.scale
            spikes.append(spike.to(torch.float64))
        return torch.stack(spikes, dim=1)

    def apply_readout(self, spikes: torch.Tensor) -> torch.Tensor:
        folded = self.readout["folded"]
        assert isinstance(folded, FoldedLayer)
        current = F.linear(spikes, folded.weight, folded.bias)
        potential = torch.zeros((spikes.shape[0], N_CLASSES), dtype=torch.float64)
        output = torch.zeros_like(potential)
        alpha = self.readout["alpha"]
        for timestep in range(spikes.shape[1]):
            potential = alpha * potential + (1.0 - alpha) * current[:, timestep, :]
            output += torch.softmax(potential, dim=1)
        return output

    def forward(
        self,
        x: torch.Tensor,
        arithmetic: str = "double",
        config: FixedPointConfig | None = None,
        sequential: bool = False,
        fixed_stats: dict[str, int] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = x.to(device="cpu", dtype=torch.float64)
        config = config or FixedPointConfig()
        hidden_spikes = []
        for layer_index, layer in enumerate(self.hidden):
            if arithmetic == "fixed":
                x = self._fixed_hidden(
                    x, layer, config, sequential, fixed_stats, layer_index
                )
            elif arithmetic == "double":
                x = self._double_hidden(x, layer, sequential, layer_index)
            else:
                raise ValueError("arithmetic must be 'double' or 'fixed'")
            hidden_spikes.append(x)
        return self.apply_readout(x), hidden_spikes

    def original_spike_check(
        self, dataset: SHDDataset, samples: int = 4
    ) -> dict[str, object]:
        x, _ = dataset.batch(range(samples))
        expected_output, expected_hidden = self.forward(x, arithmetic="double")
        # Exercise the original pinned _adlif_cell directly.  BN folding is
        # checked separately above; feeding its folded affine result here
        # isolates the cell equation and avoids BLAS/BN reduction noise from
        # becoming a recurrent spike divergence.  The upstream surrogate's
        # forward hard-casts to float32, so replace only that dtype cast with
        # the mathematically identical threshold operation for this float64
        # comparison.
        original = copy.deepcopy(self.original_model).to(dtype=torch.float64).eval()
        for layer in original.snn[:2]:
            layer.spike_fct = lambda value: value.gt(0).to(value.dtype)

        def zeros_rand(*size, **kwargs):
            shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
            return torch.zeros(
                shape,
                dtype=kwargs.get("dtype", torch.get_default_dtype()),
                device=kwargs.get("device", "cpu"),
            )

        actual_hidden = []
        current = x.to(dtype=torch.float64)
        with torch.inference_mode(), mock.patch.object(torch, "rand", zeros_rand):
            for index, layer in enumerate(original.snn[:2]):
                folded = self.hidden[index]["folded"]
                assert isinstance(folded, FoldedLayer)
                # Match the hardware contract's separate accumulator and
                # folded-bias addition (rather than a fused GEMM bias path).
                affine = self._linear(current, folded.weight, False) + folded.bias
                current = layer._adlif_cell(affine)
                actual_hidden.append(current)
        mismatches = [
            int((expected != actual).sum())
            for expected, actual in zip(expected_hidden, actual_hidden)
        ]
        actual_output = self.apply_readout(actual_hidden[-1].to(torch.float64))
        return {
            "samples": samples,
            "layer_mismatches": mismatches,
            "hidden_spikes_equal": sum(mismatches) == 0,
            "readout_max_abs_diff": float(
                torch.max(torch.abs(expected_output - actual_output))
            ),
        }

    @staticmethod
    def _cell_from_affine(
        affine: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
    ) -> torch.Tensor:
        u = torch.zeros((affine.shape[0], affine.shape[2]), dtype=torch.float64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        spikes = []
        for timestep in range(affine.shape[1]):
            reset = spike
            w = layer["beta"] * w + layer["a"] * u + layer["b"] * reset
            u = layer["alpha"] * (u - reset) + (1.0 - layer["alpha"]) * (
                affine[:, timestep, :] - w
            )
            spike = (u > 1.0).to(torch.float64)
            spikes.append(spike)
        return torch.stack(spikes, dim=1)

    def synthetic_clamp_check(self) -> dict[str, object]:
        """Prove all four checkpoint-parameter clamps affect behavior."""
        synthetic = copy.deepcopy(self.original_model).to(dtype=torch.float32)
        baseline_values = {"alpha": 0.9, "beta": 0.98, "a": 0.5, "b": 1.0}
        out_of_range_values = {
            "alpha": -0.5,
            "beta": 1.5,
            "a": 3.0,
            "b": 5.0,
        }
        with torch.no_grad():
            for layer in synthetic.snn[:2]:
                for name, value in baseline_values.items():
                    getattr(layer, name).fill_(value)
                group_size = layer.hidden_size // len(out_of_range_values)
                for index, (name, value) in enumerate(
                    out_of_range_values.items()
                ):
                    start = index * group_size
                    stop = (index + 1) * group_size
                    getattr(layer, name)[start:stop] = value

        clamp_directory = ROOT / "icons" / "adlif"
        with tempfile.TemporaryDirectory(
            prefix=".synthetic-clamp-", dir=clamp_directory
        ) as directory:
            checkpoint = Path(directory) / "out_of_range_checkpoint.pth"
            torch.save(
                {
                    "state_dict": synthetic.state_dict(),
                    "synthetic_values": out_of_range_values,
                },
                checkpoint,
            )
            baseline = AdLIFReference(checkpoint, checkpoint_stability=False)
            stimulus = torch.tensor(
                [
                    8, -5, 2, 3, 8, -5, -1, 3, 3, 0,
                    -2, -5, 5, 3, 1, -3, -1, 1, -5, 2,
                    -2, 8, 1, 2, 2, 0, 0, 3, -2, 0,
                    1, -2, 3, -1, 3, 8, 2, -5, 8, -5,
                ],
                dtype=torch.float64,
            )
            affine = stimulus[None, :, None].expand(2, -1, N_HIDDEN).clone()
            expected = self._cell_from_affine(affine, baseline.hidden[0])

            original_layer = copy.deepcopy(baseline.original_model.snn[0]).to(
                dtype=torch.float64
            ).eval()
            original_layer.spike_fct = lambda value: value.gt(0).to(value.dtype)

            def zeros_rand(*size, **kwargs):
                shape = (
                    size[0]
                    if len(size) == 1 and isinstance(size[0], tuple)
                    else size
                )
                return torch.zeros(
                    shape,
                    dtype=kwargs.get("dtype", torch.get_default_dtype()),
                    device=kwargs.get("device", "cpu"),
                )

            with torch.inference_mode(), mock.patch.object(
                torch, "rand", zeros_rand
            ):
                original = original_layer._adlif_cell(affine)
            baseline_mismatches = int((expected != original).sum())
            mutations = {}
            for name in out_of_range_values:
                mutated = AdLIFReference(
                    checkpoint,
                    clamp_mutations=frozenset({name}),
                    checkpoint_stability=False,
                )
                observed = self._cell_from_affine(affine, mutated.hidden[0])
                mismatches = int((expected != observed).sum())
                mutations[f"drop_{name}_clamp"] = {
                    "mismatches": mismatches,
                    "caught": mismatches > 0,
                }

        return {
            "synthetic_checkpoint_values": out_of_range_values,
            "samples": affine.shape[0],
            "timesteps": affine.shape[1],
            "baseline_original_mismatches": baseline_mismatches,
            "baseline_matches_original": baseline_mismatches == 0,
            "mutations": mutations,
            "pass": baseline_mismatches == 0
            and all(result["caught"] for result in mutations.values()),
        }

    def original_readout_check(
        self, dataset: SHDDataset, samples: int = 20
    ) -> dict[str, object]:
        """Compare zero-init readout dynamics with the pinned ReadoutLayer."""
        if samples < 20:
            raise ValueError(
                "original readout comparison requires at least 20 samples"
            )
        x, _ = dataset.batch(range(samples))
        expected_output, hidden = self.forward(x, arithmetic="double")
        original = copy.deepcopy(self.original_model.snn[2]).to(
            dtype=torch.float64
        ).eval()
        folded = self.readout["folded"]
        assert isinstance(folded, FoldedLayer)
        affine = F.linear(hidden[-1], folded.weight, folded.bias)

        def zeros_rand(*size, **kwargs):
            shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
            return torch.zeros(
                shape,
                dtype=kwargs.get("dtype", torch.get_default_dtype()),
                device=kwargs.get("device", "cpu"),
            )

        with torch.inference_mode(), mock.patch.object(torch, "rand", zeros_rand):
            actual_output = original._readout_cell(affine)
        difference = torch.abs(expected_output - actual_output)
        return {
            "samples": samples,
            "max_abs_diff": float(difference.max()),
            "argmax_matches": int(
                (
                    torch.argmax(expected_output, dim=1)
                    == torch.argmax(actual_output, dim=1)
                ).sum()
            ),
            "argmax_total": samples,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--bn-check", action="store_true")
    parser.add_argument("--original-check", action="store_true")
    parser.add_argument("--clamp-check", action="store_true")
    parser.add_argument("--readout-check", action="store_true")
    parser.add_argument("--state-diagnostics", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--state-magnitude-bound",
        type=float,
        default=CHECKPOINT_STATE_MAGNITUDE_BOUND,
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    require_checkpoint_run_json(args.checkpoint, args.run_json)
    model = AdLIFReference(args.checkpoint)
    report: dict[str, object] = {"model": model.metadata()}
    if args.bn_check:
        report["bn_fold_max_abs_diff"] = model.bn_fold_max_abs_diff()
    if args.original_check:
        report["original_class_zero_init"] = model.original_spike_check(
            SHDDataset(SHD_TEST), args.samples
        )
    if args.clamp_check:
        report["synthetic_checkpoint_clamp_check"] = model.synthetic_clamp_check()
    if args.readout_check:
        report["original_class_zero_init_readout"] = model.original_readout_check(
            SHDDataset(SHD_TEST), args.samples
        )
    if args.state_diagnostics:
        if args.start < 0 or args.samples <= 0:
            raise ValueError("--start must be nonnegative and --samples positive")
        dataset = SHDDataset(SHD_TEST)
        stop = args.start + args.samples
        if stop > len(dataset):
            raise ValueError("requested state diagnostic range exceeds the dataset")
        samples, _ = dataset.batch(range(args.start, stop))
        report["state_magnitude"] = model.state_magnitude_report(
            samples,
            sample_start=args.start,
            bound=args.state_magnitude_bound,
        )
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    if args.clamp_check and not report["synthetic_checkpoint_clamp_check"]["pass"]:
        raise SystemExit("synthetic checkpoint clamp mutation check failed")


if __name__ == "__main__":
    main()
