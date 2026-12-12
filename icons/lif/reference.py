#!/usr/bin/env python3
"""Deterministic float64 and fixed-point reference for pinned LIFLayer.

Without ``--checkpoint`` the pinned class is initialized with a fixed seed and
its BatchNorm running statistics are calibrated on the first 256 SHD training
samples. Trained checkpoints use model- and calibration-derived fixed-point
integer widths through :meth:`LIFReference.auto_fixed_point_config`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from spike_metrics import SpikeMetricAccumulator, combined_metrics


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
BN_EPS = 1.0e-5
MODEL_SEED = 1729
CALIBRATION_SAMPLES = 256
CALIBRATION_BATCH_SIZE = 64
AUTORANGE_CALIBRATION_SAMPLES = 64
AUTORANGE_CALIBRATION_BATCH_SIZE = 16
DEFAULT_STATE_INT_BITS = 4
DEFAULT_ALPHA_INT_BITS = 0
DEFAULT_BIAS_INT_BITS = 2
ALPHA_MIN = math.exp(-1.0 / 5.0)
ALPHA_MAX = math.exp(-1.0 / 25.0)


def _load_shared_dataset_class():
    module_path = ROOT / "icons" / "reference.py"
    name = "_icons_shared_reference"
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared helper: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.SHDDataset


SHDDataset = _load_shared_dataset_class()


def _load_pinned_module():
    module_path = PINNED_REPOSITORY / "models" / "snns.py"
    name = "_pinned_lif_snns"
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pinned model module: {module_path}")

    remove_stub = False
    try:
        import einops  # noqa: F401
    except ImportError:
        stub = types.ModuleType("einops")

        def unavailable(*_args, **_kwargs):
            raise RuntimeError("einops is unavailable for this unused LIF path")

        stub.rearrange = unavailable
        stub.repeat = unavailable
        sys.modules["einops"] = stub
        remove_stub = True
    try:
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        if remove_stub:
            del sys.modules["einops"]
    return module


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
    alpha_int_bits: int = DEFAULT_ALPHA_INT_BITS
    bias_int_bits: int = DEFAULT_BIAS_INT_BITS
    u_bits: int | None = None
    alpha_bits: int | None = None
    bias_bits: int | None = None

    def formats(self) -> dict[str, FixedFormat]:
        return {
            "state": FixedFormat(self.u_bits or self.state_bits, self.state_int_bits),
            "alpha": FixedFormat(self.alpha_bits or self.param_bits, self.alpha_int_bits),
            "bias": FixedFormat(self.bias_bits or self.param_bits, self.bias_int_bits),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "state_bits": self.state_bits,
            "param_bits": self.param_bits,
            "formats": {
                name: fmt.as_dict() for name, fmt in self.formats().items()
            },
        }


def integer_bits_with_headroom(maximum_absolute_value: float) -> int:
    """Return magnitude integer bits for a signed format plus one headroom bit."""
    if not math.isfinite(maximum_absolute_value) or maximum_absolute_value < 0.0:
        raise ValueError("maximum absolute value must be finite and nonnegative")
    if maximum_absolute_value == 0.0:
        return 0
    return max(0, math.ceil(math.log2(maximum_absolute_value)) + 1)


@dataclass
class FoldedLayer:
    weight: torch.Tensor
    bias: torch.Tensor


def fold_batch_norm(
    weight: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = BN_EPS,
) -> FoldedLayer:
    scale = gamma / torch.sqrt(running_var + eps)
    return FoldedLayer(scale[:, None] * weight, beta - scale * running_mean)


class LIFReference:
    """Pinned LIF model plus independent zero-init hardware reference."""

    def __init__(
        self,
        checkpoint: Path | None = None,
        seed: int = MODEL_SEED,
    ):
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.seed = seed
        self.original_model = self._build_original_model()
        if self.checkpoint is None:
            self._calibrate_batch_norm()
            self.model_source = "fixed-seed random init; BN calibrated on 256 SHD train samples"
        else:
            self.checkpoint_sha256 = hashlib.sha256(
                self.checkpoint.read_bytes()
            ).hexdigest()
            payload = torch.load(
                self.checkpoint, map_location="cpu", weights_only=True
            )
            if isinstance(payload, dict) and "state_dict" in payload:
                payload = payload["state_dict"]
            self.original_model.load_state_dict(payload, strict=True)
            self.model_source = f"checkpoint {self.checkpoint}"
        self.original_model.to(device="cpu", dtype=torch.float64).eval()
        self._extract_layers()

    def _build_original_model(self) -> torch.nn.Module:
        pinned = _load_pinned_module()
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        torch.manual_seed(self.seed)
        try:
            model = pinned.SNN(
                input_shape=(1, None, N_INPUTS),
                layer_sizes=[N_HIDDEN, N_HIDDEN, N_CLASSES],
                neuron_type="LIF",
                dropout=0.1,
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
        for module in self.original_model.modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                module.reset_running_stats()
                module.momentum = None
        self.original_model.train()
        torch.manual_seed(self.seed + 1)
        with torch.inference_mode():
            for start in range(0, CALIBRATION_SAMPLES, CALIBRATION_BATCH_SIZE):
                stop = min(start + CALIBRATION_BATCH_SIZE, CALIBRATION_SAMPLES)
                samples, _ = dataset.batch(range(start, stop))
                self.original_model(samples.to(dtype=torch.float32))
        self.original_model.eval()

    def _extract_layers(self) -> None:
        self.hidden: list[dict[str, torch.Tensor | FoldedLayer]] = []
        for layer in self.original_model.snn[:2]:
            folded = fold_batch_norm(
                layer.W.weight.detach(),
                layer.norm.running_mean.detach(),
                layer.norm.running_var.detach(),
                layer.norm.weight.detach(),
                layer.norm.bias.detach(),
            )
            self.hidden.append(
                {
                    "folded": folded,
                    "alpha": torch.clamp(
                        layer.alpha.detach(), min=ALPHA_MIN, max=ALPHA_MAX
                    ),
                }
            )
        readout = self.original_model.snn[2]
        self.readout = {
            "folded": fold_batch_norm(
                readout.W.weight.detach(),
                readout.norm.running_mean.detach(),
                readout.norm.running_var.detach(),
                readout.norm.weight.detach(),
                readout.norm.bias.detach(),
            ),
            "alpha": torch.clamp(
                readout.alpha.detach(), min=ALPHA_MIN, max=ALPHA_MAX
            ),
        }

    def bn_fold_max_abs_diff(self, seed: int = 9) -> float:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        maximum = 0.0
        layers = [*self.hidden, self.readout]
        for original, extracted in zip(self.original_model.snn, layers):
            folded = extracted["folded"]
            assert isinstance(folded, FoldedLayer)
            x = torch.randn(
                (3, 7, original.W.weight.shape[1]),
                dtype=torch.float64,
                generator=generator,
            )
            linear = F.linear(x, original.W.weight)
            unfolded = F.batch_norm(
                linear.reshape(-1, original.W.weight.shape[0]),
                original.norm.running_mean,
                original.norm.running_var,
                original.norm.weight,
                original.norm.bias,
                training=False,
                momentum=0.0,
                eps=BN_EPS,
            ).reshape_as(linear)
            folded_output = F.linear(x, folded.weight, folded.bias)
            maximum = max(
                maximum,
                float(torch.max(torch.abs(unfolded - folded_output)).detach()),
            )
        return maximum

    @staticmethod
    def _linear(
        x: torch.Tensor, weight: torch.Tensor, sequential: bool
    ) -> torch.Tensor:
        if not sequential:
            return F.linear(x, weight)
        result = torch.zeros(
            (*x.shape[:-1], weight.shape[0]), dtype=torch.float64
        )
        for source in range(weight.shape[1]):
            result += x[..., source, None] * weight[:, source]
        return result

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

    def _double_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        sequential: bool,
        drop_reset: bool,
    ) -> torch.Tensor:
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential) + folded.bias
        alpha = layer["alpha"]
        assert isinstance(alpha, torch.Tensor)
        potential = torch.zeros(
            (x.shape[0], folded.weight.shape[0]), dtype=torch.float64
        )
        spike = torch.zeros_like(potential, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = 0.0 if drop_reset else spike.to(torch.float64)
            potential = alpha * (potential - reset) + (
                1.0 - alpha
            ) * current[:, timestep, :]
            spike = potential > 1.0
            spikes.append(spike.to(torch.float64))
        return torch.stack(spikes, dim=1)

    def _calibration_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        maxima: dict[str, float | None],
    ) -> torch.Tensor:
        """Run one float64 layer while collecting hardware-value extrema."""
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential=True)
        drive = current + folded.bias
        maxima["summed_input"] = max(
            float(maxima["summed_input"]), float(torch.max(torch.abs(current)))
        )
        maxima["drive"] = max(
            float(maxima["drive"]), float(torch.max(torch.abs(drive)))
        )
        alpha = layer["alpha"]
        assert isinstance(alpha, torch.Tensor)
        potential = torch.zeros(
            (x.shape[0], folded.weight.shape[0]), dtype=torch.float64
        )
        spike = torch.zeros_like(potential, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = potential - spike.to(torch.float64)
            potential = alpha * reset + (1.0 - alpha) * drive[:, timestep, :]
            maxima["state"] = max(
                float(maxima["state"]),
                float(torch.max(torch.abs(reset))),
                float(torch.max(torch.abs(potential))),
            )
            spike = potential > 1.0
            spikes.append(spike.to(torch.float64))
        return torch.stack(spikes, dim=1)

    def auto_fixed_point_config(
        self,
        dataset,
        state_bits: int = 32,
        param_bits: int = 24,
        calibration_samples: int = AUTORANGE_CALIBRATION_SAMPLES,
        calibration_batch_size: int = AUTORANGE_CALIBRATION_BATCH_SIZE,
    ) -> tuple[FixedPointConfig, dict[str, object]]:
        """Choose fixed formats from parameters and an SHD TRAIN calibration."""
        if calibration_samples < AUTORANGE_CALIBRATION_SAMPLES:
            raise ValueError(
                "autorange requires at least "
                f"{AUTORANGE_CALIBRATION_SAMPLES} SHD training samples"
            )
        if calibration_samples > len(dataset):
            raise ValueError("autorange calibration exceeds the dataset")
        if calibration_batch_size <= 0:
            raise ValueError("autorange calibration batch size must be positive")

        biases = []
        alphas = []
        for layer in self.hidden:
            folded = layer["folded"]
            alpha = layer["alpha"]
            assert isinstance(folded, FoldedLayer)
            assert isinstance(alpha, torch.Tensor)
            biases.append(folded.bias)
            alphas.append(alpha)
        maxima: dict[str, float | None] = {
            "state": 0.0,
            "decay_parameters": float(
                torch.max(torch.abs(torch.cat(alphas)))
            ),
            "gain_parameters": None,
            "bias": float(torch.max(torch.abs(torch.cat(biases)))),
            "summed_input": 0.0,
            "drive": 0.0,
        }
        with torch.inference_mode():
            for start in range(0, calibration_samples, calibration_batch_size):
                stop = min(start + calibration_batch_size, calibration_samples)
                x, _ = dataset.batch(range(start, stop))
                for layer in self.hidden:
                    x = self._calibration_hidden(x, layer, maxima)

        state_maximum = max(
            float(maxima[name]) for name in ("state", "summed_input", "drive")
        )
        state_integer_bits = integer_bits_with_headroom(state_maximum)
        alpha_integer_bits = integer_bits_with_headroom(
            float(maxima["decay_parameters"])
        )
        bias_integer_bits = integer_bits_with_headroom(float(maxima["bias"]))
        config = FixedPointConfig(
            state_bits=state_bits,
            param_bits=param_bits,
            state_int_bits=state_integer_bits,
            alpha_int_bits=alpha_integer_bits,
            bias_int_bits=bias_integer_bits,
        )
        # Constructing the formats validates that every derived integer width
        # leaves a sign bit within the requested total width.
        config.formats()
        selection = {
            "strategy": "auto",
            "rule": (
                "ceil(log2(max_abs)) + 1 magnitude headroom bit; one "
                "additional sign bit"
            ),
            "calibration_dataset": str(getattr(dataset, "path", SHD_TRAIN)),
            "calibration_split": "SHD TRAIN",
            "calibration_sample_start": 0,
            "calibration_sample_count": calibration_samples,
            "calibration_batch_size": calibration_batch_size,
            "measured_max_abs": maxima,
            "shared_format_classes": {
                "state": ["state", "summed_input", "drive"],
                "decay_parameters": ["decay_parameters"],
                "gain_parameters": [],
                "bias": ["bias"],
            },
            "gain_parameters_status": "not applicable to LIF",
            "chosen_integer_magnitude_bits": {
                "state": state_integer_bits,
                "decay_parameters": alpha_integer_bits,
                "gain_parameters": None,
                "bias": bias_integer_bits,
                "summed_input": state_integer_bits,
                "drive": state_integer_bits,
            },
            "chosen_config": config.as_dict(),
        }
        return config, selection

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
        state_fmt = formats["state"]
        alpha_fmt = formats["alpha"]
        bias_fmt = formats["bias"]
        prefix = f"layer{layer_index}"
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        alpha_value = layer["alpha"]
        assert isinstance(alpha_value, torch.Tensor)
        alpha = self._quantize(
            alpha_value, alpha_fmt, stats, f"{prefix}_alpha"
        )
        complement = alpha_fmt.scale - alpha
        bias = self._quantize(
            folded.bias, bias_fmt, stats, f"{prefix}_bias"
        )
        bias_state = self._saturate(
            self._round_divide(bias * state_fmt.scale, bias_fmt.scale),
            state_fmt,
            stats,
            f"{prefix}_bias_to_state",
        )
        potential = torch.zeros(
            (x.shape[0], folded.weight.shape[0]), dtype=torch.int64
        )
        spike = torch.zeros_like(potential, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = self._saturate(
                potential - spike.to(torch.int64) * state_fmt.scale,
                state_fmt,
                stats,
                f"{prefix}_reset",
            )
            input_fixed = self._quantize(
                current[:, timestep, :],
                state_fmt,
                stats,
                f"{prefix}_input",
            )
            drive = self._saturate(
                input_fixed + bias_state,
                state_fmt,
                stats,
                f"{prefix}_drive",
            )
            leak = self._saturate(
                self._round_divide(alpha * reset, alpha_fmt.scale),
                state_fmt,
                stats,
                f"{prefix}_leak",
            )
            injected = self._saturate(
                self._round_divide(complement * drive, alpha_fmt.scale),
                state_fmt,
                stats,
                f"{prefix}_injected",
            )
            potential = self._saturate(
                leak + injected,
                state_fmt,
                stats,
                f"{prefix}_potential",
            )
            spike = potential > state_fmt.scale
            spikes.append(spike.to(torch.float64))
        return torch.stack(spikes, dim=1)

    def apply_readout(self, spikes: torch.Tensor) -> torch.Tensor:
        folded = self.readout["folded"]
        alpha = self.readout["alpha"]
        assert isinstance(folded, FoldedLayer)
        assert isinstance(alpha, torch.Tensor)
        current = F.linear(spikes, folded.weight, folded.bias)
        potential = torch.zeros(
            (spikes.shape[0], folded.weight.shape[0]), dtype=torch.float64
        )
        output = torch.zeros_like(potential)
        for timestep in range(spikes.shape[1]):
            potential = alpha * potential + (1.0 - alpha) * current[:, timestep]
            output += F.softmax(potential, dim=1)
        return output

    def forward(
        self,
        x: torch.Tensor,
        arithmetic: str = "double",
        fixed_config: FixedPointConfig | None = None,
        fixed_stats: dict[str, int] | None = None,
        sequential: bool = False,
        drop_reset: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if arithmetic not in {"double", "fixed"}:
            raise ValueError("arithmetic must be double or fixed")
        config = fixed_config or FixedPointConfig()
        hidden = []
        for layer_index, layer in enumerate(self.hidden):
            if arithmetic == "fixed":
                x = self._fixed_hidden(
                    x,
                    layer,
                    config,
                    sequential,
                    fixed_stats,
                    layer_index,
                )
            else:
                x = self._double_hidden(x, layer, sequential, drop_reset)
            hidden.append(x)
        return self.apply_readout(x), hidden

    def original_spike_check(
        self, samples: torch.Tensor
    ) -> dict[str, object]:
        """Compare against unmodified pinned LIFLayer code with rand -> zero."""
        original_rand = torch.rand

        def zero_rand(*args, **kwargs):
            return torch.zeros(*args, **kwargs)

        try:
            torch.rand = zero_rand
            with torch.inference_mode():
                original_hidden = []
                x = samples
                for layer in self.original_model.snn[:2]:
                    current = layer.W(x)
                    current = layer.norm(
                        current.reshape(-1, current.shape[2])
                    ).reshape_as(current)
                    x = layer._lif_cell(current).to(dtype=torch.float64)
                    original_hidden.append(x)
        finally:
            torch.rand = original_rand
        _, reference = self.forward(samples, arithmetic="double")
        metrics = [SpikeMetricAccumulator(), SpikeMetricAccumulator()]
        for metric, expected, observed in zip(metrics, reference, original_hidden):
            metric.update(expected, observed)
        layer_metrics = [metric.as_dict() for metric in metrics]
        combined = combined_metrics(metrics)
        return {
            "matches": combined["matches"],
            "total": combined["total"],
            "agreement_percent": combined["agreement_percent"],
            "layer_spike_metrics": layer_metrics,
            "combined_spike_metrics": combined,
        }

    def original_readout_check(
        self, spikes: torch.Tensor
    ) -> dict[str, int | float | bool]:
        """Compare the folded zero-init readout with the pinned class readout."""
        original_rand = torch.rand

        def zero_rand(*args, **kwargs):
            return torch.zeros(*args, **kwargs)

        try:
            torch.rand = zero_rand
            with torch.inference_mode():
                original = self.original_model.snn[2](spikes)
        finally:
            torch.rand = original_rand
        reference = self.apply_readout(spikes)
        absolute = torch.abs(original - reference)
        argmax_matches = int(
            (torch.argmax(original, dim=1) == torch.argmax(reference, dim=1)).sum()
        )
        return {
            "samples": spikes.shape[0],
            "output_values": original.numel(),
            "max_abs_diff": float(absolute.max()),
            "allclose_atol_1e_9": bool(
                torch.allclose(original, reference, rtol=0.0, atol=1.0e-9)
            ),
            "argmax_matches": argmax_matches,
            "argmax_total": spikes.shape[0],
        }

    def trained_checkpoint_gate(
        self,
        dataset,
        run_json: Path,
        batch_size: int,
        readout_samples: int,
    ) -> dict[str, object]:
        """Run full-test zero-init accuracy and the pinned readout comparison."""
        if self.checkpoint is None:
            raise ValueError("trained checkpoint gate requires --checkpoint")
        if readout_samples < 20:
            raise ValueError(
                "trained checkpoint readout comparison requires >=20 samples"
            )
        if batch_size <= 0:
            raise ValueError("trained checkpoint batch size must be positive")
        training_accuracy, training_key = load_training_test_accuracy(run_json)
        normalized_training_accuracy = (
            training_accuracy / 100.0 if training_accuracy > 1.0 else training_accuracy
        )
        correct = 0
        readout_checked = 0
        readout_max_abs_diff = 0.0
        readout_argmax_matches = 0
        readout_allclose = True
        with torch.inference_mode():
            for start in range(0, len(dataset), batch_size):
                stop = min(start + batch_size, len(dataset))
                samples, labels = dataset.batch(range(start, stop))
                output, hidden = self.forward(samples)
                correct += int((torch.argmax(output, dim=1) == labels).sum())
                remaining = readout_samples - readout_checked
                if remaining > 0:
                    check_count = min(remaining, stop - start)
                    check = self.original_readout_check(hidden[-1][:check_count])
                    readout_checked += check_count
                    readout_max_abs_diff = max(
                        readout_max_abs_diff, float(check["max_abs_diff"])
                    )
                    readout_argmax_matches += int(check["argmax_matches"])
                    readout_allclose = readout_allclose and bool(
                        check["allclose_atol_1e_9"]
                    )
        zero_init_accuracy = correct / len(dataset)
        readout_gate = (
            readout_checked >= 20
            and readout_allclose
            and readout_argmax_matches == readout_checked
        )
        return {
            "checkpoint": str(self.checkpoint),
            "run_json": str(run_json),
            "training_test_acc_key": training_key,
            "training_test_acc_raw": training_accuracy,
            "training_test_accuracy_fraction": normalized_training_accuracy,
            "zero_init_float64_test_correct": correct,
            "zero_init_float64_test_total": len(dataset),
            "zero_init_float64_test_accuracy": zero_init_accuracy,
            "zero_minus_training_accuracy": (
                zero_init_accuracy - normalized_training_accuracy
            ),
            "initialization_explanation": (
                "The reference forces hidden and readout state to zero; the original "
                "training evaluation initializes those states with torch.rand."
            ),
            "original_class_readout": {
                "samples": readout_checked,
                "max_abs_diff": readout_max_abs_diff,
                "allclose_atol_1e_9": readout_allclose,
                "argmax_matches": readout_argmax_matches,
                "argmax_total": readout_checked,
            },
            "gate_pass": readout_gate,
        }

    def parameter_extrema(self) -> dict[str, float]:
        biases = []
        alphas = []
        for layer in self.hidden:
            folded = layer["folded"]
            assert isinstance(folded, FoldedLayer)
            biases.append(folded.bias)
            alpha = layer["alpha"]
            assert isinstance(alpha, torch.Tensor)
            alphas.append(alpha)
        all_biases = torch.cat(biases)
        all_alphas = torch.cat(alphas)
        return {
            "bias_min": float(all_biases.min()),
            "bias_max": float(all_biases.max()),
            "alpha_min": float(all_alphas.min()),
            "alpha_max": float(all_alphas.max()),
        }


def batches(indices: Iterable[int], batch_size: int):
    indices = list(indices)
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def load_training_test_accuracy(run_json: Path) -> tuple[float, str]:
    """Find one unambiguous training test-accuracy value in ``run.json``."""
    payload = json.loads(Path(run_json).read_text(encoding="utf-8"))
    accepted = {"test_acc", "test acc", "test_accuracy", "test accuracy"}
    found: list[tuple[str, float]] = []

    def visit(value, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                if key.lower() in accepted and isinstance(child, (int, float)):
                    found.append((child_path, float(child)))
                visit(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    visit(payload, "")
    unique = {(path, value) for path, value in found}
    values = {value for _, value in unique}
    if not unique:
        raise ValueError(f"no test_acc value found in {run_json}")
    if len(values) != 1:
        rendered = ", ".join(f"{path}={value}" for path, value in sorted(unique))
        raise ValueError(f"ambiguous test_acc values in {run_json}: {rendered}")
    path, value = sorted(unique)[0]
    return value, path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    parser.add_argument(
        "--format",
        dest="format_mode",
        choices=("auto", "manual"),
        help="default: auto with --checkpoint, manual otherwise",
    )
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--alpha-int-bits", type=int, default=DEFAULT_ALPHA_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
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
    parser.add_argument("--bn-check", action="store_true")
    parser.add_argument("--original-check", action="store_true")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--trained-gate", action="store_true")
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--readout-samples", type=int, default=20)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    model = LIFReference(args.checkpoint, args.seed)
    report: dict[str, object] = {
        "model_source": model.model_source,
        "checkpoint_sha256": getattr(model, "checkpoint_sha256", None),
        "seed": args.seed,
        "parameter_extrema": model.parameter_extrema(),
    }
    format_mode = args.format_mode or (
        "auto" if args.checkpoint is not None else "manual"
    )
    if format_mode == "auto":
        _, report["format_selection"] = model.auto_fixed_point_config(
            SHDDataset(SHD_TRAIN),
            state_bits=args.state_bits,
            param_bits=args.param_bits,
            calibration_samples=args.calibration_samples,
            calibration_batch_size=args.calibration_batch_size,
        )
    else:
        manual_config = FixedPointConfig(
            state_bits=args.state_bits,
            param_bits=args.param_bits,
            state_int_bits=args.state_int_bits,
            alpha_int_bits=args.alpha_int_bits,
            bias_int_bits=args.bias_int_bits,
        )
        manual_config.formats()
        report["format_selection"] = {
            "strategy": "manual",
            "measured_max_abs": None,
            "chosen_config": manual_config.as_dict(),
        }
    if args.bn_check:
        report["bn_fold_max_abs_diff"] = model.bn_fold_max_abs_diff()
    if args.original_check:
        dataset = SHDDataset(SHD_TEST)
        samples, _ = dataset.batch(range(args.samples))
        report["original_zero_init_spikes"] = model.original_spike_check(
            samples.to(dtype=torch.float64)
        )
    if args.trained_gate:
        if args.run_json is None:
            parser.error("--trained-gate requires --run-json")
        dataset = SHDDataset(SHD_TEST)
        report["trained_checkpoint_gate"] = model.trained_checkpoint_gate(
            dataset, args.run_json, args.batch_size, args.readout_samples
        )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.trained_gate and not report["trained_checkpoint_gate"]["gate_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
