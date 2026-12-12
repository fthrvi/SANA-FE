#!/usr/bin/env python3
"""Float64 and fixed-point reference for the pinned snns.py SiLIFLayer."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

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
BN_EPS = 1.0e-5
DEFAULT_SEED = 20261024
DEFAULT_BN_SAMPLES = 256
DEFAULT_STATE_INT_BITS = 8
DEFAULT_DECAY_INT_BITS = 0
DEFAULT_A_INT_BITS = 0
DEFAULT_B_INT_BITS = 1
DEFAULT_BIAS_INT_BITS = 4
DEFAULT_DRIVE_INT_BITS = 8
DEFAULT_AUTORANGE_SAMPLES = 64
DEFAULT_AUTORANGE_BATCH_SIZE = 8


def _load_parent_helpers():
    path = ROOT / "icons" / "reference.py"
    spec = importlib.util.spec_from_file_location("_csilif_reference_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared reference helpers: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_helpers = _load_parent_helpers()
SHDDataset = _helpers.SHDDataset


@dataclass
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
            raise ValueError("magnitude integer bits must be in [0, width - 1]")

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
    decay_int_bits: int = DEFAULT_DECAY_INT_BITS
    a_int_bits: int = DEFAULT_A_INT_BITS
    b_int_bits: int = DEFAULT_B_INT_BITS
    bias_int_bits: int = DEFAULT_BIAS_INT_BITS
    drive_int_bits: int = DEFAULT_DRIVE_INT_BITS
    u_bits: int | None = None
    w_bits: int | None = None
    alpha_bits: int | None = None
    beta_bits: int | None = None
    a_bits: int | None = None
    b_bits: int | None = None
    bias_bits: int | None = None

    def formats(self) -> dict[str, FixedFormat]:
        return {
            "u": FixedFormat(self.u_bits or self.state_bits, self.state_int_bits),
            "w": FixedFormat(self.w_bits or self.state_bits, self.state_int_bits),
            "alpha": FixedFormat(self.alpha_bits or self.param_bits, self.decay_int_bits),
            "beta": FixedFormat(self.beta_bits or self.param_bits, self.decay_int_bits),
            "a": FixedFormat(self.a_bits or self.param_bits, self.a_int_bits),
            "b": FixedFormat(self.b_bits or self.param_bits, self.b_int_bits),
            "bias": FixedFormat(self.bias_bits or self.param_bits, self.bias_int_bits),
            "drive": FixedFormat(self.state_bits, self.drive_int_bits),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "state_bits": self.state_bits,
            "param_bits": self.param_bits,
            "formats": {name: fmt.as_dict() for name, fmt in self.formats().items()},
        }


def fold_batch_norm(layer: torch.nn.Module) -> FoldedLayer:
    scale = layer.norm.weight / torch.sqrt(layer.norm.running_var + layer.norm.eps)
    bias = layer.norm.bias - scale * layer.norm.running_mean
    if layer.W.bias is not None:
        bias = bias + scale * layer.W.bias
    return FoldedLayer(scale[:, None] * layer.W.weight, bias)


def _load_pinned_module():
    path = PINNED_REPOSITORY / "models" / "snns.py"
    spec = importlib.util.spec_from_file_location("_pinned_silif_snns", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pinned model module: {path}")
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


@contextmanager
def _zero_torch_rand():
    original = torch.rand

    def zeros(*args, **kwargs):
        return torch.zeros(*args, **kwargs)

    torch.rand = zeros
    try:
        yield
    finally:
        torch.rand = original


class SiLIFReference:
    """Pinned SiLIF network with deterministic calibrated random initialization."""

    def __init__(
        self,
        checkpoint: Path | None = None,
        seed: int = DEFAULT_SEED,
        bn_samples: int = DEFAULT_BN_SAMPLES,
    ):
        self.seed = seed
        self.bn_samples = bn_samples
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        torch.manual_seed(seed)
        module = _load_pinned_module()
        self.original_model = module.SNN(
            input_shape=(1, None, N_INPUTS),
            layer_sizes=[N_HIDDEN, N_HIDDEN, N_CLASSES],
            neuron_type="SiLIF",
            dropout=0.25,
            normalization="batchnorm",
            use_bias=False,
            bidirectional=False,
            use_readout_layer=True,
            extra_features={"dt_min": 0.01, "dt_max": 0.5},
        ).to(device="cpu", dtype=torch.float64)
        if self.checkpoint is None:
            self._calibrate_batch_norm()
            self.provenance = {
                "kind": "random_init_calibrated",
                "seed": seed,
                "bn_samples": bn_samples,
                "bn_dataset": str(SHD_TRAIN),
            }
        else:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.original_model.load_state_dict(state, strict=True)
            checkpoint_kind = (
                "random_init_calibrated_checkpoint"
                if self.checkpoint.name == "random_init_calibrated.pth"
                else "trained_checkpoint"
            )
            self.provenance = {"kind": checkpoint_kind, "path": str(self.checkpoint)}
            run_json = (
                self.checkpoint.parent.parent / "run.json"
                if self.checkpoint.parent.name == "checkpoints"
                else self.checkpoint.parent / "run.json"
            )
            if run_json.exists():
                run = json.loads(run_json.read_text(encoding="utf-8"))
                self.provenance.update(
                    {
                        "run_json": str(run_json),
                        "run_status": run.get("status"),
                        "best_valid_epoch": run.get("best_valid_epoch"),
                        "epochs_done": run.get("epochs_done"),
                    }
                )
        self.original_model.eval()
        self.hidden: list[dict[str, torch.Tensor | FoldedLayer]] = []
        for layer in self.original_model.snn[:2]:
            self.hidden.append(
                {
                    "folded": fold_batch_norm(layer),
                    "alpha": torch.exp(-torch.exp(layer.alpha) * torch.exp(layer.dt)),
                    "beta": torch.exp(-torch.exp(layer.beta) * torch.exp(layer.dt)),
                    "a": torch.clamp(layer.a, 0.0, 1.0),
                    "b": torch.clamp(layer.b, 0.0, 2.0),
                }
            )
        readout = self.original_model.snn[2]
        self.readout = {
            "folded": fold_batch_norm(readout),
            "alpha": torch.clamp(
                readout.alpha, min=math.exp(-1.0 / 5.0), max=math.exp(-1.0 / 25.0)
            ),
        }

    @staticmethod
    def _zero_hidden_layer(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        wx = layer.W(x)
        wx = layer.norm(wx.reshape(-1, wx.shape[-1])).reshape_as(wx)
        u = torch.zeros((x.shape[0], wx.shape[-1]), dtype=torch.float64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        alpha = torch.exp(-torch.exp(layer.alpha) * torch.exp(layer.dt))
        beta = torch.exp(-torch.exp(layer.beta) * torch.exp(layer.dt))
        a = torch.clamp(layer.a, 0.0, 1.0)
        b = torch.clamp(layer.b, 0.0, 2.0)
        spikes = []
        for timestep in range(x.shape[1]):
            w = beta * w + a * u + b * spike
            u = alpha * (u - spike) + (1.0 - alpha) * (wx[:, timestep, :] - w)
            spike = (u > 1.0).to(torch.float64)
            spikes.append(spike)
        return torch.stack(spikes, dim=1)

    @staticmethod
    def _set_bn_statistics(layer: torch.nn.Module, x: torch.Tensor) -> None:
        affine = layer.W(x)
        flattened = affine.reshape(-1, affine.shape[-1])
        layer.norm.running_mean.copy_(flattened.mean(dim=0))
        layer.norm.running_var.copy_(flattened.var(dim=0, unbiased=True))
        layer.norm.num_batches_tracked.fill_(1)

    def _calibrate_batch_norm(self) -> None:
        if self.bn_samples <= 0:
            raise ValueError("bn_samples must be positive")
        dataset = SHDDataset(SHD_TRAIN)
        if self.bn_samples > len(dataset):
            raise ValueError("bn_samples exceeds the SHD training set")
        x, _ = dataset.batch(range(self.bn_samples))
        x = x.to(dtype=torch.float64)
        self.original_model.eval()
        with torch.inference_mode():
            layer0, layer1, readout = self.original_model.snn
            self._set_bn_statistics(layer0, x)
            hidden0 = self._zero_hidden_layer(layer0, x)
            self._set_bn_statistics(layer1, hidden0)
            hidden1 = self._zero_hidden_layer(layer1, hidden0)
            self._set_bn_statistics(readout, hidden1)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.original_model.state_dict(), path)

    def parameter_extrema(self) -> dict[str, float]:
        values: dict[str, torch.Tensor] = {}
        for key in ("alpha", "beta", "a", "b"):
            values[key] = torch.cat([layer[key] for layer in self.hidden])
        biases = torch.cat([layer["folded"].bias for layer in self.hidden])
        result = {}
        for key, value in values.items():
            result[f"{key}_min"] = float(value.detach().min())
            result[f"{key}_max"] = float(value.detach().max())
        result["bias_min"] = float(biases.detach().min())
        result["bias_max"] = float(biases.detach().max())
        return result

    @staticmethod
    def _headroom_integer_bits(maximum_absolute_value: float) -> int:
        """Magnitude bits selected by AUTORANGE (the sign bit is separate)."""
        if not math.isfinite(maximum_absolute_value) or maximum_absolute_value < 0.0:
            raise ValueError("AUTORANGE maxima must be finite and non-negative")
        if maximum_absolute_value == 0.0:
            return 0
        return max(0, math.ceil(math.log2(maximum_absolute_value)) + 1)

    @staticmethod
    def _update_maximum(maxima: dict[str, float], key: str, value: torch.Tensor) -> None:
        if value.numel():
            maxima[key] = max(maxima.get(key, 0.0), float(torch.max(torch.abs(value))))

    def _calibration_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        layer_index: int,
        maxima: dict[str, float],
        detail: dict[str, float],
    ) -> torch.Tensor:
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential=True)
        prefix = f"layer{layer_index}"
        self._update_maximum(detail, f"{prefix}_summed_input", current)
        self._update_maximum(maxima, "drive", current)
        u = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.float64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        spikes = []
        for timestep in range(x.shape[1]):
            w = layer["beta"] * w + layer["a"] * u + layer["b"] * spike
            reset = u - spike
            input_bias = current[:, timestep, :] + folded.bias
            drive = input_bias - w
            u = layer["alpha"] * reset + (1.0 - layer["alpha"]) * drive
            spike = (u > 1.0).to(torch.float64)
            self._update_maximum(detail, f"{prefix}_u", u)
            self._update_maximum(detail, f"{prefix}_w", w)
            self._update_maximum(detail, f"{prefix}_input_plus_bias", input_bias)
            self._update_maximum(detail, f"{prefix}_drive", drive)
            self._update_maximum(maxima, "state", u)
            self._update_maximum(maxima, "state", w)
            self._update_maximum(maxima, "drive", input_bias)
            self._update_maximum(maxima, "drive", drive)
            spikes.append(spike)
        return torch.stack(spikes, dim=1)

    def autorange(
        self,
        samples: int = DEFAULT_AUTORANGE_SAMPLES,
        batch_size: int = DEFAULT_AUTORANGE_BATCH_SIZE,
        state_bits: int = 32,
        param_bits: int = 24,
    ) -> tuple[FixedPointConfig, dict[str, object]]:
        """Measure trained parameters and SHD-train dynamics, then select Q formats."""
        if samples < 64:
            raise ValueError("AUTORANGE requires at least 64 SHD training samples")
        if batch_size <= 0:
            raise ValueError("AUTORANGE batch size must be positive")
        dataset = SHDDataset(SHD_TRAIN)
        if samples > len(dataset):
            raise ValueError("AUTORANGE samples exceed the SHD training set")

        decay_values = torch.cat(
            [layer[key] for layer in self.hidden for key in ("alpha", "beta")]
        )
        gain_values = torch.cat(
            [layer[key] for layer in self.hidden for key in ("a", "b")]
        )
        bias_values = torch.cat([layer["folded"].bias for layer in self.hidden])
        maxima = {
            "state": 0.0,
            "decay": float(torch.max(torch.abs(decay_values)).detach()),
            "gain": float(torch.max(torch.abs(gain_values)).detach()),
            "bias": float(torch.max(torch.abs(bias_values)).detach()),
            "drive": 0.0,
        }
        detail: dict[str, float] = {}
        with torch.inference_mode():
            for start in range(0, samples, batch_size):
                stop = min(start + batch_size, samples)
                x, _ = dataset.batch(range(start, stop))
                x = x.to(dtype=torch.float64)
                for layer_index, layer in enumerate(self.hidden):
                    x = self._calibration_hidden(
                        x, layer, layer_index, maxima, detail
                    )

        integer_bits = {
            key: self._headroom_integer_bits(value) for key, value in maxima.items()
        }
        widths = {
            "state": state_bits,
            "drive": state_bits,
            "decay": param_bits,
            "gain": param_bits,
            "bias": param_bits,
        }
        for key, magnitude_bits in integer_bits.items():
            if magnitude_bits >= widths[key]:
                raise ValueError(
                    f"AUTORANGE {key} needs {magnitude_bits} magnitude integer bits "
                    f"plus sign, which does not fit width {widths[key]}"
                )
        config = FixedPointConfig(
            state_bits=state_bits,
            param_bits=param_bits,
            state_int_bits=integer_bits["state"],
            decay_int_bits=integer_bits["decay"],
            a_int_bits=integer_bits["gain"],
            b_int_bits=integer_bits["gain"],
            bias_int_bits=integer_bits["bias"],
            drive_int_bits=integer_bits["drive"],
        )
        formats = config.formats()
        class_formats = {
            "state": formats["u"].as_dict(),
            "decay": formats["alpha"].as_dict(),
            "gain": formats["a"].as_dict(),
            "bias": formats["bias"].as_dict(),
            "drive": formats["drive"].as_dict(),
        }
        report: dict[str, object] = {
            "method": "ceil(log2(max_abs)) + 1 magnitude headroom bit, plus sign",
            "dataset": str(SHD_TRAIN),
            "sample_start": 0,
            "sample_count": samples,
            "batch_size": batch_size,
            "sequential_synaptic_accumulation": True,
            "measured_max_abs": maxima,
            "measured_dynamic_detail_max_abs": detail,
            "selected_integer_magnitude_bits": integer_bits,
            "selected_formats": class_formats,
        }
        return config, report

    def bn_fold_max_abs_diff(self, seed: int = 9) -> float:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        maximum = 0.0
        for layer in self.original_model.snn:
            x = torch.randn((3, 7, layer.W.weight.shape[1]), generator=generator)
            linear = layer.W(x)
            unfolded = F.batch_norm(
                linear.reshape(-1, linear.shape[-1]),
                layer.norm.running_mean,
                layer.norm.running_var,
                layer.norm.weight,
                layer.norm.bias,
                training=False,
                momentum=0.0,
                eps=layer.norm.eps,
            ).reshape_as(linear)
            folded = fold_batch_norm(layer)
            maximum = max(
                maximum,
                float(
                    torch.max(
                        torch.abs(unfolded - F.linear(x, folded.weight, folded.bias))
                    ).detach()
                ),
            )
        return maximum

    @staticmethod
    def _linear(x: torch.Tensor, weight: torch.Tensor, sequential: bool) -> torch.Tensor:
        if not sequential:
            return F.linear(x, weight)
        output = torch.zeros((*x.shape[:-1], weight.shape[0]), dtype=torch.float64)
        for source in range(weight.shape[1]):
            output += x[..., source, None] * weight[:, source]
        return output

    def _double_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        sequential: bool,
        mutation: str | None,
    ) -> torch.Tensor:
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        u = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.float64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        spikes = []
        for timestep in range(x.shape[1]):
            w = layer["beta"] * w + layer["a"] * u + layer["b"] * spike
            reset = u if mutation == "drop_reset" else u - spike
            u = layer["alpha"] * reset + (1.0 - layer["alpha"]) * (
                current[:, timestep, :] + folded.bias - w
            )
            spike = (u > 1.0).to(torch.float64)
            spikes.append(spike)
        return torch.stack(spikes, dim=1)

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

    def _multiply(
        self,
        parameter: torch.Tensor,
        state: torch.Tensor,
        parameter_format: FixedFormat,
        state_format: FixedFormat,
        stats: dict[str, int] | None,
        key: str,
    ) -> torch.Tensor:
        return self._saturate(
            self._round_divide(parameter * state, parameter_format.scale),
            state_format,
            stats,
            key,
        )

    def _parameter_to_state(
        self,
        parameter: torch.Tensor,
        parameter_format: FixedFormat,
        state_format: FixedFormat,
        stats: dict[str, int] | None,
        key: str,
    ) -> torch.Tensor:
        return self._saturate(
            self._round_divide(parameter * state_format.scale, parameter_format.scale),
            state_format,
            stats,
            key,
        )

    def _convert_format(
        self,
        value: torch.Tensor,
        source_format: FixedFormat,
        target_format: FixedFormat,
        stats: dict[str, int] | None,
        key: str,
    ) -> torch.Tensor:
        fractional_shift = source_format.fractional_bits - target_format.fractional_bits
        if fractional_shift >= 0:
            converted = self._round_divide(value, 1 << fractional_shift)
        else:
            converted = value * (1 << -fractional_shift)
        return self._saturate(converted, target_format, stats, key)

    def _multiply_to_format(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_format: FixedFormat,
        right_format: FixedFormat,
        target_format: FixedFormat,
        stats: dict[str, int] | None,
        key: str,
    ) -> torch.Tensor:
        source_fractional_bits = (
            left_format.fractional_bits + right_format.fractional_bits
        )
        fractional_shift = source_fractional_bits - target_format.fractional_bits
        product = left * right
        if fractional_shift >= 0:
            converted = self._round_divide(product, 1 << fractional_shift)
        else:
            converted = product * (1 << -fractional_shift)
        return self._saturate(converted, target_format, stats, key)

    def _fixed_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        config: FixedPointConfig,
        sequential: bool,
        stats: dict[str, int] | None,
        layer_index: int,
        mutation: str | None,
    ) -> torch.Tensor:
        formats = config.formats()
        u_format = formats["u"]
        w_format = formats["w"]
        alpha_format = formats["alpha"]
        beta_format = formats["beta"]
        a_format = formats["a"]
        b_format = formats["b"]
        bias_format = formats["bias"]
        drive_format = formats["drive"]
        prefix = f"layer{layer_index}"
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        alpha = self._quantize(layer["alpha"], alpha_format, stats, f"{prefix}_alpha")
        beta = self._quantize(layer["beta"], beta_format, stats, f"{prefix}_beta")
        a = self._quantize(layer["a"], a_format, stats, f"{prefix}_a")
        b = self._quantize(layer["b"], b_format, stats, f"{prefix}_b")
        bias = self._quantize(folded.bias, bias_format, stats, f"{prefix}_bias")
        bias_drive = self._convert_format(
            bias, bias_format, drive_format, stats, f"{prefix}_bias_to_drive"
        )
        u = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.int64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            w_beta = self._multiply_to_format(beta, w, beta_format, w_format, w_format, stats, f"{prefix}_w_beta")
            w_a = self._multiply_to_format(a, u, a_format, u_format, w_format, stats, f"{prefix}_w_a")
            w_spike = self._convert_format(
                b, b_format, w_format, stats, f"{prefix}_w_spike"
            ) * spike.to(torch.int64)
            w = self._saturate(
                self._saturate(w_beta + w_a, w_format, stats, f"{prefix}_w_accumulate_a")
                + w_spike,
                w_format,
                stats,
                f"{prefix}_w_accumulate_b",
            )
            reset = u if mutation == "drop_reset" else self._saturate(
                u - spike.to(torch.int64) * u_format.scale,
                u_format,
                stats,
                f"{prefix}_reset",
            )
            u_alpha = self._multiply_to_format(
                alpha, reset, alpha_format, u_format, u_format, stats, f"{prefix}_u_alpha"
            )
            input_fixed = self._quantize(
                current[:, timestep, :], drive_format, stats, f"{prefix}_input"
            )
            w_drive = self._convert_format(
                w, w_format, drive_format, stats, f"{prefix}_w_to_drive"
            )
            drive = self._saturate(
                self._saturate(
                    input_fixed + bias_drive,
                    drive_format,
                    stats,
                    f"{prefix}_input_bias",
                )
                - w_drive,
                drive_format,
                stats,
                f"{prefix}_drive",
            )
            one_minus_alpha = alpha_format.scale - alpha
            u_drive = self._multiply_to_format(
                one_minus_alpha,
                drive,
                alpha_format,
                drive_format,
                u_format,
                stats,
                f"{prefix}_u_drive",
            )
            u = self._saturate(
                u_alpha + u_drive, u_format, stats, f"{prefix}_u_accumulate"
            )
            spike = u > u_format.scale
            spikes.append(spike.to(torch.float64))
        return torch.stack(spikes, dim=1)

    def apply_readout(self, spikes: torch.Tensor) -> torch.Tensor:
        folded = self.readout["folded"]
        assert isinstance(folded, FoldedLayer)
        current = F.linear(spikes, folded.weight, folded.bias)
        potential = torch.zeros((spikes.shape[0], N_CLASSES), dtype=torch.float64)
        output = torch.zeros_like(potential)
        for timestep in range(spikes.shape[1]):
            potential = self.readout["alpha"] * potential + (
                1.0 - self.readout["alpha"]
            ) * current[:, timestep, :]
            output += torch.softmax(potential, dim=1)
        return output

    def forward(
        self,
        x: torch.Tensor,
        arithmetic: str = "double",
        config: FixedPointConfig | None = None,
        sequential: bool = False,
        fixed_stats: dict[str, int] | None = None,
        mutation: str | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = x.to(device="cpu", dtype=torch.float64)
        config = config or FixedPointConfig()
        hidden_spikes = []
        for layer_index, layer in enumerate(self.hidden):
            if arithmetic == "fixed":
                x = self._fixed_hidden(
                    x, layer, config, sequential, fixed_stats, layer_index, mutation
                )
            elif arithmetic == "double":
                x = self._double_hidden(x, layer, sequential, mutation)
            else:
                raise ValueError("arithmetic must be double or fixed")
            hidden_spikes.append(x)
        return self.apply_readout(x), hidden_spikes

    def original_spikes(self, x: torch.Tensor) -> list[torch.Tensor]:
        # The pinned surrogate returns ``.float()`` spikes unconditionally.
        # Run an independent float32 copy so layer 1 consumes the dtype the
        # original class actually emits, without mutating the float64 oracle.
        model = copy.deepcopy(self.original_model).to(dtype=torch.float32).eval()
        x = x.to(dtype=torch.float32)
        with torch.inference_mode(), _zero_torch_rand():
            hidden0 = model.snn[0](x)
            hidden1 = model.snn[1](hidden0)
        return [hidden0.to(torch.float64), hidden1.to(torch.float64)]

    def original_spike_check(self, dataset: SHDDataset, samples: int = 4) -> dict[str, object]:
        x, _ = dataset.batch(range(samples))
        with torch.inference_mode():
            _, reference = self.forward(x)
            original = self.original_spikes(x)
        matches = [int((a == b).sum()) for a, b in zip(reference, original)]
        totals = [a.numel() for a in reference]
        return {
            "samples": samples,
            "layer_matches": matches,
            "layer_totals": totals,
            "combined_agreement_percent": 100.0 * sum(matches) / sum(totals),
        }

    def accuracy(
        self, dataset: SHDDataset, batch_size: int = 64
    ) -> tuple[int, int, float]:
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(dataset), batch_size):
                stop = min(start + batch_size, len(dataset))
                x, labels = dataset.batch(range(start, stop))
                output, _ = self.forward(x, arithmetic="double")
                correct += int((torch.argmax(output, dim=1) == labels).sum())
        return correct, len(dataset), 100.0 * correct / len(dataset)

    def original_readout_check(
        self, dataset: SHDDataset, samples: int = 20
    ) -> dict[str, float | int | bool | str]:
        if samples < 20:
            raise ValueError("the trained readout gate requires at least 20 samples")
        x, _ = dataset.batch(range(samples))
        with torch.inference_mode():
            reference_output, hidden = self.forward(x, arithmetic="double")
            with _zero_torch_rand():
                original_output = self.original_model.snn[2](hidden[-1])
        maximum = float(torch.max(torch.abs(reference_output - original_output)))
        argmax_matches = int(
            (
                torch.argmax(reference_output, dim=1)
                == torch.argmax(original_output, dim=1)
            ).sum()
        )
        return {
            "samples": samples,
            "max_abs_difference": maximum,
            "tolerance": 1.0e-9,
            "within_tolerance": maximum <= 1.0e-9,
            "argmax_matches": argmax_matches,
            "argmax_total": samples,
            "argmax_exact": argmax_matches == samples,
            "initialization": "zero",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bn-samples", type=int, default=DEFAULT_BN_SAMPLES)
    parser.add_argument("--save-checkpoint", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--bn-check", action="store_true")
    parser.add_argument("--original-check", action="store_true")
    parser.add_argument("--trained-gate", action="store_true")
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--readout-samples", type=int, default=20)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    model = SiLIFReference(args.checkpoint, args.seed, args.bn_samples)
    if args.save_checkpoint is not None:
        model.save_checkpoint(args.save_checkpoint)
    report: dict[str, object] = {
        "provenance": model.provenance,
        "parameter_extrema": model.parameter_extrema(),
    }
    if args.bn_check:
        report["bn_fold_max_abs_diff"] = model.bn_fold_max_abs_diff()
    if args.original_check:
        report["original_zero_init_spikes"] = model.original_spike_check(
            SHDDataset(SHD_TEST), args.samples
        )
    if args.trained_gate:
        if args.checkpoint is None:
            report["trained_model_gate"] = {
                "status": "not_run",
                "reason": "no trained SiLIF checkpoint was supplied",
                "ready_command_requires": ["--checkpoint", "--run-json"],
            }
        else:
            dataset = SHDDataset(SHD_TEST)
            correct, total, percent = model.accuracy(dataset, args.batch_size)
            default_run_json = (
                args.checkpoint.parent.parent / "run.json"
                if args.checkpoint.parent.name == "checkpoints"
                else args.checkpoint.parent / "run.json"
            )
            run_json = args.run_json or default_run_json
            training = _helpers.training_test_acc(run_json)
            trained: dict[str, object] = {
                "status": "complete" if training["status"] == "found" else "partial",
                "checkpoint": str(args.checkpoint),
                "float64_zero_init_full_test": {
                    "correct": correct,
                    "total": total,
                    "accuracy_percent": percent,
                },
                "training_run_test_acc": training,
                "original_class_readout": model.original_readout_check(
                    dataset, args.readout_samples
                ),
                "initialization_explanation": (
                    "The hardware/reference contract initializes state to zero; the training "
                    "run's original SNN evaluation initializes hidden and readout state with "
                    "torch.rand, so the two accuracy figures need not match."
                ),
            }
            if training["status"] == "found":
                trained["zero_minus_training_accuracy_pp"] = (
                    percent - training["accuracy_percent"]
                )
            report["trained_model_gate"] = trained
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
