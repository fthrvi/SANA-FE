#!/usr/bin/env python3
"""Float64 and fixed-point reference for the pinned snns.py SiLIFLayer."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
PINNED_REPOSITORY = Path("<silif-repo>")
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

    def formats(self) -> dict[str, FixedFormat]:
        return {
            "state": FixedFormat(self.state_bits, min(self.state_int_bits, self.state_bits - 1)),
            "decay": FixedFormat(self.param_bits, min(self.decay_int_bits, self.param_bits - 1)),
            "a": FixedFormat(self.param_bits, min(self.a_int_bits, self.param_bits - 1)),
            "b": FixedFormat(self.param_bits, min(self.b_int_bits, self.param_bits - 1)),
            "bias": FixedFormat(self.param_bits, min(self.bias_int_bits, self.param_bits - 1)),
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
            self.provenance = {"kind": "checkpoint", "path": str(self.checkpoint)}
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
        state_format = formats["state"]
        decay_format = formats["decay"]
        a_format = formats["a"]
        b_format = formats["b"]
        bias_format = formats["bias"]
        prefix = f"layer{layer_index}"
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        alpha = self._quantize(layer["alpha"], decay_format, stats, f"{prefix}_alpha")
        beta = self._quantize(layer["beta"], decay_format, stats, f"{prefix}_beta")
        a = self._quantize(layer["a"], a_format, stats, f"{prefix}_a")
        b = self._quantize(layer["b"], b_format, stats, f"{prefix}_b")
        bias = self._quantize(folded.bias, bias_format, stats, f"{prefix}_bias")
        bias_state = self._parameter_to_state(
            bias, bias_format, state_format, stats, f"{prefix}_bias_to_state"
        )
        u = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.int64)
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            w_beta = self._multiply(beta, w, decay_format, state_format, stats, f"{prefix}_w_beta")
            w_a = self._multiply(a, u, a_format, state_format, stats, f"{prefix}_w_a")
            w_spike = self._parameter_to_state(
                b, b_format, state_format, stats, f"{prefix}_w_spike"
            ) * spike.to(torch.int64)
            w = self._saturate(
                self._saturate(w_beta + w_a, state_format, stats, f"{prefix}_w_accumulate_a")
                + w_spike,
                state_format,
                stats,
                f"{prefix}_w_accumulate_b",
            )
            reset = u if mutation == "drop_reset" else self._saturate(
                u - spike.to(torch.int64) * state_format.scale,
                state_format,
                stats,
                f"{prefix}_reset",
            )
            u_alpha = self._multiply(
                alpha, reset, decay_format, state_format, stats, f"{prefix}_u_alpha"
            )
            input_fixed = self._quantize(
                current[:, timestep, :], state_format, stats, f"{prefix}_input"
            )
            drive = self._saturate(
                self._saturate(
                    input_fixed + bias_state, state_format, stats, f"{prefix}_input_bias"
                )
                - w,
                state_format,
                stats,
                f"{prefix}_drive",
            )
            one_minus_alpha = decay_format.scale - alpha
            u_drive = self._multiply(
                one_minus_alpha,
                drive,
                decay_format,
                state_format,
                stats,
                f"{prefix}_u_drive",
            )
            u = self._saturate(
                u_alpha + u_drive, state_format, stats, f"{prefix}_u_accumulate"
            )
            spike = u > state_format.scale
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
            run_json = args.run_json or args.checkpoint.parent / "run.json"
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
