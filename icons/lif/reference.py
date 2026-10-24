#!/usr/bin/env python3
"""Deterministic float64 and fixed-point reference for pinned LIFLayer.

Without ``--checkpoint`` the pinned class is initialized with a fixed seed and
its BatchNorm running statistics are calibrated on the first 256 SHD training
samples. This is the temporary random-init model contract until a trained LIF
checkpoint is available.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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
MODEL_SEED = 1729
CALIBRATION_SAMPLES = 256
CALIBRATION_BATCH_SIZE = 64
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

    def formats(self) -> dict[str, FixedFormat]:
        return {
            "state": FixedFormat(self.state_bits, self.state_int_bits),
            "alpha": FixedFormat(self.param_bits, self.alpha_int_bits),
            "bias": FixedFormat(self.param_bits, self.bias_int_bits),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "state_bits": self.state_bits,
            "param_bits": self.param_bits,
            "formats": {
                name: fmt.as_dict() for name, fmt in self.formats().items()
            },
        }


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
    ) -> dict[str, int | float]:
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
        matches = sum(
            int((original == expected).sum())
            for original, expected in zip(original_hidden, reference)
        )
        total = sum(layer.numel() for layer in reference)
        return {
            "matches": matches,
            "total": total,
            "agreement_percent": 100.0 * matches / total,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    parser.add_argument("--bn-check", action="store_true")
    parser.add_argument("--original-check", action="store_true")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    model = LIFReference(args.checkpoint, args.seed)
    report: dict[str, object] = {
        "model_source": model.model_source,
        "seed": args.seed,
        "parameter_extrema": model.parameter_extrema(),
    }
    if args.bn_check:
        report["bn_fold_max_abs_diff"] = model.bn_fold_max_abs_diff()
    if args.original_check:
        dataset = SHDDataset(SHD_TEST)
        samples, _ = dataset.batch(range(args.samples))
        report["original_zero_init_spikes"] = model.original_spike_check(
            samples.to(dtype=torch.float64)
        )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
