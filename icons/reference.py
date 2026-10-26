#!/usr/bin/env python3
"""CPU/float64 reference inference for the pinned C-SiLIF SHD checkpoint.

The forward path is independent of the training repository.  Checkpoint
tensors are promoted to float64, BatchNorm is folded into weights and a
per-neuron bias, hidden spikes are retained, and the readout remains a
PyTorch computation.  A small ctypes HDF5 reader is included because the
local CPU PyTorch environment intentionally has no h5py installation.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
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

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
# All C-SiLIF tools construct CSiLIFReference() from this default, so the
# override consistently selects a trained checkpoint for reference, export,
# spike-match, and sweep gates.
CHECKPOINT = Path(
    os.environ.get(
        "CSILIF_CHECKPOINT",
        "<archive>/reference-run/best_model.pth",
    )
)
PINNED_REPOSITORY = Path("<silif-repo>")
SHD_TEST = Path(
    "<silif-repo>/data/SHD/shd_test.h5"
)
CHECKPOINT_SHA256 = "dc688833a9ac7ae848997c6e3860d948bd5cad76aa5241a4f0ade125b77d1bf6"
TRAINING_RUN_JSON = next(
    (
        path
        for path in (
            CHECKPOINT.parent / "run.json",
            CHECKPOINT.parent.parent / "run.json",
        )
        if path.is_file()
    ),
    CHECKPOINT.parent / "run.json",
)
N_STEPS = 250
N_INPUTS = 140
N_HIDDEN = 512
N_CLASSES = 20
BN_EPS = 1.0e-5
DEFAULT_STATE_INT_BITS = 8
DEFAULT_ALPHA_INT_BITS = 0
DEFAULT_GAIN_INT_BITS = 1
DEFAULT_BIAS_INT_BITS = 2


@contextmanager
def zero_torch_rand():
    """Run pinned layers with their random state initialized to zero."""
    original = torch.rand

    def zeros(*args, **kwargs):
        return torch.zeros(*args, **kwargs)

    torch.rand = zeros
    try:
        yield
    finally:
        torch.rand = original


def training_test_acc(run_json: Path) -> dict[str, object]:
    """Read a training test_acc value without assuming one run.json schema."""
    path = Path(run_json)
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    data = json.loads(path.read_text(encoding="utf-8"))
    matches: list[tuple[str, float]] = []

    def visit(value: object, location: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_location = f"{location}.{key}" if location else str(key)
                normalized = str(key).lower().replace("_", "").replace(" ", "")
                if normalized in {"testacc", "testaccuracy"} and isinstance(
                    child, (int, float)
                ):
                    matches.append((child_location, float(child)))
                visit(child, child_location)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{location}[{index}]")

    visit(data, "")
    if not matches:
        return {"status": "test_acc_missing", "path": str(path)}
    location, value = matches[-1]
    percent = 100.0 * value if -1.0 <= value <= 1.0 else value
    return {
        "status": "found",
        "path": str(path),
        "json_location": location,
        "value_as_stored": value,
        "accuracy_percent": percent,
        "all_matches": [
            {"json_location": item_location, "value_as_stored": item_value}
            for item_location, item_value in matches
        ],
    }


class _Hvl(ctypes.Structure):
    _fields_ = [("length", ctypes.c_size_t), ("pointer", ctypes.c_void_p)]


class SHDDataset:
    """Read the three datasets needed from the local SHD HDF5 file."""

    def __init__(self, path: Path = SHD_TEST):
        self.path = Path(path)
        self.times, self.units, self.labels = self._read(self.path)
        self.time_bins = np.linspace(0.0, 1.0, num=N_STEPS)

    def __len__(self) -> int:
        return len(self.labels)

    @staticmethod
    def _read(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        lib = ctypes.CDLL("libhdf5_serial.so.103")
        hid_t = ctypes.c_longlong
        lib.H5open.restype = ctypes.c_int
        if lib.H5open() < 0:
            raise RuntimeError("H5open failed")

        signatures = {
            "H5Fopen": ([ctypes.c_char_p, ctypes.c_uint, hid_t], hid_t),
            "H5Fclose": ([hid_t], ctypes.c_int),
            "H5Dopen2": ([hid_t, ctypes.c_char_p, hid_t], hid_t),
            "H5Dclose": ([hid_t], ctypes.c_int),
            "H5Dget_space": ([hid_t], hid_t),
            "H5Sclose": ([hid_t], ctypes.c_int),
            "H5Sget_simple_extent_dims": (
                [hid_t, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p],
                ctypes.c_int,
            ),
            "H5Dread": (
                [hid_t, hid_t, hid_t, hid_t, hid_t, ctypes.c_void_p],
                ctypes.c_int,
            ),
            "H5Tvlen_create": ([hid_t], hid_t),
            "H5Tclose": ([hid_t], ctypes.c_int),
            "H5Dvlen_reclaim": ([hid_t, hid_t, hid_t, ctypes.c_void_p], ctypes.c_int),
        }
        for name, (argtypes, restype) in signatures.items():
            function = getattr(lib, name)
            function.argtypes = argtypes
            function.restype = restype

        native_double = hid_t.in_dll(lib, "H5T_NATIVE_DOUBLE_g").value
        native_ushort = hid_t.in_dll(lib, "H5T_NATIVE_USHORT_g").value
        file_id = lib.H5Fopen(str(path).encode(), 0, 0)
        if file_id < 0:
            raise RuntimeError(f"Could not open HDF5 file: {path}")

        def dataset_length(dataset_id: int) -> tuple[int, int]:
            space_id = lib.H5Dget_space(dataset_id)
            extent = (ctypes.c_size_t * 1)()
            if lib.H5Sget_simple_extent_dims(space_id, extent, None) < 0:
                raise RuntimeError("Could not read HDF5 dataset extent")
            return int(extent[0]), space_id

        def read_vlen(name: bytes, native_type: int, ctype: type) -> list[np.ndarray]:
            dataset_id = lib.H5Dopen2(file_id, name, 0)
            count, space_id = dataset_length(dataset_id)
            memory_type = lib.H5Tvlen_create(native_type)
            raw = (_Hvl * count)()
            if lib.H5Dread(dataset_id, memory_type, 0, 0, 0, raw) < 0:
                raise RuntimeError(f"Could not read HDF5 dataset {name!r}")
            result = []
            dtype = np.float64 if ctype is ctypes.c_double else np.uint16
            for value in raw:
                pointer = ctypes.cast(value.pointer, ctypes.POINTER(ctype))
                result.append(np.ctypeslib.as_array(pointer, shape=(value.length,)).astype(dtype, copy=True))
            if lib.H5Dvlen_reclaim(memory_type, space_id, 0, raw) < 0:
                raise RuntimeError(f"Could not reclaim HDF5 dataset {name!r}")
            lib.H5Tclose(memory_type)
            lib.H5Sclose(space_id)
            lib.H5Dclose(dataset_id)
            return result

        try:
            times = read_vlen(b"/spikes/times", native_double, ctypes.c_double)
            units = read_vlen(b"/spikes/units", native_ushort, ctypes.c_ushort)
            labels_id = lib.H5Dopen2(file_id, b"/labels", 0)
            count, labels_space = dataset_length(labels_id)
            raw_labels = (ctypes.c_ushort * count)()
            if lib.H5Dread(labels_id, native_ushort, 0, 0, 0, raw_labels) < 0:
                raise RuntimeError("Could not read SHD labels")
            labels = np.ctypeslib.as_array(raw_labels).astype(np.int64, copy=True)
            lib.H5Sclose(labels_space)
            lib.H5Dclose(labels_id)
        finally:
            lib.H5Fclose(file_id)
        return times, units, labels

    def sample(self, index: int) -> tuple[torch.Tensor, int]:
        """Match SpikingDataset.generateBatch, including its digitize offset."""
        time_indices = np.digitize(self.times[index], self.time_bins)
        feature_indices = self.units[index].astype(np.int64) // 5
        valid = (time_indices >= 0) & (time_indices < N_STEPS) & (feature_indices < N_INPUTS)
        frame = np.zeros((N_STEPS, N_INPUTS), dtype=np.float64)
        np.add.at(frame, (time_indices[valid], feature_indices[valid]), 1.0)
        return torch.from_numpy(frame), int(self.labels[index])

    def batch(self, indices: Iterable[int]) -> tuple[torch.Tensor, torch.Tensor]:
        samples = [self.sample(int(index)) for index in indices]
        return (
            torch.stack([sample[0] for sample in samples]),
            torch.tensor([sample[1] for sample in samples], dtype=torch.long),
        )


@dataclass
class FoldedLayer:
    weight: torch.Tensor
    bias: torch.Tensor


@dataclass(frozen=True)
class FixedPointConfig:
    """Signed Q formats; ``*_int_bits`` exclude the sign bit."""

    state_bits: int = 32
    param_bits: int = 24
    state_int_bits: int = DEFAULT_STATE_INT_BITS
    alpha_int_bits: int = DEFAULT_ALPHA_INT_BITS
    gain_int_bits: int = DEFAULT_GAIN_INT_BITS
    bias_int_bits: int = DEFAULT_BIAS_INT_BITS
    u_real_bits: int | None = None
    u_imag_bits: int | None = None
    alpha_real_bits: int | None = None
    alpha_imag_bits: int | None = None
    b_bits: int | None = None
    bias_bits: int | None = None

    def formats(self) -> dict[str, "FixedFormat"]:
        return {
            "u_real": FixedFormat(self.u_real_bits or self.state_bits, self.state_int_bits),
            "u_imag": FixedFormat(self.u_imag_bits or self.state_bits, self.state_int_bits),
            "alpha_real": FixedFormat(self.alpha_real_bits or self.param_bits, self.alpha_int_bits),
            "alpha_imag": FixedFormat(self.alpha_imag_bits or self.param_bits, self.alpha_int_bits),
            "gain": FixedFormat(self.b_bits or self.param_bits, self.gain_int_bits),
            "bias": FixedFormat(self.bias_bits or self.param_bits, self.bias_int_bits),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "state_bits": self.state_bits,
            "param_bits": self.param_bits,
            "formats": {name: fmt.as_dict() for name, fmt in self.formats().items()},
        }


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

    def as_dict(self) -> dict[str, object]:
        return {
            "total_bits": self.bits,
            "sign_bits": 1,
            "integer_magnitude_bits": self.integer_bits,
            "fractional_bits": self.fractional_bits,
            "minimum": self.minimum / self.scale,
            "maximum": self.maximum / self.scale,
            "quantum": 1.0 / self.scale,
        }


def _tensor(state: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return state[name].detach().to(device="cpu", dtype=torch.float64)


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


class CSiLIFReference:
    """Float64 and fixed-point inference implementation of the pinned net."""

    def __init__(self, checkpoint: Path = CHECKPOINT):
        self.checkpoint = Path(checkpoint)
        self.state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        self.original_model = self._load_original_model()
        self.hidden: list[dict[str, torch.Tensor | FoldedLayer]] = []
        for layer_index in range(2):
            prefix = f"snn.{layer_index}"
            folded = fold_batch_norm(
                _tensor(self.state, f"{prefix}.W.weight"),
                _tensor(self.state, f"{prefix}.norm.running_mean"),
                _tensor(self.state, f"{prefix}.norm.running_var"),
                _tensor(self.state, f"{prefix}.norm.weight"),
                _tensor(self.state, f"{prefix}.norm.bias"),
            )
            alpha_cont = -torch.exp(_tensor(self.state, f"{prefix}.log_log_alpha"))
            alpha_cont = torch.complex(alpha_cont, _tensor(self.state, f"{prefix}.alpha_img"))
            alpha = torch.exp(alpha_cont * torch.exp(_tensor(self.state, f"{prefix}.log_dt")))
            self.hidden.append(
                {
                    "folded": folded,
                    "alpha_real": alpha.real,
                    "alpha_imag": alpha.imag,
                    "b": _tensor(self.state, f"{prefix}.b"),
                }
            )

        prefix = "snn.2"
        self.readout = {
            "folded": fold_batch_norm(
                _tensor(self.state, f"{prefix}.W.weight"),
                _tensor(self.state, f"{prefix}.norm.running_mean"),
                _tensor(self.state, f"{prefix}.norm.running_var"),
                _tensor(self.state, f"{prefix}.norm.weight"),
                _tensor(self.state, f"{prefix}.norm.bias"),
            ),
            "alpha": torch.clamp(
                _tensor(self.state, f"{prefix}.alpha"),
                min=math.exp(-1.0 / 5.0),
                max=math.exp(-1.0 / 25.0),
            ),
        }

    def _load_original_model(self) -> torch.nn.Module:
        """Load the checkpoint into the pinned upstream class definitions."""
        module_path = PINNED_REPOSITORY / "models" / "snns.py"
        spec = importlib.util.spec_from_file_location("_pinned_csilif_snns", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load pinned model module: {module_path}")

        # The pinned file imports two einops helpers used only by other model
        # families.  Supply inert placeholders when that optional package is
        # absent from the local CPU environment; CSiLIF never calls them.
        remove_einops_stub = False
        try:
            import einops  # noqa: F401
        except ImportError:
            stub = types.ModuleType("einops")

            def unavailable(*_args, **_kwargs):
                raise RuntimeError("einops is unavailable for this unused model path")

            stub.rearrange = unavailable
            stub.repeat = unavailable
            sys.modules["einops"] = stub
            remove_einops_stub = True
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            if remove_einops_stub:
                del sys.modules["einops"]

        model = module.SNN(
            input_shape=(1, None, N_INPUTS),
            layer_sizes=[N_HIDDEN, N_HIDDEN, N_CLASSES],
            neuron_type="CSiLIF",
            dropout=0.1,
            normalization="batchnorm",
            use_bias=False,
            bidirectional=False,
            use_readout_layer=True,
            extra_features={"dt_min": 0.01, "dt_max": 0.5},
        )
        model.load_state_dict(self.state, strict=True)
        return model.to(device="cpu", dtype=torch.float64).eval()

    def bn_fold_max_abs_diff(self, seed: int = 9) -> float:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        maximum = 0.0
        for index in range(3):
            prefix = f"snn.{index}"
            weight = _tensor(self.state, f"{prefix}.W.weight")
            x = torch.randn((3, 7, weight.shape[1]), dtype=torch.float64, generator=generator)
            linear = F.linear(x, weight)
            unfolded = F.batch_norm(
                linear.reshape(-1, weight.shape[0]),
                _tensor(self.state, f"{prefix}.norm.running_mean"),
                _tensor(self.state, f"{prefix}.norm.running_var"),
                _tensor(self.state, f"{prefix}.norm.weight"),
                _tensor(self.state, f"{prefix}.norm.bias"),
                training=False,
                momentum=0.0,
                eps=BN_EPS,
            ).reshape_as(linear)
            folded = self.hidden[index]["folded"] if index < 2 else self.readout["folded"]
            assert isinstance(folded, FoldedLayer)
            folded_output = F.linear(x, folded.weight, folded.bias)
            maximum = max(maximum, float(torch.max(torch.abs(unfolded - folded_output))))
        return maximum

    @staticmethod
    def _round_away(value: torch.Tensor) -> torch.Tensor:
        return torch.sign(value) * torch.floor(torch.abs(value) + 0.5)

    @classmethod
    def _quantize(
        cls,
        value: torch.Tensor,
        fmt: FixedFormat,
        stats: dict[str, int] | None = None,
        key: str = "quantize",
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
        stats: dict[str, int] | None = None,
        key: str = "state",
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
        stats: dict[str, int] | None = None,
        layer_index: int = 0,
    ) -> torch.Tensor:
        formats = config.formats()
        real_format = formats["u_real"]
        imag_format = formats["u_imag"]
        alpha_real_format = formats["alpha_real"]
        alpha_imag_format = formats["alpha_imag"]
        gain_format = formats["gain"]
        bias_format = formats["bias"]
        prefix = f"layer{layer_index}"
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        alpha_real = self._quantize(
            layer["alpha_real"], alpha_real_format, stats, f"{prefix}_alpha_real"
        )
        alpha_imag = self._quantize(
            layer["alpha_imag"], alpha_imag_format, stats, f"{prefix}_alpha_imag"
        )
        b = self._quantize(layer["b"], gain_format, stats, f"{prefix}_gain")
        bias = self._quantize(
            folded.bias, bias_format, stats, f"{prefix}_bias"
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

        bias_state = convert(bias, bias_format, real_format, f"{prefix}_bias_to_state")

        u_real = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.int64)
        u_imag = torch.zeros_like(u_real)
        spike = torch.zeros_like(u_real, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = self._saturate(
                u_real - spike.to(torch.int64) * (real_format.scale // 2),
                real_format,
                stats,
                f"{prefix}_reset",
            )
            input_fixed = self._quantize(
                current[:, timestep, :],
                real_format,
                stats,
                f"{prefix}_input",
            )
            drive = self._saturate(
                input_fixed + bias_state, real_format, stats, f"{prefix}_drive"
            )
            real_a = multiply(alpha_real, reset, alpha_real_format, real_format, real_format, f"{prefix}_real_alpha")
            real_b = multiply(alpha_imag, u_imag, alpha_imag_format, imag_format, real_format, f"{prefix}_real_cross")
            real_input = multiply(b, drive, gain_format, real_format, real_format, f"{prefix}_real_input")
            next_real = self._saturate(
                self._saturate(
                    real_a - real_b,
                    real_format,
                    stats,
                    f"{prefix}_real_accumulate_alpha",
                )
                + real_input,
                real_format,
                stats,
                f"{prefix}_real_accumulate_input",
            )
            imag_a = multiply(alpha_imag, reset, alpha_imag_format, real_format, imag_format, f"{prefix}_imag_cross")
            imag_b = multiply(alpha_real, u_imag, alpha_real_format, imag_format, imag_format, f"{prefix}_imag_alpha")
            next_imag = self._saturate(
                imag_a + imag_b,
                imag_format,
                stats,
                f"{prefix}_imag_accumulate",
            )
            u_real, u_imag = next_real, next_imag
            spike = (2 * u_real) > real_format.scale
            spikes.append(spike.to(torch.float64))
        return torch.stack(spikes, dim=1)

    @staticmethod
    def _random_state(shape: tuple[int, int], generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        state = torch.rand(shape, dtype=torch.complex128, generator=generator)
        return state.real, state.imag

    def _double_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        init: str,
        generator: torch.Generator,
        sequential: bool,
    ) -> torch.Tensor:
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        shape = (x.shape[0], folded.weight.shape[0])
        if init == "rand":
            u_real, u_imag = self._random_state(shape, generator)
            spike = torch.rand(shape, dtype=torch.float64, generator=generator)
        else:
            u_real = torch.zeros(shape, dtype=torch.float64)
            u_imag = torch.zeros(shape, dtype=torch.float64)
            spike = torch.zeros(shape, dtype=torch.float64)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = u_real - 0.5 * spike
            next_real = (
                layer["alpha_real"] * reset
                - layer["alpha_imag"] * u_imag
                + layer["b"] * (current[:, timestep, :] + folded.bias)
            )
            next_imag = layer["alpha_imag"] * reset + layer["alpha_real"] * u_imag
            u_real, u_imag = next_real, next_imag
            spike = (2.0 * u_real > 1.0).to(torch.float64)
            spikes.append(spike)
        return torch.stack(spikes, dim=1)

    @staticmethod
    def _linear(x: torch.Tensor, weight: torch.Tensor, sequential: bool) -> torch.Tensor:
        if not sequential:
            return F.linear(x, weight)
        # SANA-FE's accumulator receives source neurons in ascending mapping
        # order.  Repeating that scalar-source addition order avoids BLAS
        # reduction differences in the spike-exact gate.
        output = torch.zeros(
            (*x.shape[:-1], weight.shape[0]), dtype=torch.float64, device="cpu"
        )
        for source in range(weight.shape[1]):
            output += x[..., source, None] * weight[:, source]
        return output

    def apply_readout(
        self, spikes: torch.Tensor, init: str = "zero", generator: torch.Generator | None = None
    ) -> torch.Tensor:
        folded = self.readout["folded"]
        assert isinstance(folded, FoldedLayer)
        current = F.linear(spikes, folded.weight, folded.bias)
        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(9)
        if init == "rand":
            potential = torch.rand(
                (spikes.shape[0], N_CLASSES), dtype=torch.float64, generator=generator
            )
        else:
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
        init: str = "zero",
        arithmetic: str = "double",
        state_bits: int = 32,
        param_bits: int = 24,
        state_int_bits: int = DEFAULT_STATE_INT_BITS,
        alpha_int_bits: int = DEFAULT_ALPHA_INT_BITS,
        gain_int_bits: int = DEFAULT_GAIN_INT_BITS,
        bias_int_bits: int = DEFAULT_BIAS_INT_BITS,
        generator: torch.Generator | None = None,
        sequential: bool = False,
        fixed_stats: dict[str, int] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if x.dtype != torch.float64 or x.device.type != "cpu":
            x = x.to(device="cpu", dtype=torch.float64)
        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(9)
        hidden_spikes = []
        config = FixedPointConfig(
            state_bits=state_bits,
            param_bits=param_bits,
            state_int_bits=state_int_bits,
            alpha_int_bits=alpha_int_bits,
            gain_int_bits=gain_int_bits,
            bias_int_bits=bias_int_bits,
        )
        for layer_index, layer in enumerate(self.hidden):
            if arithmetic == "fixed":
                x = self._fixed_hidden(
                    x,
                    layer,
                    config,
                    sequential,
                    stats=fixed_stats,
                    layer_index=layer_index,
                )
            else:
                x = self._double_hidden(x, layer, init, generator, sequential)
            hidden_spikes.append(x)
        return self.apply_readout(x, init=init, generator=generator), hidden_spikes

    def accuracy(
        self,
        dataset: SHDDataset,
        init: str,
        batch_size: int = 64,
        seed: int = 9,
        arithmetic: str = "double",
        fixed_config: FixedPointConfig | None = None,
    ) -> tuple[int, int, float, dict[str, int]]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        correct = 0
        stats: dict[str, int] = defaultdict(int)
        config = fixed_config or FixedPointConfig()
        with torch.inference_mode():
            for start in range(0, len(dataset), batch_size):
                stop = min(start + batch_size, len(dataset))
                x, labels = dataset.batch(range(start, stop))
                logits, _ = self.forward(
                    x,
                    init=init,
                    arithmetic=arithmetic,
                    generator=generator,
                    fixed_stats=stats,
                    state_bits=config.state_bits,
                    param_bits=config.param_bits,
                    state_int_bits=config.state_int_bits,
                    alpha_int_bits=config.alpha_int_bits,
                    gain_int_bits=config.gain_int_bits,
                    bias_int_bits=config.bias_int_bits,
                )
                correct += int((torch.argmax(logits, dim=1) == labels).sum())
        return correct, len(dataset), 100.0 * correct / len(dataset), dict(stats)

    def original_float32_accuracy(
        self, dataset: SHDDataset, batch_size: int = 128, seed: int = 9
    ) -> dict[str, float | int]:
        """Run the pinned classes unchanged in float32 with their rand init."""
        model = self.original_model.to(device="cpu", dtype=torch.float32).eval()
        previous_dtype = torch.get_default_dtype()
        try:
            # The pinned code creates hidden spikes and readout state without
            # explicit dtypes, so its original float32 behavior also depends on
            # the process default (not only the model/input tensor dtypes).
            torch.set_default_dtype(torch.float32)
            torch.manual_seed(seed)
            correct = 0
            batch_accuracies: list[float] = []
            with torch.inference_mode():
                for start in range(0, len(dataset), batch_size):
                    stop = min(start + batch_size, len(dataset))
                    x, labels = dataset.batch(range(start, stop))
                    output, _, _ = model(x.to(dtype=torch.float32))
                    matches = torch.argmax(output, dim=1) == labels
                    correct += int(matches.sum())
                    batch_accuracies.append(float(matches.to(torch.float64).mean()))
        finally:
            torch.set_default_dtype(previous_dtype)
        return {
            "correct": correct,
            "total": len(dataset),
            "sample_weighted_accuracy_percent": 100.0 * correct / len(dataset),
            "pinned_test_loop_mean_batch_accuracy_percent":
                100.0 * sum(batch_accuracies) / len(batch_accuracies),
            "batch_size": batch_size,
            "seed_reset_immediately_before_eval": seed,
        }

    def original_readout_check(
        self, dataset: SHDDataset, samples: int = 20
    ) -> dict[str, float | int | bool | str]:
        if samples < 20:
            raise ValueError("the trained readout gate requires at least 20 samples")
        x, _ = dataset.batch(range(samples))
        with torch.inference_mode():
            reference_output, hidden = self.forward(x, init="zero", arithmetic="double")
            with zero_torch_rand():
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
    parser.add_argument("--bn-check", action="store_true")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument("--fixed-accuracy", action="store_true")
    parser.add_argument("--original-float32-accuracy", action="store_true")
    parser.add_argument("--trained-gate", action="store_true")
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--readout-samples", type=int, default=20)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--state-bits", type=int, default=32)
    parser.add_argument("--param-bits", type=int, default=24)
    parser.add_argument("--state-int-bits", type=int, default=DEFAULT_STATE_INT_BITS)
    parser.add_argument("--alpha-int-bits", type=int, default=DEFAULT_ALPHA_INT_BITS)
    parser.add_argument("--gain-int-bits", type=int, default=DEFAULT_GAIN_INT_BITS)
    parser.add_argument("--bias-int-bits", type=int, default=DEFAULT_BIAS_INT_BITS)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    model = CSiLIFReference()
    report: dict[str, object] = {}
    if args.bn_check:
        report["bn_fold_max_abs_diff"] = model.bn_fold_max_abs_diff()
    if args.accuracy:
        dataset = SHDDataset()
        for init in ("zero", "rand"):
            correct, total, percent, _ = model.accuracy(dataset, init, args.batch_size)
            report[f"{init}_init"] = {
                "correct": correct,
                "total": total,
                "accuracy_percent": percent,
            }
    if args.fixed_accuracy:
        dataset = SHDDataset()
        config = FixedPointConfig(
            state_bits=args.state_bits,
            param_bits=args.param_bits,
            state_int_bits=args.state_int_bits,
            alpha_int_bits=args.alpha_int_bits,
            gain_int_bits=args.gain_int_bits,
            bias_int_bits=args.bias_int_bits,
        )
        correct, total, percent, stats = model.accuracy(
            dataset,
            "zero",
            args.batch_size,
            arithmetic="fixed",
            fixed_config=config,
        )
        report["fixed"] = {
            "correct": correct,
            "total": total,
            "accuracy_percent": percent,
            "config": config.as_dict(),
            "saturation_counts": stats,
        }
    if args.original_float32_accuracy:
        dataset = SHDDataset()
        report["original_pinned_float32_rand"] = model.original_float32_accuracy(
            dataset, batch_size=args.batch_size
        )
    if args.trained_gate:
        dataset = SHDDataset()
        correct, total, percent, _ = model.accuracy(
            dataset, "zero", args.batch_size, arithmetic="double"
        )
        run_json = args.run_json or TRAINING_RUN_JSON
        training = training_test_acc(run_json)
        trained: dict[str, object] = {
            "status": "complete" if training["status"] == "found" else "partial",
            "checkpoint": str(model.checkpoint),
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
