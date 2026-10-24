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
import ctypes
import importlib.util
import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path("<archive>/reference-run/best_model.pth")
PINNED_REPOSITORY = Path("<silif-repo>")
SHD_TEST = Path(
    "<silif-repo>/data/SHD/shd_test.h5"
)
CHECKPOINT_SHA256 = "dc688833a9ac7ae848997c6e3860d948bd5cad76aa5241a4f0ade125b77d1bf6"
N_STEPS = 250
N_INPUTS = 140
N_HIDDEN = 512
N_CLASSES = 20
BN_EPS = 1.0e-5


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
    def _quantize(cls, value: torch.Tensor, bits: int) -> torch.Tensor:
        scale = 1 << (bits - 2)
        minimum = -(1 << (bits - 1))
        maximum = (1 << (bits - 1)) - 1
        return torch.clamp(cls._round_away(value * scale), minimum, maximum).to(torch.int64)

    @staticmethod
    def _saturate(value: torch.Tensor, bits: int) -> torch.Tensor:
        return torch.clamp(value, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)

    @staticmethod
    def _round_divide(value: torch.Tensor, denominator: int) -> torch.Tensor:
        magnitude = (torch.abs(value) + denominator // 2) // denominator
        return torch.where(value < 0, -magnitude, magnitude)

    def _fixed_hidden(
        self,
        x: torch.Tensor,
        layer: dict[str, torch.Tensor | FoldedLayer],
        state_bits: int,
        param_bits: int,
        sequential: bool,
    ) -> torch.Tensor:
        # Stored parameters use Q(bits-2); state and incoming current use Q(state_bits-2).
        folded = layer["folded"]
        assert isinstance(folded, FoldedLayer)
        current = self._linear(x, folded.weight, sequential)
        alpha_real = self._quantize(layer["alpha_real"], param_bits)
        alpha_imag = self._quantize(layer["alpha_imag"], param_bits)
        b = self._quantize(layer["b"], param_bits)
        bias = self._quantize(folded.bias, param_bits)
        state_scale = 1 << (state_bits - 2)
        param_scale = 1 << (param_bits - 2)
        bias_state = self._saturate(
            self._round_divide(bias * state_scale, param_scale), state_bits
        )

        u_real = torch.zeros((x.shape[0], folded.weight.shape[0]), dtype=torch.int64)
        u_imag = torch.zeros_like(u_real)
        spike = torch.zeros_like(u_real, dtype=torch.bool)
        spikes = []
        for timestep in range(x.shape[1]):
            reset = self._saturate(u_real - spike.to(torch.int64) * (state_scale // 2), state_bits)
            input_fixed = self._quantize(current[:, timestep, :], state_bits)
            drive = self._saturate(input_fixed + bias_state, state_bits)
            real_a = self._saturate(self._round_divide(alpha_real * reset, param_scale), state_bits)
            real_b = self._saturate(self._round_divide(alpha_imag * u_imag, param_scale), state_bits)
            real_input = self._saturate(self._round_divide(b * drive, param_scale), state_bits)
            next_real = self._saturate(self._saturate(real_a - real_b, state_bits) + real_input, state_bits)
            imag_a = self._saturate(self._round_divide(alpha_imag * reset, param_scale), state_bits)
            imag_b = self._saturate(self._round_divide(alpha_real * u_imag, param_scale), state_bits)
            next_imag = self._saturate(imag_a + imag_b, state_bits)
            u_real, u_imag = next_real, next_imag
            spike = (2 * u_real) > state_scale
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
        state_bits: int = 24,
        param_bits: int = 16,
        generator: torch.Generator | None = None,
        sequential: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if x.dtype != torch.float64 or x.device.type != "cpu":
            x = x.to(device="cpu", dtype=torch.float64)
        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(9)
        hidden_spikes = []
        for layer in self.hidden:
            if arithmetic == "fixed":
                x = self._fixed_hidden(x, layer, state_bits, param_bits, sequential)
            else:
                x = self._double_hidden(x, layer, init, generator, sequential)
            hidden_spikes.append(x)
        return self.apply_readout(x, init=init, generator=generator), hidden_spikes

    def accuracy(
        self, dataset: SHDDataset, init: str, batch_size: int = 64, seed: int = 9
    ) -> tuple[int, int, float]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(dataset), batch_size):
                stop = min(start + batch_size, len(dataset))
                x, labels = dataset.batch(range(start, stop))
                logits, _ = self.forward(x, init=init, generator=generator)
                correct += int((torch.argmax(logits, dim=1) == labels).sum())
        return correct, len(dataset), 100.0 * correct / len(dataset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bn-check", action="store_true")
    parser.add_argument("--accuracy", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    model = CSiLIFReference()
    report: dict[str, object] = {}
    if args.bn_check:
        report["bn_fold_max_abs_diff"] = model.bn_fold_max_abs_diff()
    if args.accuracy:
        dataset = SHDDataset()
        for init in ("zero", "rand"):
            correct, total, percent = model.accuracy(dataset, init, args.batch_size)
            report[f"{init}_init"] = {
                "correct": correct,
                "total": total,
                "accuracy_percent": percent,
            }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
