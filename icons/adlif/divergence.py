#!/usr/bin/env python3
"""Characterise trained adLIF divergence and explicit saturating execution.

The existing trained-checkpoint guard is deliberately not used as an analysis
knob: ``1e6`` remains the refusal threshold.  This program defaults to the
same refusal policy.  ``--overflow saturate`` is an explicit, labelled mode
which first measures the unconstrained float model, derives an auto-range from
the maximum state of non-divergent neurons, and then clamps fixed-point state
to that finite range.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from reference import (
    CHECKPOINT_STATE_MAGNITUDE_BOUND,
    FixedFormat,
    N_CLASSES,
    N_INPUTS,
    ROOT,
    SHDDataset,
    SHD_TEST,
    SHD_TRAIN,
    _load_pinned_module,
)


DEFAULT_STATE_BITS = (16, 24, 32)
DEFAULT_PARAM_BITS = 24
DEFAULT_CALIBRATION_SAMPLES = 64


@dataclass(frozen=True)
class LayerData:
    weight32: torch.Tensor
    folded_weight64: torch.Tensor
    folded_bias64: torch.Tensor
    alpha64: torch.Tensor
    beta64: torch.Tensor
    a64: torch.Tensor
    b64: torch.Tensor


@dataclass(frozen=True)
class AutoFormat:
    state_bits: int
    param_bits: int
    state_int_bits: int
    drive_int_bits: int
    decay_int_bits: int
    coupling_int_bits: int
    gain_int_bits: int
    bias_int_bits: int

    def formats(self) -> dict[str, FixedFormat]:
        return {
            "state": FixedFormat(self.state_bits, self.state_int_bits),
            "drive": FixedFormat(self.state_bits, self.drive_int_bits),
            "decay": FixedFormat(self.param_bits, self.decay_int_bits),
            "coupling": FixedFormat(
                self.param_bits, self.coupling_int_bits
            ),
            "gain": FixedFormat(self.param_bits, self.gain_int_bits),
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


def _checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        loaded = loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint does not contain a state dict: {path}")
    return loaded


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _infer_seed(path: Path) -> int:
    match = re.search(r"-s(\d+)(?:/|$)", str(path.parent.parent))
    return int(match.group(1)) if match else 0


def _integer_bits(max_abs: float) -> int:
    if not math.isfinite(max_abs) or max_abs < 0.0:
        raise ValueError(f"invalid auto-range maximum: {max_abs}")
    if max_abs == 0.0:
        return 0
    return max(0, math.ceil(math.log2(max_abs)) + 1)


def _fold(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    weight = layer.W.weight.detach().to(device="cpu", dtype=torch.float64)
    norm = layer.norm
    mean = norm.running_mean.detach().to(dtype=torch.float64)
    variance = norm.running_var.detach().to(dtype=torch.float64)
    gamma = norm.weight.detach().to(dtype=torch.float64)
    beta = norm.bias.detach().to(dtype=torch.float64)
    scale = gamma / torch.sqrt(variance + norm.eps)
    return scale[:, None] * weight, beta - scale * mean


def _clamped(layer: torch.nn.Module, name: str) -> torch.Tensor:
    limits = getattr(layer, f"{name}_lim")
    return torch.clamp(
        getattr(layer, name).detach().to(dtype=torch.float64),
        min=limits[0],
        max=limits[1],
    )


class DivergenceModel:
    """Pinned ORIGINAL adLIF checkpoint plus an independent float64 view."""

    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint
        state = _checkpoint_state(checkpoint)
        hidden = int(state["snn.0.a"].numel())
        module = _load_pinned_module()
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            original = module.SNN(
                input_shape=(1, None, N_INPUTS),
                layer_sizes=[hidden, hidden, N_CLASSES],
                neuron_type="adLIF",
                dropout=0.25,
                normalization="batchnorm",
                use_bias=False,
                bidirectional=False,
                use_readout_layer=True,
                extra_features=None,
            )
        finally:
            torch.set_default_dtype(previous)
        original.load_state_dict(state, strict=True)
        self.original = original.to(device="cpu", dtype=torch.float32).eval()
        self.hidden_size = hidden
        self.layers: list[LayerData] = []
        for layer in self.original.snn[:2]:
            folded_weight, folded_bias = _fold(layer)
            self.layers.append(
                LayerData(
                    weight32=layer.W.weight.detach(),
                    folded_weight64=folded_weight,
                    folded_bias64=folded_bias,
                    alpha64=_clamped(layer, "alpha"),
                    beta64=_clamped(layer, "beta"),
                    a64=_clamped(layer, "a"),
                    b64=_clamped(layer, "b"),
                )
            )
        readout = self.original.snn[2]
        readout_weight, readout_bias = _fold(readout)
        self.readout_weight64 = readout_weight
        self.readout_bias64 = readout_bias
        self.readout_alpha64 = _clamped(readout, "alpha")

    @staticmethod
    def _float64_layer(
        x: torch.Tensor, layer: LayerData
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        affine = F.linear(x, layer.folded_weight64, layer.folded_bias64)
        u = torch.zeros(
            (x.shape[0], layer.folded_weight64.shape[0]),
            dtype=torch.float64,
        )
        w = torch.zeros_like(u)
        spike = torch.zeros_like(u)
        spikes = []
        states_u = []
        states_w = []
        for timestep in range(x.shape[1]):
            reset = spike
            w = layer.beta64 * w + layer.a64 * u + layer.b64 * reset
            u = layer.alpha64 * (u - reset) + (1.0 - layer.alpha64) * (
                affine[:, timestep, :] - w
            )
            spike = (u > 1.0).to(torch.float64)
            spikes.append(spike)
            states_u.append(u)
            states_w.append(w)
        return (
            torch.stack(spikes, dim=1),
            torch.stack(states_u, dim=1),
            torch.stack(states_w, dim=1),
        )

    def float64_hidden(self, x: torch.Tensor) -> list[torch.Tensor]:
        current = x.to(dtype=torch.float64)
        result = []
        for layer in self.layers:
            current, _, _ = self._float64_layer(current, layer)
            result.append(current)
        return result

    def readout64(self, spikes: torch.Tensor) -> torch.Tensor:
        affine = F.linear(
            spikes, self.readout_weight64, self.readout_bias64
        )
        potential = torch.zeros(
            (spikes.shape[0], N_CLASSES), dtype=torch.float64
        )
        output = torch.zeros_like(potential)
        for timestep in range(spikes.shape[1]):
            potential = self.readout_alpha64 * potential + (
                1.0 - self.readout_alpha64
            ) * affine[:, timestep, :]
            output += torch.softmax(potential, dim=1)
        return output

    def original_float32(
        self, x: torch.Tensor, *, random_init: bool
    ) -> tuple[torch.Tensor, dict[str, int | bool]]:
        """Execute pinned float32 equations, retaining non-finite evidence."""
        current = x.to(dtype=torch.float32)
        stats: defaultdict[str, int] = defaultdict(int)
        for layer_index, layer in enumerate(self.original.snn[:2]):
            affine = layer.W(current)
            affine = layer.norm(
                affine.reshape(-1, affine.shape[-1])
            ).reshape_as(affine)
            shape = (current.shape[0], affine.shape[2])
            if random_init:
                u = torch.rand(shape, dtype=torch.float32)
                w = torch.rand(shape, dtype=torch.float32)
                spike = torch.rand(shape, dtype=torch.float32)
            else:
                u = torch.zeros(shape, dtype=torch.float32)
                w = torch.zeros_like(u)
                spike = torch.zeros_like(u)
            alpha = torch.clamp(layer.alpha, *layer.alpha_lim)
            beta = torch.clamp(layer.beta, *layer.beta_lim)
            a = torch.clamp(layer.a, *layer.a_lim)
            b = torch.clamp(layer.b, *layer.b_lim)
            spikes = []
            for timestep in range(current.shape[1]):
                reset = spike
                w = beta * w + a * u + b * reset
                u = alpha * (u - reset) + (1.0 - alpha) * (
                    affine[:, timestep, :] - w
                )
                stats[f"layer{layer_index}_u_inf"] += int(torch.isinf(u).sum())
                stats[f"layer{layer_index}_u_nan"] += int(torch.isnan(u).sum())
                stats[f"layer{layer_index}_w_inf"] += int(torch.isinf(w).sum())
                stats[f"layer{layer_index}_w_nan"] += int(torch.isnan(w).sum())
                spike = (u > 1.0).to(torch.float32)
                spikes.append(spike)
            current = torch.stack(spikes, dim=1)

        readout = self.original.snn[2]
        affine = readout.W(current)
        affine = readout.norm(
            affine.reshape(-1, affine.shape[-1])
        ).reshape_as(affine)
        shape = (current.shape[0], affine.shape[2])
        potential = (
            torch.rand(shape, dtype=torch.float32)
            if random_init
            else torch.zeros(shape, dtype=torch.float32)
        )
        output = torch.zeros_like(potential)
        alpha = torch.clamp(readout.alpha, *readout.alpha_lim)
        for timestep in range(current.shape[1]):
            potential = alpha * potential + (1.0 - alpha) * affine[:, timestep, :]
            stats["readout_potential_inf"] += int(torch.isinf(potential).sum())
            stats["readout_potential_nan"] += int(torch.isnan(potential).sum())
            probabilities = F.softmax(potential, dim=1)
            stats["readout_softmax_inf"] += int(torch.isinf(probabilities).sum())
            stats["readout_softmax_nan"] += int(torch.isnan(probabilities).sum())
            output += probabilities
        return output, {
            **dict(stats),
            "any_inf": any(count for key, count in stats.items() if key.endswith("_inf")),
            "any_nan": any(count for key, count in stats.items() if key.endswith("_nan")),
        }


class CensusAccumulator:
    def __init__(self, layer: LayerData):
        width = layer.a64.numel()
        self.layer = layer
        self.max_u = torch.zeros(width, dtype=torch.float64)
        self.max_w = torch.zeros(width, dtype=torch.float64)
        self.nonfinite_u = torch.zeros(width, dtype=torch.bool)
        self.nonfinite_w = torch.zeros(width, dtype=torch.bool)
        self.first_u_time = torch.full((width,), -1, dtype=torch.int64)
        self.first_w_time = torch.full((width,), -1, dtype=torch.int64)
        self.first_u_sample = torch.full((width,), -1, dtype=torch.int64)
        self.first_w_sample = torch.full((width,), -1, dtype=torch.int64)
        self.spike_count = torch.zeros(width, dtype=torch.int64)
        self.post_count = torch.zeros(width, dtype=torch.int64)
        self.post_spikes = torch.zeros(width, dtype=torch.int64)
        self.post_transitions = torch.zeros(width, dtype=torch.int64)
        self.post_starts = torch.zeros(width, dtype=torch.int64)
        self.sample_always = torch.zeros(width, dtype=torch.int64)
        self.sample_never = torch.zeros(width, dtype=torch.int64)
        self.sample_alternating = torch.zeros(width, dtype=torch.int64)
        self.sample_mixed = torch.zeros(width, dtype=torch.int64)
        self.samples = 0
        self.timesteps = 0
        self.inf_count = 0
        self.nan_count = 0

    @staticmethod
    def _first_rows(mask: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(mask.shape[0], dtype=torch.int64)[:, None]
        sentinel = torch.full_like(rows, mask.shape[0])
        return torch.where(mask, rows, sentinel).amin(dim=0)

    def observe(
        self,
        u_steps: torch.Tensor,
        w_steps: torch.Tensor,
        spikes: torch.Tensor,
        sample_start: int,
    ) -> None:
        batch, timesteps, _ = spikes.shape
        self.samples += batch
        self.timesteps = timesteps
        self.spike_count += spikes.to(torch.int64).sum(dim=(0, 1))
        active = torch.zeros((batch, spikes.shape[2]), dtype=torch.bool)
        previous_active = torch.zeros_like(active)
        previous_spike = torch.zeros_like(active)
        for timestep in range(timesteps):
            u = u_steps[:, timestep, :]
            w = w_steps[:, timestep, :]
            for state_name, state, maxima, nonfinite, first_time, first_sample in (
                (
                    "u",
                    u,
                    self.max_u,
                    self.nonfinite_u,
                    self.first_u_time,
                    self.first_u_sample,
                ),
                (
                    "w",
                    w,
                    self.max_w,
                    self.nonfinite_w,
                    self.first_w_time,
                    self.first_w_sample,
                ),
            ):
                del state_name
                finite = torch.isfinite(state)
                self.inf_count += int(torch.isinf(state).sum())
                self.nan_count += int(torch.isnan(state).sum())
                nonfinite.logical_or_(~finite.all(dim=0))
                magnitude = torch.where(
                    finite,
                    torch.abs(state),
                    torch.full_like(state, float("inf")),
                )
                maxima.copy_(torch.maximum(maxima, magnitude.amax(dim=0)))
                crossed = magnitude > CHECKPOINT_STATE_MAGNITUDE_BOUND
                rows = self._first_rows(crossed)
                candidates = rows < batch
                earlier = (first_time < 0) | (timestep < first_time) | (
                    (timestep == first_time)
                    & (sample_start + rows < first_sample)
                )
                update = candidates & earlier
                first_time[update] = timestep
                first_sample[update] = sample_start + rows[update]

            now_active = active | (
                (torch.abs(u) > CHECKPOINT_STATE_MAGNITUDE_BOUND)
                | (torch.abs(w) > CHECKPOINT_STATE_MAGNITUDE_BOUND)
                | ~torch.isfinite(u)
                | ~torch.isfinite(w)
            )
            newly_active = now_active & ~active
            spike = spikes[:, timestep, :].to(torch.bool)
            self.post_count += now_active.sum(dim=0)
            self.post_spikes += (now_active & spike).sum(dim=0)
            self.post_starts += newly_active.sum(dim=0)
            self.post_transitions += (
                previous_active & now_active & (spike != previous_spike)
            ).sum(dim=0)
            previous_active = now_active
            previous_spike = spike
            active = now_active

        crossed_steps = (
            (torch.abs(u_steps) > CHECKPOINT_STATE_MAGNITUDE_BOUND)
            | (torch.abs(w_steps) > CHECKPOINT_STATE_MAGNITUDE_BOUND)
            | ~torch.isfinite(u_steps)
            | ~torch.isfinite(w_steps)
        )
        active_steps = torch.cumsum(crossed_steps.to(torch.int64), dim=1) > 0
        decisions = active_steps.sum(dim=1)
        ones = (active_steps & spikes.to(torch.bool)).sum(dim=1)
        eligible = active_steps[:, 1:, :] & active_steps[:, :-1, :]
        transitions = (
            eligible
            & (
                spikes[:, 1:, :].to(torch.bool)
                != spikes[:, :-1, :].to(torch.bool)
            )
        ).sum(dim=1)
        eligible_count = eligible.sum(dim=1)
        divergent_samples = decisions > 0
        always = divergent_samples & (ones == decisions)
        never = divergent_samples & (ones == 0)
        alternating = (
            divergent_samples
            & ~always
            & ~never
            & (eligible_count > 0)
            & (transitions == eligible_count)
        )
        mixed = divergent_samples & ~always & ~never & ~alternating
        self.sample_always += always.sum(dim=0)
        self.sample_never += never.sum(dim=0)
        self.sample_alternating += alternating.sum(dim=0)
        self.sample_mixed += mixed.sum(dim=0)

    def report(self, layer_index: int) -> dict[str, object]:
        divergent = torch.maximum(self.max_u, self.max_w) > (
            CHECKPOINT_STATE_MAGNITUDE_BOUND
        )
        neurons = []
        behavior_counts: defaultdict[str, int] = defaultdict(int)
        for neuron in torch.nonzero(divergent, as_tuple=False).flatten().tolist():
            post_count = int(self.post_count[neuron])
            post_spikes = int(self.post_spikes[neuron])
            transitions = int(self.post_transitions[neuron])
            starts = int(self.post_starts[neuron])
            if post_count and post_spikes == post_count:
                behavior = "always_firing"
            elif post_count and post_spikes == 0:
                behavior = "never_firing"
            elif post_count > starts and transitions == post_count - starts:
                behavior = "alternating"
            else:
                behavior = "mixed"
            behavior_counts[behavior] += 1
            u_key = (
                int(self.first_u_time[neuron]),
                int(self.first_u_sample[neuron]),
                "u",
            )
            w_key = (
                int(self.first_w_time[neuron]),
                int(self.first_w_sample[neuron]),
                "w",
            )
            candidates = [key for key in (u_key, w_key) if key[0] >= 0]
            first = min(candidates) if candidates else (-1, -1, "none")
            neurons.append(
                {
                    "neuron": neuron,
                    "a": float(self.layer.a64[neuron]),
                    "b": float(self.layer.b64[neuron]),
                    "alpha": float(self.layer.alpha64[neuron]),
                    "beta": float(self.layer.beta64[neuron]),
                    "max_abs_u": float(self.max_u[neuron]),
                    "max_abs_w": float(self.max_w[neuron]),
                    "first_excursion_state": first[2],
                    "first_excursion_timestep": first[0],
                    "first_excursion_sample": first[1],
                    "mean_firing_rate": float(self.spike_count[neuron])
                    / (self.samples * self.timesteps),
                    "post_excursion_firing_rate": post_spikes / post_count,
                    "post_excursion_behavior": behavior,
                    "post_excursion_sample_behavior_counts": {
                        "always_firing": int(self.sample_always[neuron]),
                        "never_firing": int(self.sample_never[neuron]),
                        "alternating": int(self.sample_alternating[neuron]),
                        "mixed": int(self.sample_mixed[neuron]),
                    },
                    "post_excursion_decisions": post_count,
                    "post_excursion_sequence_starts": starts,
                    "nonfinite_u": bool(self.nonfinite_u[neuron]),
                    "nonfinite_w": bool(self.nonfinite_w[neuron]),
                }
            )
        return {
            "layer": layer_index,
            "neuron_count": self.layer.a64.numel(),
            "divergent_neuron_count": int(divergent.sum()),
            "divergent_u_count": int(
                (self.max_u > CHECKPOINT_STATE_MAGNITUDE_BOUND).sum()
            ),
            "divergent_w_count": int(
                (self.max_w > CHECKPOINT_STATE_MAGNITUDE_BOUND).sum()
            ),
            "max_abs_u": float(self.max_u.max()),
            "max_abs_w": float(self.max_w.max()),
            "spike_behavior_definition": (
                "classified after each sample's first |u| or |w| excursion; "
                "always/never require every post-excursion decision, "
                "alternating requires every eligible adjacent decision to flip"
            ),
            "behavior_counts": dict(sorted(behavior_counts.items())),
            "float64_inf_count": self.inf_count,
            "float64_nan_count": self.nan_count,
            "divergent_neurons": neurons,
        }


class SaturationStats:
    def __init__(self, divergent_masks: list[torch.Tensor]):
        self.divergent_masks = divergent_masks
        self.counts: defaultdict[str, int] = defaultdict(int)

    def record(
        self,
        layer_index: int,
        key: str,
        below_or_above: torch.Tensor,
    ) -> None:
        if below_or_above.shape[-1] != self.divergent_masks[layer_index].numel():
            raise ValueError("saturation tensor does not end in the neuron axis")
        mask = self.divergent_masks[layer_index]
        self.counts[f"layer{layer_index}_{key}_divergent"] += int(
            below_or_above[..., mask].sum()
        )
        self.counts[f"layer{layer_index}_{key}_other"] += int(
            below_or_above[..., ~mask].sum()
        )

    def report(self) -> dict[str, object]:
        by_group = {"divergent": 0, "other": 0}
        for key, count in self.counts.items():
            by_group["divergent" if key.endswith("_divergent") else "other"] += count
        return {"by_operation": dict(self.counts), "by_neuron_group": by_group}


def _round_away(value: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * torch.floor(torch.abs(value) + 0.5)


def _round_divide(value: torch.Tensor, denominator: int) -> torch.Tensor:
    magnitude = (torch.abs(value) + denominator // 2) // denominator
    return torch.where(value < 0, -magnitude, magnitude)


def _fixed_layer(
    x: torch.Tensor,
    layer: LayerData,
    config: AutoFormat,
    layer_index: int,
    stats: SaturationStats | None,
) -> torch.Tensor:
    formats = config.formats()
    state_fmt = formats["state"]
    drive_fmt = formats["drive"]
    decay_fmt = formats["decay"]
    coupling_fmt = formats["coupling"]
    gain_fmt = formats["gain"]
    bias_fmt = formats["bias"]
    current = F.linear(x.to(torch.float64), layer.folded_weight64)

    def quantize(value: torch.Tensor, fmt: FixedFormat, key: str) -> torch.Tensor:
        rounded = _round_away(value * fmt.scale)
        if stats is not None:
            stats.record(
                layer_index,
                key,
                (rounded < fmt.minimum) | (rounded > fmt.maximum),
            )
        return torch.clamp(rounded, fmt.minimum, fmt.maximum).to(torch.int64)

    def saturate(value: torch.Tensor, fmt: FixedFormat, key: str) -> torch.Tensor:
        if stats is not None:
            stats.record(
                layer_index,
                key,
                (value < fmt.minimum) | (value > fmt.maximum),
            )
        return torch.clamp(value, fmt.minimum, fmt.maximum)

    alpha = quantize(layer.alpha64, decay_fmt, "alpha")
    beta = quantize(layer.beta64, decay_fmt, "beta")
    coupling = quantize(layer.a64, coupling_fmt, "a")
    gain = quantize(layer.b64, gain_fmt, "b")
    bias = quantize(layer.folded_bias64, bias_fmt, "bias")
    bias_drive = saturate(
        _round_divide(bias * drive_fmt.scale, bias_fmt.scale),
        drive_fmt,
        "bias_to_drive",
    )

    def multiply(
        parameter: torch.Tensor,
        state: torch.Tensor,
        parameter_format: FixedFormat,
        key: str,
    ) -> torch.Tensor:
        return saturate(
            _round_divide(parameter * state, parameter_format.scale),
            state_fmt,
            key,
        )

    u = torch.zeros((x.shape[0], layer.a64.numel()), dtype=torch.int64)
    w = torch.zeros_like(u)
    spike = torch.zeros_like(u, dtype=torch.bool)
    spikes = []
    for timestep in range(x.shape[1]):
        reset = spike.to(torch.int64) * state_fmt.scale
        input_fixed = quantize(
            current[:, timestep, :], drive_fmt, "input"
        )
        drive = saturate(
            input_fixed + bias_drive, drive_fmt, "drive"
        )
        drive_state = saturate(
            _round_divide(drive * state_fmt.scale, drive_fmt.scale),
            state_fmt,
            "drive_to_state",
        )
        w_beta = multiply(beta, w, decay_fmt, "w_beta")
        w_a = multiply(coupling, u, coupling_fmt, "w_a")
        w_b = multiply(gain, reset, gain_fmt, "w_b")
        w = saturate(
            saturate(w_beta + w_a, state_fmt, "w_accumulate_a") + w_b,
            state_fmt,
            "w_accumulate_b",
        )
        u_reset = saturate(u - reset, state_fmt, "u_reset")
        drive_minus_w = saturate(
            drive_state - w, state_fmt, "drive_minus_w"
        )
        u_decay = multiply(alpha, u_reset, decay_fmt, "u_decay")
        u_drive = multiply(
            decay_fmt.scale - alpha,
            drive_minus_w,
            decay_fmt,
            "u_drive",
        )
        u = saturate(
            u_decay + u_drive, state_fmt, "u_accumulate"
        )
        spike = u > state_fmt.scale
        spikes.append(spike.to(torch.float64))
    return torch.stack(spikes, dim=1)


def _replace(
    observed: torch.Tensor,
    mask: torch.Tensor,
    replacement: torch.Tensor | float,
) -> torch.Tensor:
    result = observed.clone()
    if isinstance(replacement, torch.Tensor):
        result[..., mask] = replacement[..., mask]
    else:
        result[..., mask] = replacement
    return result


def _sum_nonfinite(target: defaultdict[str, int], source: dict[str, int | bool]) -> None:
    for key, value in source.items():
        if key not in {"any_inf", "any_nan"}:
            target[key] += int(value)


def _nonfinite_report(counts: dict[str, int]) -> dict[str, object]:
    return {
        **counts,
        "any_inf": any(v for k, v in counts.items() if k.endswith("_inf")),
        "any_nan": any(v for k, v in counts.items() if k.endswith("_nan")),
    }


def census_and_float_accuracy(
    model: DivergenceModel,
    dataset: SHDDataset,
    *,
    samples: int,
    batch_size: int,
    random_seed: int,
) -> tuple[dict[str, object], list[torch.Tensor]]:
    accumulators = [CensusAccumulator(layer) for layer in model.layers]
    correct = {"float32_random_init": 0, "float32_zero_init": 0, "float64_zero_init": 0}
    nonfinite32 = {
        "float32_random_init": defaultdict(int),
        "float32_zero_init": defaultdict(int),
    }
    torch.manual_seed(random_seed)
    with torch.inference_mode():
        for start in range(0, samples, batch_size):
            stop = min(start + batch_size, samples)
            x, labels = dataset.batch(range(start, stop))
            random_output, random_stats = model.original_float32(
                x, random_init=True
            )
            _sum_nonfinite(nonfinite32["float32_random_init"], random_stats)
            correct["float32_random_init"] += int(
                (torch.argmax(random_output, dim=1) == labels).sum()
            )
            zero_output, zero_stats = model.original_float32(
                x, random_init=False
            )
            _sum_nonfinite(nonfinite32["float32_zero_init"], zero_stats)
            correct["float32_zero_init"] += int(
                (torch.argmax(zero_output, dim=1) == labels).sum()
            )

            current = x.to(torch.float64)
            for layer_index, (layer, accumulator) in enumerate(
                zip(model.layers, accumulators)
            ):
                spikes, u_steps, w_steps = model._float64_layer(current, layer)
                accumulator.observe(u_steps, w_steps, spikes, start)
                current = spikes
            output64 = model.readout64(current)
            correct["float64_zero_init"] += int(
                (torch.argmax(output64, dim=1) == labels).sum()
            )
            print(
                f"census/float completed {stop}/{samples}",
                file=sys.stderr,
                flush=True,
            )

    layer_reports = [
        accumulator.report(index)
        for index, accumulator in enumerate(accumulators)
    ]
    divergent_masks = [
        torch.maximum(accumulator.max_u, accumulator.max_w)
        > CHECKPOINT_STATE_MAGNITUDE_BOUND
        for accumulator in accumulators
    ]
    accuracy = {
        name: {
            "correct": count,
            "total": samples,
            "accuracy_percent": 100.0 * count / samples,
            "nonfinite": (
                _nonfinite_report(dict(nonfinite32[name]))
                if name in nonfinite32
                else {
                    "hidden_state_inf_count": sum(
                        int(layer["float64_inf_count"]) for layer in layer_reports
                    ),
                    "hidden_state_nan_count": sum(
                        int(layer["float64_nan_count"]) for layer in layer_reports
                    ),
                    "any_inf": any(
                        int(layer["float64_inf_count"]) for layer in layer_reports
                    ),
                    "any_nan": any(
                        int(layer["float64_nan_count"]) for layer in layer_reports
                    ),
                }
            ),
        }
        for name, count in correct.items()
    }
    return {
        "bound": CHECKPOINT_STATE_MAGNITUDE_BOUND,
        "split": str(SHD_TEST),
        "sample_count": samples,
        "layers": layer_reports,
        "float_accuracy": accuracy,
    }, divergent_masks


def auto_range(
    model: DivergenceModel,
    divergent_masks: list[torch.Tensor],
    calibration_samples: int,
) -> tuple[dict[str, int], dict[str, object]]:
    if calibration_samples < 64:
        raise ValueError("auto-range calibration requires at least 64 samples")
    x, _ = SHDDataset(SHD_TRAIN).batch(range(calibration_samples))
    current = x.to(torch.float64)
    maxima = {
        "state": 0.0,
        "input_drive": 0.0,
        "decay_params": 0.0,
        "coupling_params": 0.0,
        "gain_params": 0.0,
        "bias": 0.0,
    }
    layer_reports = []
    with torch.inference_mode():
        for layer_index, layer in enumerate(model.layers):
            summed_input = F.linear(current, layer.folded_weight64)
            drive = summed_input + layer.folded_bias64
            spikes, u_steps, w_steps = model._float64_layer(current, layer)
            per_neuron_max = torch.maximum(
                torch.abs(u_steps).amax(dim=(0, 1)),
                torch.abs(w_steps).amax(dim=(0, 1)),
            )
            calibration_divergent = per_neuron_max > (
                CHECKPOINT_STATE_MAGNITUDE_BOUND
            )
            excluded = divergent_masks[layer_index] | calibration_divergent
            included = ~excluded
            if not bool(included.any()):
                raise ValueError(f"all layer {layer_index} neurons diverge")
            state_max = float(per_neuron_max[included].max())
            maxima["state"] = max(maxima["state"], state_max)
            maxima["input_drive"] = max(
                maxima["input_drive"],
                float(torch.abs(summed_input).max()),
                float(torch.abs(drive).max()),
            )
            maxima["decay_params"] = max(
                maxima["decay_params"],
                float(torch.abs(layer.alpha64).max()),
                float(torch.abs(layer.beta64).max()),
            )
            maxima["coupling_params"] = max(
                maxima["coupling_params"], float(torch.abs(layer.a64).max())
            )
            maxima["gain_params"] = max(
                maxima["gain_params"], float(torch.abs(layer.b64).max())
            )
            maxima["bias"] = max(
                maxima["bias"], float(torch.abs(layer.folded_bias64).max())
            )
            layer_reports.append(
                {
                    "layer": layer_index,
                    "state_max_abs_over_included_neurons": state_max,
                    "full_test_divergent_excluded": int(
                        divergent_masks[layer_index].sum()
                    ),
                    "additional_calibration_divergent_excluded": int(
                        (calibration_divergent & ~divergent_masks[layer_index]).sum()
                    ),
                    "included_non_divergent_neurons": int(included.sum()),
                }
            )
            current = spikes
    bits = {name: _integer_bits(value) for name, value in maxima.items()}
    return bits, {
        "mode": "maximum over non-divergent neurons",
        "state_selection": (
            "maximum |u| or |w| over the 64-sample SHD TRAIN calibration, "
            "excluding the union of full-test divergent neurons and any "
            "additional calibration neurons crossing the unchanged 1e6 bound"
        ),
        "calibration_split": str(SHD_TRAIN),
        "calibration_samples": calibration_samples,
        "integer_bit_rule": (
            "magnitude bits excluding sign = max(0, ceil(log2(max_abs)) + 1 headroom)"
        ),
        "measured_max_abs": maxima,
        "integer_magnitude_bits": bits,
        "layers": layer_reports,
    }


def saturated_and_ablated(
    model: DivergenceModel,
    dataset: SHDDataset,
    divergent_masks: list[torch.Tensor],
    integer_bits: dict[str, int],
    *,
    samples: int,
    batch_size: int,
    state_bits: tuple[int, ...],
    param_bits: int,
) -> dict[str, object]:
    configurations = {
        width: AutoFormat(
            state_bits=width,
            param_bits=param_bits,
            state_int_bits=min(integer_bits["state"], width - 1),
            drive_int_bits=min(integer_bits["input_drive"], width - 1),
            decay_int_bits=integer_bits["decay_params"],
            coupling_int_bits=integer_bits["coupling_params"],
            gain_int_bits=integer_bits["gain_params"],
            bias_int_bits=integer_bits["bias"],
        )
        for width in state_bits
    }
    for width, config in configurations.items():
        for name, fmt in config.formats().items():
            if fmt.integer_bits >= fmt.bits:
                raise ValueError(
                    f"state width {width}: {name} needs sign + "
                    f"{fmt.integer_bits} magnitude bits"
                )
    counters = {
        width: {
            "baseline": 0,
            "divergent_forced_zero": 0,
            "divergent_forced_float64_pattern": 0,
        }
        for width in state_bits
    }
    saturation_stats = {
        width: SaturationStats(divergent_masks) for width in state_bits
    }
    float_zero_correct = 0
    with torch.inference_mode():
        for start in range(0, samples, batch_size):
            stop = min(start + batch_size, samples)
            x, labels = dataset.batch(range(start, stop))
            float_hidden = model.float64_hidden(x)

            float_zero_l0 = _replace(
                float_hidden[0], divergent_masks[0], 0.0
            )
            float_zero_l1, _, _ = model._float64_layer(
                float_zero_l0, model.layers[1]
            )
            float_zero_l1 = _replace(
                float_zero_l1, divergent_masks[1], 0.0
            )
            float_zero_output = model.readout64(float_zero_l1)
            float_zero_correct += int(
                (torch.argmax(float_zero_output, dim=1) == labels).sum()
            )

            for width, config in configurations.items():
                stats = saturation_stats[width]
                fixed_l0 = _fixed_layer(
                    x, model.layers[0], config, 0, stats
                )
                branches_l0 = {
                    "baseline": fixed_l0,
                    "divergent_forced_zero": _replace(
                        fixed_l0, divergent_masks[0], 0.0
                    ),
                    "divergent_forced_float64_pattern": _replace(
                        fixed_l0, divergent_masks[0], float_hidden[0]
                    ),
                }
                for name, branch_l0 in branches_l0.items():
                    fixed_l1 = _fixed_layer(
                        branch_l0,
                        model.layers[1],
                        config,
                        1,
                        stats if name == "baseline" else None,
                    )
                    replacement: torch.Tensor | float
                    if name == "divergent_forced_zero":
                        replacement = 0.0
                    elif name == "divergent_forced_float64_pattern":
                        replacement = float_hidden[1]
                    else:
                        replacement = fixed_l1
                    final_spikes = (
                        fixed_l1
                        if name == "baseline"
                        else _replace(
                            fixed_l1, divergent_masks[1], replacement
                        )
                    )
                    output = model.readout64(final_spikes)
                    counters[width][name] += int(
                        (torch.argmax(output, dim=1) == labels).sum()
                    )
            print(
                f"saturating/ablation completed {stop}/{samples}",
                file=sys.stderr,
                flush=True,
            )
    return {
        "float64_divergent_forced_zero": {
            "correct": float_zero_correct,
            "total": samples,
            "accuracy_percent": 100.0 * float_zero_correct / samples,
        },
        "fixed": {
            str(width): {
                "config": configurations[width].as_dict(),
                "auto_range_truncation": {
                    "state": integer_bits["state"] > width - 1,
                    "input_drive": integer_bits["input_drive"] > width - 1,
                    "requested_state_integer_magnitude_bits": integer_bits["state"],
                    "requested_input_drive_integer_magnitude_bits": integer_bits[
                        "input_drive"
                    ],
                    "applied_maximum_integer_magnitude_bits": width - 1,
                },
                "accuracy": {
                    name: {
                        "correct": count,
                        "total": samples,
                        "accuracy_percent": 100.0 * count / samples,
                    }
                    for name, count in counters[width].items()
                },
                "saturation_counts": saturation_stats[width].report(),
            }
            for width in state_bits
        },
    }


def _run_json(checkpoint: Path) -> dict[str, object] | None:
    path = checkpoint.parent.parent / "run.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "seed": raw.get("seed"),
        "checkpoint_epoch": raw.get("best_valid_epoch"),
        "test_accuracy_percent": 100.0 * float(raw["test_acc"]),
        "recorded_checkpoint_sha256": raw.get("checkpoint_sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--overflow", choices=("refuse", "saturate"), default="refuse"
    )
    parser.add_argument("--census-only", action="store_true")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--calibration-samples", type=int, default=DEFAULT_CALIBRATION_SAMPLES
    )
    parser.add_argument(
        "--state-bits", type=int, nargs="+", default=DEFAULT_STATE_BITS
    )
    parser.add_argument("--param-bits", type=int, default=DEFAULT_PARAM_BITS)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.samples is not None and args.samples <= 0):
        raise ValueError("sample and batch counts must be positive")

    started = time.perf_counter()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model = DivergenceModel(checkpoint)
    dataset = SHDDataset(SHD_TEST)
    samples = len(dataset) if args.samples is None else args.samples
    if samples > len(dataset):
        raise ValueError("requested samples exceed SHD TEST")
    seed = args.random_seed if args.random_seed is not None else _infer_seed(checkpoint)

    # Preserve the historical default refusal before running the expensive
    # full analysis.  The diagnostic itself does not alter the bound.
    preflight, _ = census_and_float_accuracy(
        model,
        dataset,
        samples=min(30, samples),
        batch_size=min(args.batch_size, 30, samples),
        random_seed=seed,
    )
    preflight_divergent = any(
        int(layer["divergent_neuron_count"]) for layer in preflight["layers"]
    )
    if preflight_divergent and args.overflow == "refuse":
        raise RuntimeError(
            "unstable checkpoint refused by unchanged 1e6 preflight; "
            "use explicit --overflow saturate only for the labelled "
            "chip-saturation experiment"
        )

    census, divergent_masks = census_and_float_accuracy(
        model,
        dataset,
        samples=samples,
        batch_size=args.batch_size,
        random_seed=seed,
    )
    report: dict[str, object] = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "run_json": _run_json(checkpoint),
        "hidden_width": model.hidden_size,
        "random_init_seed": seed,
        "overflow_mode": args.overflow,
        "guard_bound_unchanged": CHECKPOINT_STATE_MAGNITUDE_BOUND,
        "census": census,
    }
    if not args.census_only:
        if args.overflow != "saturate":
            raise RuntimeError("fixed divergence experiment requires --overflow saturate")
        integer_bits, auto_report = auto_range(
            model, divergent_masks, args.calibration_samples
        )
        report["auto_range"] = auto_report
        report["saturating_and_ablation"] = saturated_and_ablated(
            model,
            dataset,
            divergent_masks,
            integer_bits,
            samples=samples,
            batch_size=args.batch_size,
            state_bits=tuple(args.state_bits),
            param_bits=args.param_bits,
        )
    report["elapsed_seconds"] = time.perf_counter() - started
    args.report.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.report.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
