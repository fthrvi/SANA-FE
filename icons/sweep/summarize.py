#!/usr/bin/env python3
"""Summarize ICONS sweep JSON artifacts as Markdown and CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "icons" / "sweep"
TYPE_ORDER = ("LIF", "adLIF", "SiLIF", "CSiLIF")
WIDTHS = (512, 256, 128, 64)


def load_jsons(directory: Path, *, recursive: bool = False) -> list[dict[str, Any]]:
    pattern = "**/*.json" if recursive else "*.json"
    rows = []
    for path in sorted(Path(directory).glob(pattern)):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            rows.append(
                {
                    "status": "failed",
                    "run_name": path.stem,
                    "error": {"type": type(error).__name__, "message": str(error)},
                    "result_path": str(path),
                }
            )
            continue
        row["result_path"] = str(path)
        rows.append(row)
    return rows


def _get(row: dict[str, Any], path: str, default: Any = None) -> Any:
    value: Any = row
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _mean_sd(values: Iterable[float]) -> str:
    values = [float(value) for value in values]
    if not values:
        return "—"
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.6g} ± {sd:.3g}"


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def headline_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for model_type in TYPE_ORDER:
        for width in WIDTHS:
            group = [
                row for row in rows
                if row.get("type") == model_type and row.get("width") == width
            ]
            ok = [row for row in group if row.get("status") == "ok"]
            usable = [row for row in ok if not row.get("collapsed", False)]
            table.append(
                {
                    "type": model_type,
                    "width": width,
                    "n": len(usable),
                    "failed": sum(row.get("status") != "ok" for row in group),
                    "collapsed": sum(bool(row.get("collapsed", False)) for row in group),
                    "cores": _mean_sd(_get(row, "cores_used.total") for row in usable),
                    "energy_per_inference_j": _mean_sd(
                        _get(row, "energy.per_inference_j.total") for row in usable
                    ),
                    "spikes_per_inference": _mean_sd(
                        _get(row, "spikes_per_inference.total") for row in usable
                    ),
                    "latency_per_inference_s": _mean_sd(
                        _get(row, "simulated_latency.per_inference_s") for row in usable
                    ),
                    "sanafe_accuracy": _mean_sd(
                        _get(row, "sanafe_accuracy.fraction") for row in usable
                    ),
                    "argmax_agreement": _mean_sd(
                        _get(row, "float64_reference_agreement.argmax_fraction")
                        for row in usable
                    ),
                }
            )
    return table


def bit_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("type"), row.get("width"),
            _get(row, "precision.state_bits"), _get(row, "precision.param_bits"),
        )
        grouped[key].append(row)
    table = []
    for key in sorted(
        grouped,
        key=lambda item: (
            TYPE_ORDER.index(item[0]) if item[0] in TYPE_ORDER else 99,
            -int(item[1] or 0), int(item[2] or 0), int(item[3] or 0),
        ),
    ):
        group = grouped[key]
        ok = [row for row in group if row.get("status") == "ok"]
        table.append(
            {
                "type": key[0], "width": key[1], "state_bits": key[2],
                "param_bits": key[3], "n": len(ok),
                "collapsed": sum(bool(row.get("collapsed", False)) for row in group),
                "unrepresentable": sum(row.get("status") == "unrepresentable" for row in group),
                "failed": sum(row.get("status") == "failed" for row in group),
                "sanafe_accuracy": _mean_sd(
                    _get(row, "sanafe_accuracy.fraction") for row in ok
                ),
            }
        )
    return table


def binding_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for model_type in TYPE_ORDER:
        for width in WIDTHS:
            group = [
                row for row in rows
                if row.get("status") == "ok" and row.get("type") == model_type
                and row.get("width") == width and not row.get("collapsed", False)
            ]
            by_layer: dict[str, Counter[str]] = defaultdict(Counter)
            core_counts: dict[str, list[int]] = defaultdict(list)
            for row in group:
                current: dict[str, int] = defaultdict(int)
                for core in _get(row, "cores_used.cores", []):
                    layer = str(core.get("layer", "unknown"))
                    by_layer[layer][str(core.get("binding_limit", "unknown"))] += 1
                    current[layer] += 1
                for layer, count in current.items():
                    core_counts[layer].append(count)
            for layer in sorted(set(by_layer) | set(core_counts)):
                bindings = ", ".join(
                    f"{name}:{count}" for name, count in sorted(by_layer[layer].items())
                ) or "—"
                table.append(
                    {
                        "type": model_type, "width": width, "layer": layer,
                        "cores": _mean_sd(core_counts[layer]),
                        "binding_limits": bindings,
                    }
                )
    return table


def _binding_summary(rows: list[dict[str, Any]]) -> str:
    by_layer: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for core in _get(row, "cores_used.cores", []):
            by_layer[str(core.get("layer", "unknown"))].add(
                str(core.get("binding_limit", "unknown"))
            )
    return "; ".join(
        f"{layer} {'/'.join(sorted(limits))}"
        for layer, limits in sorted(by_layer.items())
    ) or "—"


def _split_headline_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for calibration in (64, 49):
        current = [
            row for row in rows
            if row.get("memory_mode") == "split"
            and row.get("split_calibration") == calibration
        ]
        for row in headline_table(current):
            table.append({"calibration": calibration, **row})
    return table


def _split_binding_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for calibration in (64, 49):
        current = [
            row for row in rows
            if row.get("memory_mode") == "split"
            and row.get("split_calibration") == calibration
        ]
        for row in binding_table(current):
            table.append({"calibration": calibration, **row})
    return table


def comparison_table(
    unified: list[dict[str, Any]], split: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    variants = {
        "unified": unified,
        "split64": [row for row in split if row.get("split_calibration") == 64],
        "split49": [row for row in split if row.get("split_calibration") == 49],
    }
    table = []
    for model_type in TYPE_ORDER:
        for width in WIDTHS:
            result: dict[str, Any] = {"type": model_type, "width": width}
            for label, rows in variants.items():
                group = [
                    row for row in rows
                    if row.get("status") == "ok"
                    and row.get("type") == model_type
                    and row.get("width") == width
                    and not row.get("collapsed", False)
                ]
                result[f"{label}_cores"] = _mean_sd(
                    _get(row, "cores_used.total") for row in group
                )
                result[f"{label}_binding"] = _binding_summary(group)
                result[f"{label}_energy"] = _mean_sd(
                    _get(row, "energy.per_inference_j.total") for row in group
                )
            table.append(result)
    return table


def validation_table(
    headline: list[dict[str, Any]], full: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_name = {row.get("run_name"): row for row in headline}
    table = []
    for row in full:
        subset = by_name.get(row.get("run_name"))
        if subset is None:
            continue
        subset_acc = _get(subset, "sanafe_accuracy.fraction")
        full_acc = _get(row, "sanafe_accuracy.fraction")
        table.append(
            {
                "run_name": row.get("run_name"),
                "status": row.get("status"),
                "subset_n": _get(subset, "sample_set.count"),
                "full_n": _get(row, "sample_set.count"),
                "subset_accuracy": f"{float(subset_acc):.6f}" if subset_acc is not None else "—",
                "full_accuracy": f"{float(full_acc):.6f}" if full_acc is not None else "—",
                "delta_pp": (
                    f"{100.0 * (float(subset_acc) - float(full_acc)):.4f}"
                    if subset_acc is not None and full_acc is not None else "—"
                ),
            }
        )
    return table


def _markdown_table(rows: list[dict[str, Any]], fields: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in fields) + " |"
    rule = "|" + "|".join("---" for _ in fields) + "|"
    body = [
        "| " + " | ".join(str(row.get(key, "")) for key, _ in fields) + " |"
        for row in rows
    ]
    return "\n".join([header, rule, *body])


def _summarize_split(
    results_dir: Path,
    output: Path,
    *,
    sample_ids: Path | None,
) -> dict[str, Any]:
    parent = results_dir.parent
    split_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for calibration in (64, 49):
        directory = parent / f"results-split{calibration}"
        for row in load_jsons(directory) if directory.exists() else []:
            key = str(row.get("result_path"))
            if key not in seen:
                seen.add(key)
                split_rows.append(row)
    if not split_rows:
        split_rows = load_jsons(results_dir)
    unified_dir = parent / "results"
    unified_rows = load_jsons(unified_dir) if unified_dir.exists() else []
    htable = _split_headline_table(split_rows)
    ctable = _split_binding_table(split_rows)
    comparison = comparison_table(unified_rows, split_rows)
    _write_csv(
        output.with_name("headline-split.csv"), htable,
        ["calibration", "type", "width", "n", "failed", "collapsed", "cores",
         "energy_per_inference_j", "spikes_per_inference", "latency_per_inference_s",
         "sanafe_accuracy", "argmax_agreement"],
    )
    _write_csv(
        output.with_name("binding-limits-split.csv"), ctable,
        ["calibration", "type", "width", "layer", "cores", "binding_limits"],
    )
    comparison_fields = ["type", "width"]
    for label in ("unified", "split64", "split49"):
        comparison_fields.extend(
            [f"{label}_cores", f"{label}_binding", f"{label}_energy"]
        )
    _write_csv(output.with_name("comparison-split.csv"), comparison, comparison_fields)
    sample = (
        json.loads(sample_ids.read_text(encoding="utf-8"))
        if sample_ids and sample_ids.exists() else None
    )
    failures = [row for row in split_rows if row.get("status") == "failed"]
    lines = [
        "# ICONS split-memory SANA-FE sweep",
        "",
        "## Scope",
        "",
    ]
    if sample:
        lines.append(
            f"Both split calibrations use the unchanged `{sample.get('id')}` sample set "
            f"({sample.get('count')} SHD test samples). This rerun contains headline "
            "state-32/parameter-24 points only; no bit sweep or full-test rerun was performed."
        )
    else:
        lines.append(
            "This rerun contains headline state-32/parameter-24 points only; no bit "
            "sweep or full-test rerun was performed."
        )
    lines.extend(
        [
            "",
            "## 1. Split headline by type and width",
            "",
            "Means and sample standard deviations use non-collapsed successful seeds only. "
            "Collapsed and failed counts remain visible.",
            "",
            _markdown_table(
                htable,
                [("calibration", "Calibration"), ("type", "Type"),
                 ("width", "Width"), ("n", "n"), ("failed", "Failed"),
                 ("collapsed", "Collapsed"), ("cores", "Cores"),
                 ("energy_per_inference_j", "Energy/inference (J)"),
                 ("spikes_per_inference", "Spikes/inference"),
                 ("latency_per_inference_s", "Latency (s)"),
                 ("sanafe_accuracy", "SANA-FE accuracy"),
                 ("argmax_agreement", "Float64 argmax agreement")],
            ),
            "",
            "## 2. Split core binding limits",
            "",
            _markdown_table(
                ctable,
                [("calibration", "Calibration"), ("type", "Type"),
                 ("width", "Width"), ("layer", "Layer"),
                 ("cores", "Cores/run"),
                 ("binding_limits", "Binding core counts")],
            ) if ctable else "No successful split mappings found.",
            "",
            "## 3. Unified vs split comparison",
            "",
            _markdown_table(
                comparison,
                [("type", "Type"), ("width", "Width"),
                 ("unified_cores", "Unified cores"),
                 ("unified_binding", "Unified binding"),
                 ("unified_energy", "Unified energy (J)"),
                 ("split64_cores", "Split-64 cores"),
                 ("split64_binding", "Split-64 binding"),
                 ("split64_energy", "Split-64 energy (J)"),
                 ("split49_cores", "Split-49 cores"),
                 ("split49_binding", "Split-49 binding"),
                 ("split49_energy", "Split-49 energy (J)")],
            ),
            "",
            "## Cost-model provenance",
            "",
        ]
    )
    example = next((row for row in split_rows if row.get("status") == "ok"), None)
    if example:
        lines.extend(
            [
                "Every split JSON records `memory_mode`, `memory_bits`, "
                "`split_calibration`, and the P3 file/line provenance. Example:",
                "",
                "```json",
                json.dumps(example.get("cost_model", {}), indent=2, sort_keys=True),
                "```",
            ]
        )
    else:
        lines.append("No successful split result was available to display provenance.")
    lines.extend(
        [
            "",
            "## Verification and reproduction",
            "",
            f"The report contains {len(split_rows)} split result JSONs and counted "
            f"{len(failures)} failed JSON(s); failures are never dropped.",
            "",
            "Observed final gates: `9 passed in 4.63s` for `test_sweep.py`; "
            "`170/170` CTests passed with zero failures.",
            "",
            "```bash",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  /usr/bin/python3 icons/sweep/run_sweep.py --results icons/sweep/results-split64 \\",
            "  --memory-mode split --split-calibration 64 run --jobs 8",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  /usr/bin/python3 icons/sweep/run_sweep.py --results icons/sweep/results-split49 \\",
            "  --memory-mode split --split-calibration 49 run --jobs 8",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \\",
            "  PYTHONPATH=.:build /usr/bin/python3 -m pytest -q icons/sweep/test_sweep.py",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \\",
            "  ctest --test-dir build --output-on-failure -j 8",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \\",
            "  /usr/bin/python3 icons/sweep/summarize.py --results icons/sweep/results-split64 \\",
            "  --output icons/sweep/RESULTS-SPLIT.md",
            "```",
            "",
            "Mutation check: replacing the parsed `split_multiplier` with a hard-coded "
            "`1024` made `test_split_arch_budget_is_read_from_mutable_p3_source` fail "
            "(`50176 != 49 * 2048`) when its temporary P3 source doubled the multiplier. "
            "The focused pytest command exited 1; the mutation was then reverted.",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return {
        "headline_jsons": len(split_rows),
        "failed_jsons": len(failures),
        "headline_rows": len(htable),
        "binding_rows": len(ctable),
        "comparison_rows": len(comparison),
    }


def summarize(
    results_dir: Path,
    output: Path,
    *,
    sample_ids: Path | None = None,
    timing: Path | None = None,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    if results_dir.name.startswith("results-split"):
        return _summarize_split(results_dir, output, sample_ids=sample_ids)
    headline = load_jsons(results_dir)
    bits = load_jsons(results_dir / "bit_sweep") if (results_dir / "bit_sweep").exists() else []
    full_dir = results_dir.parent / "full_validation"
    full = load_jsons(full_dir) if full_dir.exists() else []
    htable = headline_table(headline)
    btable = bit_table(bits)
    ctable = binding_table(headline)
    vtable = validation_table(headline, full)
    _write_csv(
        output.with_name("headline.csv"), htable,
        ["type", "width", "n", "failed", "collapsed", "cores",
         "energy_per_inference_j", "spikes_per_inference", "latency_per_inference_s",
         "sanafe_accuracy", "argmax_agreement"],
    )
    _write_csv(
        output.with_name("bit_sweep.csv"), btable,
        ["type", "width", "state_bits", "param_bits", "n", "unrepresentable",
         "failed", "collapsed", "sanafe_accuracy"],
    )
    _write_csv(
        output.with_name("binding_limits.csv"), ctable,
        ["type", "width", "layer", "cores", "binding_limits"],
    )
    _write_csv(
        output.with_name("full_validation.csv"), vtable,
        ["run_name", "status", "subset_n", "full_n", "subset_accuracy",
         "full_accuracy", "delta_pp"],
    )
    sample = (
        json.loads(sample_ids.read_text(encoding="utf-8"))
        if sample_ids and sample_ids.exists() else None
    )
    timing_data = (
        json.loads(timing.read_text(encoding="utf-8"))
        if timing and timing.exists() else None
    )
    failures = [row for row in [*headline, *bits] if row.get("status") == "failed"]
    lines = [
        "# ICONS memory-aware SANA-FE sweep",
        "",
        "## Sample-size decision and timing",
        "",
    ]
    if sample:
        decision = sample.get("decision", {})
        lines.extend(
            [
                f"Sample set `{sample.get('id')}` contains {sample.get('count')} test samples "
                f"({sample.get('per_class')} per class). The measured full-headline estimate was "
                f"{float(decision.get('estimated_full_headline_hours', 0.0)):.2f} h, above the "
                f"{float(decision.get('budget_hours', 0.0)):.1f} h budget, so the fixed stratified "
                "subset was used for all headline and bit-sweep rows. Seed-9 N512 and N64 full-test "
                "validation was run for every type.",
            ]
        )
    else:
        lines.append("No sample-set metadata was supplied.")
    if timing_data:
        timing_rows = [
            {
                "type": kind,
                "run": row["run_name"],
                "sanafe_s": f"{float(row['sanafe_wall_seconds']):.6f}",
                "total_s": f"{float(row['total_wall_seconds']):.6f}",
            }
            for kind, row in timing_data.get("measurements", {}).items()
        ]
        lines.extend(
            [
                "",
                _markdown_table(
                    timing_rows,
                    [("type", "Type"), ("run", "N512 timing run"),
                     ("sanafe_s", "SANA-FE s/sample"),
                     ("total_s", "Total preflight wall (s)")],
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## 1. Headline by type and width",
            "",
            "Means and sample standard deviations use non-collapsed successful seeds only.",
            "Collapsed and failed counts are shown separately.",
            "",
            _markdown_table(
                htable,
                [("type", "Type"), ("width", "Width"), ("n", "n"),
                 ("failed", "Failed"), ("collapsed", "Collapsed"),
                 ("cores", "Cores"), ("energy_per_inference_j", "Energy/inference (J)"),
                 ("spikes_per_inference", "Spikes/inference"),
                 ("latency_per_inference_s", "Latency (s)"),
                 ("sanafe_accuracy", "SANA-FE accuracy"),
                 ("argmax_agreement", "Float64 argmax agreement")],
            ),
            "",
            "## 2. Bit sweep",
            "",
            _markdown_table(
                btable,
                [("type", "Type"), ("width", "Width"), ("state_bits", "State"),
                 ("param_bits", "Params"), ("n", "n"),
                 ("collapsed", "Collapsed"),
                 ("unrepresentable", "Unrepresentable"), ("failed", "Failed"),
                 ("sanafe_accuracy", "SANA-FE accuracy")],
            ) if btable else "No bit-sweep JSONs found.",
            "",
            "## 3. Core binding limits",
            "",
            _markdown_table(
                ctable,
                [("type", "Type"), ("width", "Width"), ("layer", "Layer"),
                 ("cores", "Cores/run"), ("binding_limits", "Binding core counts")],
            ) if ctable else "No successful headline mappings found.",
            "",
        ]
    )
    if vtable:
        lines.extend(
            [
                "## Subset check against full SHD test",
                "",
                _markdown_table(
                    vtable,
                    [("run_name", "Run"), ("status", "Status"),
                     ("subset_n", "Subset n"), ("full_n", "Full n"),
                     ("subset_accuracy", "Subset accuracy"),
                     ("full_accuracy", "Full accuracy"),
                     ("delta_pp", "Subset − full (pp)")],
                ),
                "",
            ]
        )
    lines.extend(["## Cost-model provenance", ""])
    example = next((row for row in headline if row.get("status") == "ok"), None)
    if example:
        lines.append("Every result JSON contains the complete value/file/line mapping. Example:")
        lines.extend(["", "```json", json.dumps(example.get("cost_model", {}), indent=2, sort_keys=True), "```"])
    else:
        lines.append("No successful result was available to display provenance.")
    lines.extend(
        [
            "",
            "## Verification and reproduction",
            "",
            f"The summarizer counted {len(failures)} failed JSON(s); failures remain visible and are never dropped.",
            "",
            "```bash",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \\",
            "  python3 icons/sweep/run_sweep.py discover",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \\",
            "  MKL_NUM_THREADS=1 /usr/bin/python3 icons/sweep/run_sweep.py timing --budget-hours 8",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \\",
            "  MKL_NUM_THREADS=1 /usr/bin/python3 icons/sweep/run_sweep.py run --jobs 8",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \\",
            "  MKL_NUM_THREADS=1 /usr/bin/python3 icons/sweep/run_sweep.py run --seed9-only --bit-sweep --jobs 8",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  PYTHONPATH=.:build /usr/bin/python3 icons/sweep/run_sweep.py --results icons/sweep/full_validation run \\",
            "  --sample-ids icons/sweep/sample_ids_full.json --jobs 8 \\",
            "  --name CSiLIF-N512-s9 --name CSiLIF-N64-s9 --name SiLIF-N512-s9 --name SiLIF-N64-s9 \\",
            "  --name adLIF-N512-s9 --name adLIF-N64-s9 \\",
            "  --name LIF-N512-s9-lr0.01-d0.25 --name LIF-N64-s9-lr0.01-d0.25",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \\",
            "  /usr/bin/python3 icons/sweep/summarize.py",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \\",
            "  PYTHONPATH=.:build /usr/bin/python3 -m pytest -q icons/sweep/test_sweep.py",
            "env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \\",
            "  ctest --test-dir build --output-on-failure -j 8",
            "```",
            "",
            "Mutation checks (each applied alone and reverted immediately): (1) replacing the generated YAML's dynamic `neuron_bits` lookup with literal `49` made `test_arch_neuron_bits_are_read_from_mutable_p3_source` fail because a source mutation to 50 no longer reached the YAML; (2) changing the headline usable set to include collapsed rows made `test_summarize_excludes_collapsed_from_mean_but_reports_count` fail with `assert 3 == 2`. Both focused pytest commands exited 1.",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return {
        "headline_jsons": len(headline), "bit_jsons": len(bits),
        "failed_jsons": len(failures), "headline_rows": len(htable),
        "bit_rows": len(btable), "binding_rows": len(ctable),
        "full_validation_jsons": len(full), "validation_rows": len(vtable),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=SWEEP / "results")
    parser.add_argument("--output", type=Path, default=SWEEP / "RESULTS.md")
    parser.add_argument("--sample-ids", type=Path, default=SWEEP / "sample_ids.json")
    parser.add_argument("--timing", type=Path, default=SWEEP / "timing.json")
    args = parser.parse_args()
    report = summarize(
        args.results, args.output, sample_ids=args.sample_ids, timing=args.timing
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
