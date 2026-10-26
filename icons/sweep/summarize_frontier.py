#!/usr/bin/env python3
"""Render SPEC-FRONTIER result CSVs and its compact Markdown report."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "icons" / "sweep"
TYPE_ORDER = ("LIF", "adLIF", "SiLIF", "CSiLIF")
HEADLINE_BITS = {"LIF": 49, "adLIF": 109, "SiLIF": 109, "CSiLIF": 97}
UNIFIED_BITS = 192 * 1024 * 8
SPLIT49_BITS = 49 * 1024


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}"


def mean_sd(values: list[float]) -> str:
    if not values:
        return "—"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.4f} ± {sd:.4f}"


def capacity(neuron_bits: int, fan_in: int | None = None) -> int:
    charge = neuron_bits if fan_in is None else neuron_bits + 8 * fan_in
    budget = SPLIT49_BITS if fan_in is None else UNIFIED_BITS
    return min(1024, budget // charge)


def bit_rows() -> list[dict]:
    rows = []
    for path in sorted((SWEEP / "results-bits-extra" / "bit_sweep").glob("*.json")):
        data = load(path)
        rows.append({
            "state_bits": data["precision"]["state_bits"],
            "param_bits": data["precision"]["param_bits"],
            "status": data["status"],
            "accuracy": data.get("sanafe_accuracy", {}).get("fraction"),
            "energy_per_inference_j": data.get("energy", {}).get("per_inference_j", {}).get("total"),
            "spikes_per_inference": data.get("spikes_per_inference", {}).get("total"),
            "result": str(path.relative_to(ROOT)),
        })
    rows.sort(key=lambda row: (row["state_bits"], row["param_bits"]))
    return rows


def sensitivity_rows() -> list[dict]:
    paths = sorted((SWEEP / "results-sensitivity").glob("*/*.json"))
    payloads = [(path, load(path)) for path in paths]
    ranks: dict[tuple[str, int], tuple[dict[str, int], dict[str, int]]] = {}
    for setting in sorted({path.parent.name for path, _ in payloads}):
        for width in (512, 256, 128, 64):
            group = [(path, data) for path, data in payloads
                     if path.parent.name == setting and data["width"] == width]
            baseline = sorted(group, key=lambda item: item[1]["sensitivity"]["baseline_energy_per_inference_j"])
            scaled = sorted(group, key=lambda item: item[1]["energy"]["per_inference_j"]["total"])
            ranks[(setting, width)] = (
                {item[1]["type"]: rank + 1 for rank, item in enumerate(baseline)},
                {item[1]["type"]: rank + 1 for rank, item in enumerate(scaled)},
            )
    rows = []
    for path, data in payloads:
        setting = path.parent.name
        width = data["width"]
        base_rank, scaled_rank = ranks[(setting, width)]
        sensitivity = data["sensitivity"]
        baseline = sensitivity["baseline_energy_per_inference_j"]
        scaled = data["energy"]["per_inference_j"]["total"]
        rows.append({
            "setting": setting,
            "component": sensitivity["component"],
            "factor": sensitivity["factor"],
            "type": data["type"],
            "width": width,
            "run_name": data["run_name"],
            "baseline_energy_j": baseline,
            "scaled_energy_j": scaled,
            "energy_change_j": scaled - baseline,
            "energy_change_percent": 100 * (scaled / baseline - 1),
            "baseline_rank": base_rank[data["type"]],
            "scaled_rank": scaled_rank[data["type"]],
            "ranking_changed": base_rank != scaled_rank,
            "result": str(path.relative_to(ROOT)),
        })
    return rows


def core_rows() -> list[dict]:
    rows = []
    for path in sorted((SWEEP / "results-cores").glob("*/*.json")):
        data = load(path)
        cores = data["cores_used"]
        hidden = [core for core in cores["cores"] if core["layer"].startswith("hidden")]
        rows.append({
            "setting": path.parent.name,
            "memory_mode": data["memory_mode"],
            "budget_bits": data["memory_bits"],
            "type": data["type"],
            "width": data["width"],
            "run_name": data["run_name"],
            "hidden0_cores": cores["per_layer"].get("hidden0", 0),
            "hidden1_cores": cores["per_layer"].get("hidden1", 0),
            "total_cores": cores["total"],
            "hidden_binding_limits": "+".join(sorted({core["binding_limit"] for core in hidden})),
            "neuron_bits": data["precision"]["field_precision"]["neuron_bits"],
            "energy_per_inference_j": data["energy"]["per_inference_j"]["total"],
            "result": str(path.relative_to(ROOT)),
        })
    return rows


def frontier_rows() -> list[dict]:
    rows = []
    for plan_path in sorted((SWEEP / "results-frontier" / "plans").glob("*.json")):
        plan = load(plan_path)
        headline = load(Path(plan["full_headline_path"]))
        minimum = load(Path(plan["full_minimum_path"]))
        bits = minimum["precision"]["field_precision"]["neuron_bits"]
        rows.append({
            "type": plan["type"],
            "width": plan["width"],
            "seed": plan["seed"],
            "run_name": plan["run_name"],
            "collapsed_precollapse_checkpoint": plan["collapsed"],
            "single_field_minima": json.dumps(plan["single_field_minima"], sort_keys=True, separators=(",", ":")),
            "final_fields": json.dumps(plan["final_fields"], sort_keys=True, separators=(",", ":")),
            "joint_steps": len(plan["joint_steps"]),
            "neuron_bits": bits,
            "split49_neurons_per_core": capacity(bits),
            "unified_fanin140_neurons_per_core": capacity(bits, 140),
            "unified_fanin700_neurons_per_core": capacity(bits, 700),
            "headline_full_accuracy": plan["full_headline_accuracy"],
            "minimum_full_accuracy": plan["full_minimum_accuracy"],
            "full_tolerance_pass": plan["full_tolerance_pass"],
            "headline_energy_per_inference_j": headline["energy"]["per_inference_j"]["total"],
            "minimum_energy_per_inference_j": minimum["energy"]["per_inference_j"]["total"],
            "plan": str(plan_path.relative_to(ROOT)),
        })
    return rows


def markdown(bits: list[dict], sensitivity: list[dict], cores: list[dict], frontier: list[dict]) -> str:
    def rank_text(values: dict[str, float]) -> str:
        ordered = sorted(TYPE_ORDER, key=lambda kind: (-values[kind], TYPE_ORDER.index(kind)))
        groups: list[list[str]] = []
        for kind in ordered:
            if groups and math.isclose(values[kind], values[groups[-1][0]], rel_tol=0.0, abs_tol=1e-12):
                groups[-1].append(kind)
            else:
                groups.append([kind])
        return " > ".join(" = ".join(group) for group in groups)

    manifest = load(SWEEP / "results-frontier" / "manifest.json")
    estimate = load(SWEEP / "results-frontier" / "timing-estimate.json")
    sensitivity_manifest = load(SWEEP / "results-sensitivity" / "manifest.json")
    def write_span(directory: Path) -> float:
        mtimes = [path.stat().st_mtime for path in directory.rglob("*.json")]
        return max(mtimes) - min(mtimes)

    bits_span = write_span(SWEEP / "results-bits-extra")
    cores_span = write_span(SWEEP / "results-cores")
    lines = [
        "# Precision–capacity frontier",
        "",
        "All runs were CPU-only with the GPU visibility variables blank, one OpenMP/MKL thread per worker, and at most eight workers. Existing reviewed result directories were read only. The detailed machine-readable tables are `bits-extra.csv`, `sensitivity.csv`, `cores-frontier.csv`, and `frontier.csv` beside this report.",
        "",
        "## Implementation and storage model",
        "",
        "The real plugin fields are the `Neuron` records at `plugins/lif_soma.cpp:550`, `plugins/adlif_soma.cpp:598`, `plugins/silif_soma.cpp:353`, and `plugins/silif_family.cpp:555`. The authoritative P3 matrix pins LIF/adLIF/SiLIF/C-SiLIF to 49/109/109/97 bits at `tests/unit/test_memory_aware_core.cpp:167`–`174`; its split and unified budget arithmetic is at lines 203–218 (also summarized in `icons/P3CORE.md:32`–`38`). The decomposition used here is:",
        "",
        "| type | stored fields at headline | fixed | derived bits |",
        "|---|---|---:|---:|",
        "| LIF | u 24; alpha, bias 12 | spike 1 | 49 |",
        "| adLIF | u, w 24; alpha, beta, a, b, bias 12 | spike 1 | 109 |",
        "| SiLIF | u, w 24; alpha, beta, a, b, bias 12 | spike 1 | 109 |",
        "| C-SiLIF | u_real, u_imag 24; alpha_real, alpha_imag, b, bias 12 | spike 1 | 97 |",
        "",
        "This exposes an inherited distinction: the finished arithmetic headline uses 32-bit state/24-bit parameters, while P3 storage capacity was calibrated as 24/12 plus a spike bit. Default invocations retain the exact prior architecture; field overrides alter the selected arithmetic format and the P3 storage charge. The mismatch is explicit rather than silently revising the reviewed headline totals.",
        "",
        "## B1 — adLIF N=512 seed 15 bit sweep",
        "",
        f"The observed JSON write span was {bits_span:.2f} s (startup before the first write is not captured).",
        "",
        "| state | params | status | accuracy | energy/inference (J) |",
        "|---:|---:|---|---:|---:|",
    ]
    for row in bits:
        accuracy = "—" if row["accuracy"] is None else f'{row["accuracy"]:.4f}'
        energy = "—" if row["energy_per_inference_j"] is None else fmt(row["energy_per_inference_j"])
        lines.append(f'| {row["state_bits"]} | {row["param_bits"]} | {row["status"]} | {accuracy} | {energy} |')

    lines += [
        "",
        "## B2 — cost sensitivity",
        "",
        f'The 128 result rows reuse completed spike/mapping activity and deterministically rescore costs; this is valid because cost constants cannot affect activity. Collection wall time was {sensitivity_manifest["wall_seconds"]:.2f} s. The table reports ranking changes at each width (ascending energy; ties retain the observed numeric order).',
        "",
        "| setting | width | energy ranking changed? | changed types |",
        "|---|---:|---|---|",
    ]
    for setting in sorted({row["setting"] for row in sensitivity}):
        for width in (512, 256, 128, 64):
            group = [row for row in sensitivity if row["setting"] == setting and row["width"] == width]
            changed = [row["type"] for row in group if row["baseline_rank"] != row["scaled_rank"]]
            lines.append(f'| {setting} | {width} | {"yes" if changed else "no"} | {", ".join(changed) if changed else "—"} |')

    lines += [
        "",
        "## B3 — smaller parametric cores",
        "",
        f"These are capacity experiments, not claims about a real chip. The CSV gives per-layer core counts, binding limits, and energy for all 112 runs. The observed JSON write span was {cores_span:.2f} s (startup before the first write is not captured).",
        "",
        "| setting | type | widths whose hidden layers are memory-bound | total-core range |",
        "|---|---|---|---:|",
    ]
    for setting in sorted({row["setting"] for row in cores}):
        for model_type in TYPE_ORDER:
            group = [row for row in cores if row["setting"] == setting and row["type"] == model_type]
            bound = sorted(row["width"] for row in group if "memory" in row["hidden_binding_limits"])
            totals = [row["total_cores"] for row in group]
            lines.append(f'| {setting} | {model_type} | {", ".join(map(str, bound)) if bound else "none"} | {min(totals)}–{max(totals)} |')

    lines += [
        "",
        "## B4 — per-field frontier",
        "",
        f'The corrected conservative pre-run estimate was {estimate["total_before_joint_repairs_hours"]:.2f} h, below the 20 h cutoff, so both N=512 and N=128 were run. It uses measured end-to-end 100-sample wall time (not simulator-only time) and charges N=128 at the N=512 rate. Actual frontier wall time was {manifest["wall_seconds"] / 3600:.2f} h. A collapsed run uses its pre-collapse checkpoint and is flagged; it remains in the raw table but is excluded from means. There were {manifest["full_tolerance_failures"]} full-test failures in all, including the collapsed pre-collapse run; 8 are among the non-collapsed rows summarized below.',
        "",
        "| type | N | non-collapsed seeds | headline accuracy mean ± sd | minimum accuracy mean ± sd | bits range | split-49 capacity range | full failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in frontier:
        if not row["collapsed_precollapse_checkpoint"]:
            grouped[(row["type"], row["width"])].append(row)
    for model_type in TYPE_ORDER:
        for width in (512, 128):
            group = grouped[(model_type, width)]
            neuron_bits = [row["neuron_bits"] for row in group]
            split = [row["split49_neurons_per_core"] for row in group]
            failures = sum(not row["full_tolerance_pass"] for row in group)
            lines.append(
                f'| {model_type} | {width} | {len(group)} | '
                f'{mean_sd([row["headline_full_accuracy"] for row in group])} | '
                f'{mean_sd([row["minimum_full_accuracy"] for row in group])} | '
                f'{min(neuron_bits)}–{max(neuron_bits)} | {min(split)}–{max(split)} | {failures} |'
            )

    lines += [
        "",
        "### Seed-level final formats and capacities",
        "",
        "| type | N | seed | collapsed | one-field minima | final joint widths | bits | split-49 | unified 140 | unified 700 | full tolerance |",
        "|---|---:|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in sorted(frontier, key=lambda item: (TYPE_ORDER.index(item["type"]), -item["width"], item["seed"])):
        fields = row["final_fields"].replace("\"", "").replace("{", "").replace("}", "").replace(",", ", ")
        minima = row["single_field_minima"].replace("\"", "").replace("{", "").replace("}", "").replace(",", ", ")
        lines.append(
            f'| {row["type"]} | {row["width"]} | {row["seed"]} | '
            f'{"yes (pre-collapse)" if row["collapsed_precollapse_checkpoint"] else "no"} | {minima} | {fields} | '
            f'{row["neuron_bits"]} | {row["split49_neurons_per_core"]} | '
            f'{row["unified_fanin140_neurons_per_core"]} | {row["unified_fanin700_neurons_per_core"]} | '
            f'{"pass" if row["full_tolerance_pass"] else "FAIL"} |'
        )

    lines += [
        "",
        "### Capacity ranking changes",
        "",
        "Ranking uses mean neurons/core across non-collapsed seeds for the minimum formats. Equal capacities are shown as ties.",
        "",
        "| N | mode | headline order | minimum order | changed? |",
        "|---:|---|---|---|---|",
    ]
    mode_columns = {
        "split-49": "split49_neurons_per_core",
        "unified fan-in 140": "unified_fanin140_neurons_per_core",
        "unified fan-in 700": "unified_fanin700_neurons_per_core",
    }
    for width in (512, 128):
        for mode, column in mode_columns.items():
            fan_in = None if mode == "split-49" else (140 if "140" in mode else 700)
            headline_values = {kind: capacity(HEADLINE_BITS[kind], fan_in) for kind in TYPE_ORDER}
            minimum_values = {kind: statistics.mean(row[column] for row in grouped[(kind, width)]) for kind in TYPE_ORDER}
            head_order = rank_text(headline_values)
            min_order = rank_text(minimum_values)
            lines.append(f'| {width} | {mode} | {head_order} | {min_order} | {"yes" if head_order != min_order else "no"} |')

    lines += [
        "",
        "## Verification, mutations, and limitations",
        "",
        "- `cmake --build build -j 8`: passed.",
        "- `pytest -q icons/sweep/test_sweep.py`: 17 passed in 4.87 s.",
        "- `ctest --test-dir build --output-on-failure`: 170/170 passed in 3.29 s.",
        "- Field mutation: changing the fixed spike overhead from 1 to 2 was caught by `test_headline_field_decomposition_reproduces_p3_constants` (`50 != 49`).",
        "- Scale mutations: forcing all supplied factors back to 1 made all four access/update/synapse/network parameterized cases fail because their target YAML constant did not change.",
        "- Core mutations: ignoring the unified override was caught by the analytic binding test (`278` instead of the 24 KiB capacity); ignoring the split override was caught as `50176 != 12544` bits. All mutations were reverted before the passing suites above.",
        "- The initial long frontier process used the pre-fix in-memory post-run control flow and exited with `NameError: common` only after all 48 full outputs and the manifest were atomically written. The corrected driver then resumed without recomputation, refreshed the end-to-end timing estimate, accumulated 0.52 s of resume time, and exited zero.",
        "- Exact fixed-reference spike agreement was confirmed for LIF, adLIF, and SiLIF field overrides. C-SiLIF at its reduced mixed widths responds to every field but its independent Python fixed reference did not reproduce the compiled plugin spike train; those reduced-width C-SiLIF spike-level reference results remain unverified. The compiled plugin results and full-test tolerance checks are the reported authority.",
        "- Candidate formats that cannot represent required integer ranges are retained as failed-with-reason JSONs. Full-test failures, if any, are shown above and remain in the CSV rather than being hidden.",
        "",
        "## Reproduction commands",
        "",
        "All commands were prefixed with `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:.`.",
        "",
        "```text",
        "python3 icons/sweep/run_sweep.py --results icons/sweep/results-bits-extra run --sample-ids icons/sweep/sample_ids.json --name adLIF-N512-s15 --bit-sweep --jobs 8",
        "python3 icons/sweep/frontier_experiments.py sensitivity",
        "python3 icons/sweep/frontier_experiments.py cores --jobs 8",
        "python3 icons/sweep/frontier_experiments.py frontier --jobs 8",
        "python3 icons/sweep/summarize_frontier.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    bits = bit_rows()
    sensitivity = sensitivity_rows()
    cores = core_rows()
    frontier = frontier_rows()
    write_csv(SWEEP / "bits-extra.csv", bits)
    write_csv(SWEEP / "sensitivity.csv", sensitivity)
    write_csv(SWEEP / "cores-frontier.csv", cores)
    write_csv(SWEEP / "frontier.csv", frontier)
    (SWEEP / "RESULTS-FRONTIER.md").write_text(
        markdown(bits, sensitivity, cores, frontier), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
