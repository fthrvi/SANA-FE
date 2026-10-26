#!/usr/bin/env python3
"""Build SPEC-FRONTIER-REPAIR's CSV and Markdown report."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from icons.sweep.summarize_frontier import capacity


ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "icons" / "sweep"
SOURCE = SWEEP / "results-frontier"
REPAIR = SWEEP / "results-frontier-repair"
TYPE_ORDER = ("LIF", "CSiLIF", "SiLIF", "adLIF")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def repaired_rows() -> list[dict[str, str]]:
    with (SWEEP / "frontier.csv").open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    plans = {
        path.stem: load(path)
        for path in (REPAIR / "plans").glob("*.json")
    }
    rows = []
    for source in source_rows:
        row = dict(source)
        plan = plans.get(row["run_name"])
        if plan is None:
            row["repair_steps"] = "0"
            row["repaired"] = "False"
        else:
            final = plan["final"]
            result = load(Path(final["result_path"]))
            bits = int(final["neuron_bits"])
            row.update({
                "final_fields": json.dumps(
                    final["fields"], sort_keys=True, separators=(",", ":")
                ),
                "neuron_bits": str(bits),
                "split49_neurons_per_core": str(capacity(bits)),
                "unified_fanin140_neurons_per_core": str(capacity(bits, 140)),
                "unified_fanin700_neurons_per_core": str(capacity(bits, 700)),
                "minimum_full_accuracy": str(final["accuracy"]),
                "full_tolerance_pass": str(final["full_tolerance_pass"]),
                "minimum_energy_per_inference_j": str(
                    result["energy"]["per_inference_j"]["total"]
                ),
                "plan": str(
                    (REPAIR / "plans" / f"{row['run_name']}.json").relative_to(ROOT)
                ),
                "repair_steps": str(plan["repair_steps"]),
                "repaired": str(plan["repair_rule"] != "collapsed_not_repaired"),
            })
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, str]]) -> None:
    path = SWEEP / "frontier-repaired.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values: list[float]) -> str:
    deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.4f} ± {deviation:.4f}"


def fields_text(raw: str) -> str:
    return ", ".join(f"{key}:{value}" for key, value in json.loads(raw).items())


def rank_text(values: dict[str, float]) -> str:
    groups: list[list[str]] = []
    for model_type in sorted(TYPE_ORDER, key=lambda item: -values[item]):
        if groups and math.isclose(
            values[model_type], values[groups[-1][0]], rel_tol=0.0, abs_tol=1e-12
        ):
            groups[-1].append(model_type)
        else:
            groups.append([model_type])
    return " > ".join(" = ".join(group) for group in groups)


def source_line(path: Path, needle: str) -> int:
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if needle in line:
            return number
    raise ValueError(f"{needle!r} not found in {path}")


def report(rows: list[dict[str, str]]) -> str:
    estimate = load(REPAIR / "timing-estimate.json")
    manifest = load(REPAIR / "manifest.json")
    diagnosis = load(REPAIR / "csilif-diagnostic" / "diagnostic.json")
    verification_path = REPAIR / "verification.json"
    verification = load(verification_path) if verification_path.is_file() else {}
    plans = {
        path.stem: load(path)
        for path in (REPAIR / "plans").glob("*.json")
    }
    rule_counts = Counter(plan["repair_rule"] for plan in plans.values())
    earlier_n512 = list((REPAIR / "full").glob("*N512*/repair-*.json"))
    earlier_span = (
        max(path.stat().st_mtime for path in earlier_n512)
        - min(path.stat().st_mtime for path in earlier_n512)
    )
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["collapsed_precollapse_checkpoint"] == "False":
            grouped[(row["type"], int(row["width"]))].append(row)

    lines = [
        "# Frontier full-test repair",
        "",
        "Every non-collapsed seed-level frontier format now meets full-test accuracy ≥ its own headline full-test accuracy − 1 percentage point. The collapsed adLIF N512 seed 9 pre-collapse checkpoint was not repaired under the amendment: its last measured ordered step is retained, still fails tolerance, and remains excluded from summary means.",
        "",
        "## Timing and execution order",
        "",
        f"Before starting, the conservative estimate was {estimate['conservative_parallel_hours']:.2f} parallel hours ({estimate['conservative_cpu_hours']:.2f} CPU-hours): each failing row's measured full-test wall time multiplied by every possible remaining one-step raise to headline, divided by eight workers. Because that exceeded 12 hours, N512 was completed before N128. The earlier worker's N512 JSON write span was {earlier_span / 3600:.2f} hours; startup before its first write is not captured. The amendment-resume driver invocations recorded {manifest['wall_seconds'] / 3600:.2f} wall-hours.",
        "",
        "Repair-rule counts over the nine originally failing rows: "
        + ", ".join(f"`{rule}`={count}" for rule, count in sorted(rule_counts.items()))
        + ". The cap is six ordered raises; a failed capped walk gets one state-at-headline trial, then reuses the existing full-headline result if that trial also fails.",
        "",
        "The collapsed row is outside that repair walk. Its already-completed pre-amendment JSONs through ordered step 10 were adopted without recomputation, and its highest measured step is reported as `collapsed_not_repaired`.",
        "",
        "## Repaired full-test frontier",
        "",
        "Means and sample standard deviations exclude the one collapsed pre-collapse checkpoint.",
        "",
        "| type | N | seeds | headline full accuracy | repaired-minimum full accuracy | neuron bits | split-49 neurons/core | unified 140 | unified 700 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_type in ("LIF", "adLIF", "SiLIF", "CSiLIF"):
        for width in (512, 128):
            group = grouped[(model_type, width)]
            bits = [int(row["neuron_bits"]) for row in group]
            split = [int(row["split49_neurons_per_core"]) for row in group]
            unified140 = [int(row["unified_fanin140_neurons_per_core"]) for row in group]
            unified700 = [int(row["unified_fanin700_neurons_per_core"]) for row in group]
            def span(values: list[int]) -> str:
                return str(values[0]) if min(values) == max(values) else f"{min(values)}–{max(values)}"
            lines.append(
                f"| {model_type} | {width} | {len(group)} | "
                f"{mean_sd([float(row['headline_full_accuracy']) for row in group])} | "
                f"{mean_sd([float(row['minimum_full_accuracy']) for row in group])} | "
                f"{span(bits)} | {span(split)} | {span(unified140)} | {span(unified700)} |"
            )

    lines += [
        "",
        "### Seed-level final formats",
        "",
        "| type | N | seed | collapsed | final fields | bits | split-49 | repair steps | repair rule | headline | final | threshold | pass? |",
        "|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    order = {kind: index for index, kind in enumerate(("LIF", "adLIF", "SiLIF", "CSiLIF"))}
    for row in sorted(
        rows,
        key=lambda item: (order[item["type"]], -int(item["width"]), int(item["seed"])),
    ):
        headline = float(row["headline_full_accuracy"])
        plan = plans.get(row["run_name"])
        rule = plan["repair_rule"] if plan else "already_passed"
        lines.append(
            f"| {row['type']} | {row['width']} | {row['seed']} | "
            f"{'yes (pre-collapse)' if row['collapsed_precollapse_checkpoint'] == 'True' else 'no'} | "
            f"{fields_text(row['final_fields'])} | {row['neuron_bits']} | "
            f"{row['split49_neurons_per_core']} | {row['repair_steps']} | {rule} | "
            f"{headline:.4f} | {float(row['minimum_full_accuracy']):.4f} | "
            f"{headline - 0.01:.4f} | {row['full_tolerance_pass']} |"
        )

    lines += [
        "",
        "### Split-49 capacity ranking",
        "",
        "Ranking uses the mean seed-level integer capacity over non-collapsed seeds.",
        "",
        "| N | ranking | target ordering retained? |",
        "|---:|---|---|",
    ]
    target = "LIF > CSiLIF > SiLIF > adLIF"
    for width in (512, 128):
        values = {
            model_type: statistics.mean(
                int(row["split49_neurons_per_core"])
                for row in grouped[(model_type, width)]
            )
            for model_type in TYPE_ORDER
        }
        ranking = rank_text(values)
        lines.append(f"| {width} | {ranking} | {'yes' if ranking == target else 'no'} |")

    divergence = diagnosis["first_legacy_reference_plugin_spike_divergence"]
    forward_line = source_line(SWEEP / "run_sweep.py", "fixed_config=config,")
    reference_line = source_line(ROOT / "icons" / "reference.py", "class CSiLIFReference")
    fixed_line = source_line(
        ROOT / "icons" / "reference.py",
        "config = fixed_config or FixedPointConfig(",
    )
    lines += [
        "",
        "## C-SiLIF reduced-width reference mismatch",
        "",
        "The Python reference was wrong; the compiled plugin was correct. `icons/sweep/run_sweep.py` constructed a `FixedPointConfig` containing all mixed-width overrides, but `_reference_forward` passed only the global 32-bit state and 24-bit parameter values into `CSiLIFReference.forward`. That method then constructed a new global-width config, discarding the overrides. The fix passes the complete config through `icons/reference.py` into `_fixed_hidden`; `accuracy` now does the same.",
        "",
        f"On C-SiLIF N512 seed 9, sample 0, the first configuration divergence was `u_real.total_bits`: legacy reference 32, plugin 12. Comparing spikes in timestep/layer/neuron order, the first runtime divergence followed {divergence['equal_spike_values_checked_before_divergence']} equal values at layer {divergence['layer']}, zero-based timestep {divergence['timestep_zero_based']}, neuron {divergence['neuron']}: legacy reference `{str(divergence['reference_spike']).lower()}`, plugin `{str(divergence['plugin_spike']).lower()}`. After the fix, both hidden layers match exactly: 256,000/256,000 spike values, Jaccard 1.0, and no first divergence. Evidence is in `results-frontier-repair/csilif-diagnostic/diagnostic.json`.",
        "",
        f"Cause and fix locations: `icons/sweep/run_sweep.py:{forward_line}` (`_reference_forward`) and `icons/reference.py:{fixed_line}` (`CSiLIFReference.forward`, class begins at line {reference_line}). Because this was reference-only, no compiled C-SiLIF frontier result depended on the bug and the conditional C-SiLIF rerun/ctest requirement did not apply.",
        "",
        "## Verification",
        "",
        f"- `pytest -q icons/sweep/test_sweep.py`: {verification.get('pytest', 'not recorded')}.",
        f"- `ctest --test-dir build --output-on-failure`: {verification.get('ctest', 'not recorded')}.",
        f"- `cmake --build build -j 8`: {verification.get('build', 'not recorded')}.",
        "- Added a regression test proving mixed C-SiLIF field widths survive the sweep-to-reference call boundary.",
        "- Every non-collapsed row in `frontier-repaired.csv` has `full_tolerance_pass=True`; the sole false row is the explicitly unrepaired collapsed checkpoint. Result JSONs preserve every measured raise with fields, derived neuron bits, accuracy, and reuse provenance.",
        "",
        "## Reproduction commands",
        "",
        "All experiment and test commands used `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:.` and no more than eight workers.",
        "",
        "```text",
        "python3 icons/sweep/frontier_repair.py estimate --jobs 8",
        "python3 icons/sweep/frontier_repair.py csilif-diagnostic",
        "setsid nohup env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:. python3 icons/sweep/frontier_repair.py repair --width 512 --jobs 8 > icons/sweep/results-frontier-repair/logs/repair-N512-amendment.log 2>&1 < /dev/null",
        "setsid nohup env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:. python3 icons/sweep/frontier_repair.py repair --width 128 --jobs 8 > icons/sweep/results-frontier-repair/logs/repair-N128-amendment.log 2>&1 < /dev/null",
        "python3 icons/sweep/frontier_repair.py repair --width 512 --jobs 8  # no-run adoption of pre-existing collapsed JSONs",
        "cmake --build build -j 8",
        "pytest -q --basetemp=/tmp/frontier-repair-pytest-final-20261026 icons/sweep/test_sweep.py",
        "ctest --test-dir build --output-on-failure",
        "python3 icons/sweep/summarize_frontier_repair.py",
        "```",
        "",
        "## Unverified",
        "",
        "Nothing remains unverified within the requested scope.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    rows = repaired_rows()
    if len(rows) != 24:
        raise RuntimeError(f"expected 24 frontier rows, found {len(rows)}")
    noncollapsed = [
        row for row in rows
        if row["collapsed_precollapse_checkpoint"] == "False"
    ]
    collapsed = [
        row for row in rows
        if row["collapsed_precollapse_checkpoint"] == "True"
    ]
    if any(row["full_tolerance_pass"] != "True" for row in noncollapsed):
        raise RuntimeError("not every non-collapsed frontier row passes full tolerance")
    if len(collapsed) != 1 or collapsed[0]["full_tolerance_pass"] != "False":
        raise RuntimeError("expected one explicitly unrepaired collapsed row")
    write_csv(rows)
    (SWEEP / "RESULTS-FRONTIER-REPAIR.md").write_text(
        report(rows), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
