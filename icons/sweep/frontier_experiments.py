#!/usr/bin/env python3
"""Experiment orchestration and deterministic rescoring for SPEC-FRONTIER."""

from __future__ import annotations

import argparse
import copy
import json
import math
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from icons.sweep import run_sweep


ROOT = run_sweep.ROOT
SWEEP = run_sweep.SWEEP_ROOT
SELECTED_WIDTHS = (512, 256, 128, 64)


def selected_runs() -> list[run_sweep.RunSpec]:
    runs = run_sweep.discover_runs()
    result = []
    for model_type in run_sweep.TYPE_ORDER:
        for width in SELECTED_WIDTHS:
            seed = 15 if model_type == "adLIF" and width == 512 else 9
            result.append(next(
                row for row in runs
                if row.model_type == model_type and row.width == width
                and row.seed == seed
            ))
    return result


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _rescore_soma(payload: dict, component: str, factor: float) -> None:
    per = payload["energy"]["per_inference_j"]
    count = payload["sample_set"]["count"]
    if component in {"synapse", "network"}:
        per[component] *= factor
    else:
        # Access and update happen on the same forced-update events.  Remove the
        # unchanged spike-output term, then split the remaining soma energy in
        # the exact 51.2:21.6 calibrated ratio.
        spike_term = payload["spikes_per_inference"]["total"] * 69.3e-12
        dynamic = per["soma"] - spike_term
        if dynamic < -1e-18:
            raise ValueError("soma energy is smaller than its spike term")
        access = dynamic * 51.2 / (51.2 + 21.6)
        update = dynamic - access
        if component == "access":
            access *= factor
        else:
            update *= factor
        per["soma"] = spike_term + access + update
        payload["sensitivity_soma_decomposition_j"] = {
            "spike_output_unchanged": spike_term,
            "access_scaled": access,
            "update_scaled": update,
            "derivation": (
                "soma minus spike_count*69.3e-12, split by the calibrated "
                "51.2:21.6 access:update ratio"
            ),
        }
    per["total"] = sum(
        value for key, value in per.items() if key != "total"
    )
    payload["energy"]["total_j"] = {
        key: value * count for key, value in per.items()
    }


def sensitivity(output: Path) -> None:
    started = time.perf_counter()
    settings = [(name, factor) for name in run_sweep.DEFAULT_SCALES
                for factor in (0.5, 2.0)]
    for component, factor in settings:
        setting = f"{component}-x{factor:g}"
        for run in selected_runs():
            source = run_sweep.DEFAULT_RESULTS / f"{run.name}.json"
            payload = copy.deepcopy(json.loads(source.read_text(encoding="utf-8")))
            if payload["status"] != "ok":
                raise ValueError(f"baseline is not ok: {source}")
            baseline_energy = payload["energy"]["per_inference_j"]["total"]
            _rescore_soma(payload, component, factor)
            scales = dict(run_sweep.DEFAULT_SCALES)
            scales[component] = factor
            destination = output / setting / f"{run.name}.json"
            architecture = destination.with_suffix(".arch.yaml")
            constants = run_sweep.write_architecture(
                architecture, run.model_type, payload["precision"], scales=scales
            )
            payload["field_bits"] = {}
            payload["precision"]["field_bits_overrides"] = {}
            payload["precision"]["field_precision"] = (
                constants["field_precision"][run.model_type]
            )
            payload["memory_mode"] = constants["memory_mode"]
            payload["memory_bits"] = constants["memory_bits"]
            payload["split_calibration"] = None
            payload["architecture"] = {
                "path": str(architecture),
                "sha256": run_sweep.sha256_file(architecture),
            }
            payload["cost_model"] = run_sweep._cost_provenance(
                constants, run.model_type
            )
            payload["scale_factors"] = scales
            payload["sensitivity"] = {
                "component": component,
                "factor": factor,
                "baseline_result": str(source),
                "baseline_sha256": run_sweep.sha256_file(source),
                "baseline_energy_per_inference_j": baseline_energy,
                "energy_change_per_inference_j": (
                    payload["energy"]["per_inference_j"]["total"]
                    - baseline_energy
                ),
                "activity_reused": True,
                "reason": "cost-only scaling cannot change mapping or spikes",
            }
            payload["command"] = shlex.join(sys.argv)
            _write_json(destination, payload)
    _write_json(output / "manifest.json", {
        "status": "ok",
        "settings": [f"{name}-x{factor:g}" for name, factor in settings],
        "run_count": len(settings) * len(selected_runs()),
        "wall_seconds": time.perf_counter() - started,
        "method": "deterministic rescore of finished headline activity",
    })


def _run(command: list[str]) -> None:
    env = dict(**__import__("os").environ)
    env.update(
        CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH="build:.",
    )
    completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def cores(output: Path, jobs: int) -> None:
    names = [item.name for item in selected_runs()]
    common = [
        sys.executable, str(SWEEP / "run_sweep.py"),
    ]
    for kib in (192, 96, 48, 24):
        directory = output / f"unified-{kib}kib"
        command = [
            *common, "--results", str(directory),
            "--core-memory-kib", str(kib), "run",
            "--sample-ids", str(SWEEP / "sample_ids.json"),
            "--jobs", str(jobs),
        ]
        for name in names:
            command.extend(["--name", name])
        _run(command)
    for budget in (49 * 1024, 49 * 512, 49 * 256):
        directory = output / f"split-{budget}bits"
        command = [
            *common, "--results", str(directory), "--memory-mode", "split",
            "--split-budget-bits", str(budget), "run",
            "--sample-ids", str(SWEEP / "sample_ids.json"),
            "--jobs", str(jobs),
        ]
        for name in names:
            command.extend(["--name", name])
        _run(command)


def frontier_runs() -> list[run_sweep.RunSpec]:
    return [
        row for row in run_sweep.discover_runs()
        if row.width in {512, 128}
    ]


def _field_candidates(model_type: str, field: str) -> list[int]:
    kind = run_sweep.FIELD_LAYOUT[model_type][field][0]
    return (
        [32, 24, 20, 16, 14, 12, 10, 8]
        if kind == "state" else
        [24, 20, 16, 14, 12, 10, 8, 6]
    )


def _field_text(fields: dict[str, int]) -> str:
    return ",".join(f"{name}={fields[name]}" for name in sorted(fields))


def _single_command(
    run: run_sweep.RunSpec,
    samples: Path,
    output: Path,
    fields: dict[str, int] | None,
    label: str,
) -> list[str]:
    command = [
        sys.executable, str(SWEEP / "run_sweep.py"),
    ]
    if fields:
        command.extend(["--field-bits", _field_text(fields)])
    command.extend([
        "single", "--sample-ids", str(samples), "--name", run.name,
        "--state-bits", "32", "--param-bits", "24",
        "--output", str(output), "--command", label,
    ])
    return command


def _run_single_task(task: tuple[run_sweep.RunSpec, Path, Path, dict[str, int] | None, str]) -> dict:
    run, samples, output, fields, label = task
    if output.is_file():
        return json.loads(output.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(**__import__("os").environ)
    env.update(
        CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH="build:.",
    )
    completed = subprocess.run(
        _single_command(run, samples, output, fields, label),
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )
    if not output.is_file():
        raise RuntimeError(
            f"{run.name} worker exited {completed.returncode}: "
            f"{completed.stderr[-2000:]}"
        )
    payload = json.loads(output.read_text(encoding="utf-8"))
    print(f"{payload['status']}: {output}", file=sys.stderr, flush=True)
    return payload


def _run_tasks(tasks: list[tuple], jobs: int) -> list[dict]:
    results = []
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(_run_single_task, task) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def _baseline(run: run_sweep.RunSpec) -> dict:
    path = run_sweep.DEFAULT_RESULTS / f"{run.name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["status"] != "ok":
        raise ValueError(f"headline baseline is not ok: {path}")
    return payload


def _accuracy(payload: dict) -> float:
    return float(payload["sanafe_accuracy"]["fraction"])


def frontier(output: Path, jobs: int) -> None:
    started = time.perf_counter()
    prior_wall = 0.0
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_wall = float(previous.get("wall_seconds", 0.0))
    runs = frontier_runs()
    subset = SWEEP / "sample_ids.json"
    full = SWEEP / "sample_ids_full.json"
    # Use complete measured 100-sample wall time, not simulator-only timing:
    # references and network construction are part of every frontier run.
    seconds = {}
    for kind in run_sweep.TYPE_ORDER:
        representative = next(
            row for row in runs
            if row.model_type == kind and row.width == 512
            and row.seed == (15 if kind == "adLIF" else 9)
        )
        measured = _baseline(representative)
        seconds[kind] = (
            float(measured["timings_seconds"]["wall"])
            / int(measured["sample_set"]["count"])
        )
    trial_counts = {
        kind: sum(len(_field_candidates(kind, field))
                  for field in run_sweep.FIELD_LAYOUT[kind])
        for kind in run_sweep.TYPE_ORDER
    }
    subset_estimate = sum(
        seconds[kind] * 100 * trial_counts[kind] * 6
        for kind in run_sweep.TYPE_ORDER
    ) / jobs
    full_estimate = sum(seconds.values()) * 2264 * 12 / jobs
    estimate = {
        "subset_single_field_hours": subset_estimate / 3600,
        "full_headline_and_minimum_hours": full_estimate / 3600,
        "total_before_joint_repairs_hours": (
            subset_estimate + full_estimate
        ) / 3600,
        "decision": (
            "run N512 and N128"
            if subset_estimate + full_estimate <= 20 * 3600
            else "run N512 first"
        ),
        "measurement": "finished 100-sample end-to-end wall time per sample",
        "conservative_note": "N128 charged at measured N512 seconds/sample",
    }
    _write_json(output / "timing-estimate.json", estimate)
    widths_to_run = (
        {512, 128} if "N512 and N128" in estimate["decision"] else {512}
    )
    runs = [row for row in runs if row.width in widths_to_run]

    tasks = []
    for run in runs:
        for field in run_sweep.FIELD_LAYOUT[run.model_type]:
            for bits in _field_candidates(run.model_type, field):
                path = output / "subset" / run.name / "single" / f"{field}-{bits}.json"
                tasks.append((
                    run, subset, path, {field: bits},
                    "SPEC-FRONTIER B4 single-field subset search",
                ))
    _run_tasks(tasks, jobs)

    plans: dict[str, dict] = {}
    joint_tasks = []
    for run in runs:
        baseline = _baseline(run)
        threshold = _accuracy(baseline) - 0.01
        minima = {}
        margins = {}
        trials = {}
        for field in run_sweep.FIELD_LAYOUT[run.model_type]:
            rows = []
            for bits in _field_candidates(run.model_type, field):
                path = output / "subset" / run.name / "single" / f"{field}-{bits}.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                accuracy = _accuracy(payload) if payload["status"] == "ok" else None
                rows.append({
                    "bits": bits, "status": payload["status"],
                    "accuracy": accuracy, "path": str(path),
                })
            passing = [row for row in rows if row["accuracy"] is not None
                       and row["accuracy"] + 1e-12 >= threshold]
            if not passing:
                raise RuntimeError(f"no passing width for {run.name} {field}")
            selected = min(passing, key=lambda row: row["bits"])
            minima[field] = selected["bits"]
            margins[field] = selected["accuracy"] - threshold
            trials[field] = rows
        joint_path = output / "subset" / run.name / "joint-0.json"
        joint_tasks.append((
            run, subset, joint_path, minima,
            "SPEC-FRONTIER B4 initial joint minima",
        ))
        plans[run.name] = {
            "run_name": run.name, "type": run.model_type, "width": run.width,
            "seed": run.seed, "collapsed": run.collapsed,
            "headline_subset_accuracy": _accuracy(baseline),
            "threshold": threshold, "single_field_trials": trials,
            "single_field_minima": dict(minima),
            "single_field_margins": margins,
            "joint_steps": [{"step": 0, "fields": dict(minima), "path": str(joint_path)}],
        }
    _run_tasks(joint_tasks, jobs)

    active = {name: dict(plan["single_field_minima"]) for name, plan in plans.items()}
    step = 0
    while True:
        repairs = []
        for run in runs:
            plan = plans[run.name]
            current = plan["joint_steps"][-1]
            payload = json.loads(Path(current["path"]).read_text(encoding="utf-8"))
            current["status"] = payload["status"]
            current["accuracy"] = _accuracy(payload) if payload["status"] == "ok" else None
            if current["accuracy"] is not None and current["accuracy"] + 1e-12 >= plan["threshold"]:
                continue
            eligible = []
            for field, bits in active[run.name].items():
                candidates = sorted(_field_candidates(run.model_type, field))
                larger = [value for value in candidates if value > bits]
                if larger:
                    eligible.append((plan["single_field_margins"][field], field, min(larger)))
            if not eligible:
                raise RuntimeError(f"joint repair exhausted widths for {run.name}")
            _margin, field, raised = min(eligible)
            active[run.name][field] = raised
            next_step = len(plan["joint_steps"])
            path = output / "subset" / run.name / f"joint-{next_step}.json"
            plan["joint_steps"].append({
                "step": next_step, "raised_field": field,
                "fields": dict(active[run.name]), "path": str(path),
            })
            repairs.append((
                run, subset, path, dict(active[run.name]),
                "SPEC-FRONTIER B4 joint repair",
            ))
        if not repairs:
            break
        _run_tasks(repairs, jobs)
        step += 1
        if step > 30:
            raise RuntimeError("joint repair exceeded 30 global rounds")

    full_tasks = []
    for run in runs:
        plan = plans[run.name]
        final_step = plan["joint_steps"][-1]
        plan["final_fields"] = dict(final_step["fields"])
        headline_path = output / "full" / f"{run.name}--headline.json"
        minimum_path = output / "full" / f"{run.name}--minimum.json"
        plan["full_headline_path"] = str(headline_path)
        plan["full_minimum_path"] = str(minimum_path)
        full_tasks.extend([
            (run, full, headline_path, None, "SPEC-FRONTIER B4 full headline"),
            (run, full, minimum_path, plan["final_fields"], "SPEC-FRONTIER B4 full minimum"),
        ])
        _write_json(output / "plans" / f"{run.name}.json", plan)
    _run_tasks(full_tasks, jobs)

    failures = 0
    for run in runs:
        plan = plans[run.name]
        headline = json.loads(
            Path(plan["full_headline_path"]).read_text(encoding="utf-8")
        )
        minimum = json.loads(
            Path(plan["full_minimum_path"]).read_text(encoding="utf-8")
        )
        plan["full_headline_accuracy"] = (
            _accuracy(headline) if headline["status"] == "ok" else None
        )
        plan["full_minimum_accuracy"] = (
            _accuracy(minimum) if minimum["status"] == "ok" else None
        )
        plan["full_tolerance_pass"] = (
            plan["full_headline_accuracy"] is not None
            and plan["full_minimum_accuracy"] is not None
            and plan["full_minimum_accuracy"] + 1e-12
            >= plan["full_headline_accuracy"] - 0.01
        )
        failures += not plan["full_tolerance_pass"]
        _write_json(output / "plans" / f"{run.name}.json", plan)
    _write_json(manifest_path, {
        "status": "ok" if failures == 0 else "completed_with_full_tolerance_failures",
        "runs": len(runs), "full_tolerance_failures": failures,
        "timing_estimate": estimate,
        "wall_seconds": prior_wall + time.perf_counter() - started,
    })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sensitivity_parser = sub.add_parser("sensitivity")
    sensitivity_parser.add_argument(
        "--output", type=Path, default=SWEEP / "results-sensitivity"
    )
    cores_parser = sub.add_parser("cores")
    cores_parser.add_argument(
        "--output", type=Path, default=SWEEP / "results-cores"
    )
    cores_parser.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
    frontier_parser = sub.add_parser("frontier")
    frontier_parser.add_argument(
        "--output", type=Path, default=SWEEP / "results-frontier"
    )
    frontier_parser.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.action == "sensitivity":
        sensitivity(args.output)
    elif args.action == "cores":
        cores(args.output, args.jobs)
    else:
        frontier(args.output, args.jobs)


if __name__ == "__main__":
    main()
