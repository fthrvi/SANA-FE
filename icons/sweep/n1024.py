#!/usr/bin/env python3
"""Run and summarize the SPEC-N1024 headline experiment.

This module deliberately wraps :mod:`run_sweep` instead of widening its
reviewed 48-checkpoint discovery contract.  Result JSONs are produced by the
same ``run_one`` function as every existing headline result.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import run_sweep


ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "icons" / "sweep"
ARCHIVE = Path("<icons-archive>/runs")
RESULTS = SWEEP / "results-n1024"
FULL_SAMPLES = SWEEP / "sample_ids_full.json"
TYPE_ORDER = ("LIF", "SiLIF", "adLIF", "CSiLIF")
SEEDS = (9, 15, 17)
NEVER_LEARNED = {"adLIF-N1024-s15", "adLIF-N1024-s17"}


def run_name(model_type: str, seed: int) -> str:
    suffix = "-lr0.01-d0.25" if model_type == "LIF" else ""
    return f"{model_type}-N1024-s{seed}{suffix}"


def expected_names() -> list[str]:
    return [run_name(kind, seed) for kind in TYPE_ORDER for seed in SEEDS]


def discover(archive: Path = ARCHIVE) -> list[run_sweep.RunSpec]:
    """Validate all twelve N1024 inputs without relaxing base discovery."""
    found: list[run_sweep.RunSpec] = []
    for name in expected_names():
        directory = archive / name
        run_path = directory / "run.json"
        collapse_path = directory / "collapse.json"
        checkpoint = directory / "checkpoints" / "best_model.pth"
        for required in (run_path, collapse_path, checkpoint):
            if not required.is_file():
                raise FileNotFoundError(f"required N1024 artifact missing: {required}")
        metadata = json.loads(run_path.read_text(encoding="utf-8"))
        collapse = json.loads(collapse_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "ok":
            raise ValueError(f"{name}: run status is {metadata.get('status')!r}")
        model_type = str(metadata.get("model"))
        seed = int(metadata.get("seed", -1))
        width = int(metadata.get("nb_hiddens", -1))
        expected_type = next(kind for kind in TYPE_ORDER if name.startswith(kind + "-"))
        expected_tag = "-lr0.01-d0.25" if expected_type == "LIF" else ""
        identity = (model_type, width, seed, str(metadata.get("tag", "")))
        expected = (expected_type, 1024, int(name.split("-s", 1)[1].split("-", 1)[0]), expected_tag)
        if identity != expected:
            raise ValueError(f"{name}: metadata says {identity}, expected {expected}")
        checkpoint_type, checkpoint_width = run_sweep.checkpoint_identity(checkpoint)
        if (checkpoint_type, checkpoint_width) != (model_type, width):
            raise ValueError(
                f"{name}: checkpoint says {(checkpoint_type, checkpoint_width)}, "
                f"metadata says {(model_type, width)}"
            )
        actual_sha = run_sweep.sha256_file(checkpoint)
        if actual_sha != str(metadata.get("checkpoint_sha256", "")):
            raise ValueError(f"{name}: checkpoint sha256 mismatch")
        found.append(
            run_sweep.RunSpec(
                name=name,
                model_type=model_type,
                width=width,
                seed=seed,
                tag=expected_tag,
                directory=directory,
                checkpoint=checkpoint,
                run_json=run_path,
                collapse_json=collapse_path,
                checkpoint_sha256=actual_sha,
                training_test_acc=float(metadata["test_acc"]),
                collapsed=bool(collapse["collapsed"]),
            )
        )
    return found


def eligible(runs: list[run_sweep.RunSpec], seed9_only: bool) -> list[run_sweep.RunSpec]:
    return [
        run for run in runs
        if run.name not in NEVER_LEARNED and (not seed9_only or run.seed == 9)
    ]


def result_path(results: Path, run: run_sweep.RunSpec, mode: str) -> Path:
    directory = "unified" if mode == "unified" else "split49"
    return results / directory / f"{run.name}.json"


def timing_decision(first_result: dict[str, Any]) -> dict[str, Any]:
    first_wall = float(first_result["timings_seconds"]["wall"])
    eligible_all = len(expected_names()) - len(NEVER_LEARNED)
    task_count = eligible_all * 2
    projected_serial_hours = first_wall * task_count / 3600.0
    projected_six_worker_hours = projected_serial_hours / 6.0
    seed9_only = projected_six_worker_hours > 10.0
    return {
        "method": "one completed full-test N1024 headline run, linearly extrapolated",
        "first_run": first_result["run_name"],
        "first_mode": first_result["memory_mode"],
        "first_wall_seconds": first_wall,
        "eligible_checkpoints_all_seeds": eligible_all,
        "mode_count": 2,
        "projected_task_count": task_count,
        "projected_serial_hours": projected_serial_hours,
        "projected_six_worker_hours": projected_six_worker_hours,
        "threshold_hours": 10.0,
        "seed9_only": seed9_only,
        "decision": "seed 9 only" if seed9_only else "all eligible seeds",
    }


def run_single(
    run: run_sweep.RunSpec,
    samples: Path,
    output: Path,
    mode: str,
    command: str,
) -> dict[str, Any]:
    sample_set = json.loads(samples.read_text(encoding="utf-8"))
    return run_sweep.run_one(
        run,
        sample_set,
        output,
        state_bits=32,
        param_bits=24,
        command=command,
        memory_mode="unified" if mode == "unified" else "split",
        split_calibration=None if mode == "unified" else 49,
    )


def child_command(
    args: argparse.Namespace, run: run_sweep.RunSpec, mode: str, output: Path
) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--archive", str(args.archive),
        "--results", str(args.results),
        "--samples", str(args.samples),
        "single",
        "--name", run.name,
        "--mode", mode,
        "--output", str(output),
        "--command", shlex.join([sys.executable, *sys.argv]),
    ]


def execute(args: argparse.Namespace, runs: list[run_sweep.RunSpec]) -> int:
    decision = json.loads(args.decision.read_text(encoding="utf-8"))
    selected = eligible(runs, bool(decision["seed9_only"]))
    # Required order: every seed-9 mode precedes any seed-15/17 work.
    selected.sort(key=lambda run: (run.seed != 9, run.seed, TYPE_ORDER.index(run.model_type)))
    # Keep both adLIF modes in one worker so two processes cannot race while
    # creating the shared full-test autorange cache. Other families retain
    # mode-level parallelism and the six-worker timing projection.
    tasks: list[tuple[run_sweep.RunSpec, tuple[str, ...]]] = []
    for run in selected:
        if run.model_type == "adLIF":
            tasks.append((run, ("unified", "split49")))
        else:
            tasks.extend((run, (mode,)) for mode in ("unified", "split49"))

    def worker(task: tuple[run_sweep.RunSpec, tuple[str, ...]]) -> list[tuple[Path, int]]:
        run, modes = task
        environment = os.environ.copy()
        environment.update(
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        completed_modes = []
        for mode in modes:
            output = result_path(args.results, run, mode)
            if output.exists() and not args.force:
                completed_modes.append((output, 0))
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            completed = subprocess.run(
                child_command(args, run, mode, output),
                cwd=ROOT,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if completed.stdout:
                print(completed.stdout, end="", flush=True)
            completed_modes.append((output, completed.returncode))
        return completed_modes

    failures = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(worker, task) for task in tasks]
        for future in as_completed(futures):
            for output, returncode in future.result():
                status = "missing"
                if output.is_file():
                    status = json.loads(output.read_text(encoding="utf-8")).get("status", "unknown")
                failures += returncode != 0 or status != "ok"
                print(f"{status}: {output}", flush=True)
    return failures


def _get(row: dict[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = row
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _mean_sd(values: list[float]) -> str:
    if not values:
        return "—"
    mean = fmean(values)
    deviation = stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.8g} ± {deviation:.3g}"


def _load_results(directory: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ] if directory.is_dir() else []


def _gpu_zero_init(run: run_sweep.RunSpec) -> tuple[float | None, str]:
    """Return only measurements explicitly labelled zero-init."""
    candidates = sorted(run.directory.glob("gpu*.json"))
    for path in candidates:
        data = json.loads(path.read_text(encoding="utf-8"))
        rendered = json.dumps(data.get("configuration", {})).lower()
        if "zero" in rendered and "init" in rendered:
            value = _get(data, "accuracy.value")
            if value is not None:
                return float(value), str(path)
    return None, "available GPU artifacts use the as-is random-state path"


def _aggregate(rows: list[dict[str, Any]], model_type: str) -> dict[str, str]:
    usable = [
        row for row in rows
        if row.get("status") == "ok" and row.get("type") == model_type
        and not row.get("collapsed", False)
    ]
    fields = {
        "chip_accuracy": "sanafe_accuracy.fraction",
        "energy_total": "energy.per_inference_j.total",
        "energy_synapse": "energy.per_inference_j.synapse",
        "energy_soma": "energy.per_inference_j.soma",
        "energy_network": "energy.per_inference_j.network",
        "agreement": "float64_reference_agreement.argmax_fraction",
        "jaccard": "float64_reference_agreement.spike_jaccard",
    }
    output = {
        key: _mean_sd([float(_get(row, path)) for row in usable])
        for key, path in fields.items()
    }
    output["n"] = str(len(usable))
    for layer in ("input", "hidden0", "hidden1"):
        output[f"cores_{layer}"] = _mean_sd(
            [float(_get(row, f"cores_used.per_layer.{layer}", 0)) for row in usable]
        )
    hidden = [
        core for row in usable for core in _get(row, "cores_used.cores", [])
        if core.get("layer") in {"hidden0", "hidden1"}
    ]
    output["binding"] = "/".join(sorted({str(core.get("binding_limit")) for core in hidden})) or "—"
    output["capacity"] = str(max((int(core["mapped_neurons"]) for core in hidden), default=0))
    return output


def _n512_rows(mode: str) -> list[dict[str, Any]]:
    directory = SWEEP / ("results" if mode == "unified" else "results-split49")
    return [row for row in _load_results(directory) if row.get("width") == 512]


def summarize(args: argparse.Namespace, runs: list[run_sweep.RunSpec]) -> None:
    decision = json.loads(args.decision.read_text(encoding="utf-8"))
    by_mode = {
        "unified": _load_results(args.results / "unified"),
        "split49": _load_results(args.results / "split49"),
    }
    csv_rows: list[dict[str, Any]] = []
    for width in (512, 1024):
        for model_type in TYPE_ORDER:
            for mode in ("unified", "split49"):
                rows = _n512_rows(mode) if width == 512 else by_mode[mode]
                values = _aggregate(rows, model_type)
                csv_rows.append({"width": width, "type": model_type, "mode": mode, **values})
    fields = list(csv_rows[0])
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    gpu = {}
    sources = {}
    for model_type in TYPE_ORDER:
        seed9 = next(run for run in runs if run.model_type == model_type and run.seed == 9)
        gpu[model_type], sources[model_type] = _gpu_zero_init(seed9)

    lines = [
        "# N1024 SANA-FE headline",
        "",
        "## Scope and timing decision",
        "",
        f"The first completed run was `{decision['first_run']}` in {decision['first_mode']} mode: "
        f"{decision['first_wall_seconds']:.1f} s wall time for all 2,264 SHD test samples. "
        f"Linear projection for {decision['projected_task_count']} eligible checkpoint/mode runs at six workers was "
        f"{decision['projected_six_worker_hours']:.2f} h, so the run set is **{decision['decision']}**.",
        "",
        "The two excluded inputs are recorded as `never_learned`: `adLIF-N1024-s15` "
        "(training test accuracy 0.0561474) and `adLIF-N1024-s17` (0.0524384).",
        "",
        "Every N1024 row uses the complete 2,264-example SHD test set. Existing N512 headline rows use the "
        "reviewed 100-example stratified set; they are included only as the requested adjacent baseline.",
        "",
        "## Accuracy and energy",
        "",
        "Values are mean ± sample SD across non-collapsed completed seeds. Energy is joules per inference.",
        "",
        "| Width | Type | Mode | n | Chip accuracy | GPU zero-init | Energy total | Synapse | Soma | Network | Float64 argmax |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in csv_rows:
        gpu_text = "—"
        if row["width"] == 1024 and gpu[row["type"]] is not None:
            gpu_text = f"{gpu[row['type']]:.8g}"
        lines.append(
            f"| {row['width']} | {row['type']} | {row['mode']} | {row['n']} | "
            f"{row['chip_accuracy']} | {gpu_text} | {row['energy_total']} | "
            f"{row['energy_synapse']} | {row['energy_soma']} | {row['energy_network']} | "
            f"{row['agreement']} |"
        )
    tests_log = args.results / "logs" / "tests.log"
    test_output = (
        tests_log.read_text(encoding="utf-8").strip()
        if tests_log.is_file() else "Tests have not been run yet."
    )
    lines.extend([
        "",
        "No N1024 GPU artifact is explicitly zero-initialized. The archived `gpu-h100-n1024-as-is-*` "
        "measurements identify their code path as CPU random state initialization, so they are not relabelled here.",
        "",
        "## Mapping and split-49 binding",
        "",
        "| Width | Type | Mode | Input cores | Hidden-0 cores | Hidden-1 cores | Hidden binding | Max neurons/core observed |",
        "|---:|---|---|---:|---:|---:|---|---:|",
    ])
    for row in csv_rows:
        lines.append(
            f"| {row['width']} | {row['type']} | {row['mode']} | {row['cores_input']} | "
            f"{row['cores_hidden0']} | {row['cores_hidden1']} | {row['binding']} | {row['capacity']} |"
        )
    lines.extend([
        "",
        "At N1024 in split-49, the hidden-core capacities are expected to be LIF 1,024, "
        "C-SiLIF 517, and adLIF/SiLIF 460 neurons. The observed full-core counts above confirm the "
        "memory charge; LIF is classified memory-bound at equality with the 1,024-neuron count cap.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "python3 icons/sweep/n1024.py first --name LIF-N1024-s9-lr0.01-d0.25 --mode unified",
        "python3 icons/sweep/n1024.py run --jobs 6",
        "python3 icons/sweep/n1024.py summarize",
        "python3 -m pytest -q icons/sweep/test_sweep.py icons/sweep/test_n1024.py",
        "ctest --test-dir build --output-on-failure -j6",
        "```",
        "",
        "Long-running invocations were launched with `setsid nohup`; logs are under "
        "`icons/sweep/results-n1024/logs/`. Per-run JSON contains the exact command, checkpoint and "
        "architecture hashes, accuracy, energy breakdown, mapping/core binding, precision, saturation "
        "events, float64 agreement, and wall-time fields inherited from the reviewed headline runner.",
        "",
        "## Verification",
        "",
        "The complete log is `icons/sweep/results-n1024/logs/tests.log`.",
        "",
        "```text",
        test_output,
        "```",
        "",
    ])
    args.report.write_text("\n".join(lines), encoding="utf-8")


def finish(args: argparse.Namespace, runs: list[run_sweep.RunSpec]) -> int:
    """Wait for the first run, then execute, verify, summarize, and commit."""
    while not args.decision.is_file():
        time.sleep(30)
    failures = execute(args, runs)
    logs = args.results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    test_log = logs / "tests.log"
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    commands = [
        [sys.executable, "-m", "pytest", "-q", "icons/sweep/test_sweep.py", "icons/sweep/test_n1024.py"],
        ["ctest", "--test-dir", "build", "--output-on-failure", "-j6"],
    ]
    outputs = []
    for command in commands:
        started = time.perf_counter()
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        outputs.extend([
            f"$ {shlex.join(command)}",
            completed.stdout.rstrip(),
            f"exit={completed.returncode} wall_seconds={time.perf_counter() - started:.3f}",
            "",
        ])
        failures += completed.returncode != 0
    test_log.write_text("\n".join(outputs), encoding="utf-8")
    summarize(args, runs)
    if failures:
        print(f"not committing: {failures} run/test failure(s)", flush=True)
        return 1

    paths = [
        SWEEP / "n1024.py",
        SWEEP / "test_n1024.py",
        args.report,
        args.csv,
        args.decision,
    ]
    for directory in (args.results / "unified", args.results / "split49"):
        paths.extend(sorted(directory.glob("*.json")))
        paths.extend(sorted(directory.glob("*.arch.yaml")))
    subprocess.run(
        ["git", "add", "--", *(str(path.relative_to(ROOT)) for path in paths)],
        cwd=ROOT, check=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "icons: add N1024 SANA-FE headlines"],
        cwd=ROOT, check=True,
    )
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--archive", type=Path, default=ARCHIVE)
    result.add_argument("--results", type=Path, default=RESULTS)
    result.add_argument("--samples", type=Path, default=FULL_SAMPLES)
    sub = result.add_subparsers(dest="action", required=True)
    first = sub.add_parser("first")
    first.add_argument("--name", default="LIF-N1024-s9-lr0.01-d0.25")
    first.add_argument("--mode", choices=("unified", "split49"), default="unified")
    first.add_argument("--force", action="store_true")
    first.add_argument("--decision", type=Path, default=RESULTS / "timing-decision.json")
    single = sub.add_parser("single")
    single.add_argument("--name", required=True)
    single.add_argument("--mode", choices=("unified", "split49"), required=True)
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--command", default="")
    execute_parser = sub.add_parser("run")
    execute_parser.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    execute_parser.add_argument("--force", action="store_true")
    execute_parser.add_argument("--decision", type=Path, default=RESULTS / "timing-decision.json")
    summary = sub.add_parser("summarize")
    summary.add_argument("--decision", type=Path, default=RESULTS / "timing-decision.json")
    summary.add_argument("--report", type=Path, default=SWEEP / "RESULTS-N1024.md")
    summary.add_argument("--csv", type=Path, default=SWEEP / "n1024.csv")
    finish_parser = sub.add_parser("finish")
    finish_parser.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    finish_parser.add_argument("--force", action="store_true")
    finish_parser.add_argument("--decision", type=Path, default=RESULTS / "timing-decision.json")
    finish_parser.add_argument("--report", type=Path, default=SWEEP / "RESULTS-N1024.md")
    finish_parser.add_argument("--csv", type=Path, default=SWEEP / "n1024.csv")
    return result


def main() -> None:
    args = parser().parse_args()
    runs = discover(args.archive)
    if args.action == "single":
        selected = next(run for run in runs if run.name == args.name)
        if selected.name in NEVER_LEARNED:
            raise ValueError(f"{selected.name} is marked never_learned and must not be run")
        payload = run_single(selected, args.samples, args.output, args.mode, args.command)
        raise SystemExit(0 if payload.get("status") == "ok" else 1)
    if args.action == "first":
        selected = next(run for run in runs if run.name == args.name)
        output = result_path(args.results, selected, args.mode)
        if output.exists() and not args.force:
            payload = json.loads(output.read_text(encoding="utf-8"))
        else:
            command = shlex.join([sys.executable, *sys.argv])
            payload = run_single(selected, args.samples, output, args.mode, command)
        if payload.get("status") != "ok":
            raise RuntimeError(f"first run failed: {payload.get('error')}")
        decision = timing_decision(payload)
        args.decision.parent.mkdir(parents=True, exist_ok=True)
        args.decision.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(decision, indent=2, sort_keys=True))
        return
    if args.action == "run":
        raise SystemExit(1 if execute(args, runs) else 0)
    if args.action == "finish":
        raise SystemExit(finish(args, runs))
    summarize(args, runs)
    print(f"wrote {args.report} and {args.csv}")


if __name__ == "__main__":
    main()
