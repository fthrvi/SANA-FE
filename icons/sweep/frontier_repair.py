#!/usr/bin/env python3
"""Full-test frontier repair and C-SiLIF reference diagnosis.

This driver is intentionally separate from ``frontier_experiments.py`` so the
reviewed frontier artifacts remain immutable.  It resumes from JSON outputs
and records every full-test field raise in a repair plan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from icons.sweep import frontier_experiments, run_sweep


ROOT = run_sweep.ROOT
SWEEP = run_sweep.SWEEP_ROOT
SOURCE = SWEEP / "results-frontier"
OUTPUT = SWEEP / "results-frontier-repair"
WIDTH_STEPS = (6, 8, 10, 12, 14, 16, 20, 24, 32)
MAX_ORDERED_STEPS = 6


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    frontier_experiments._write_json(path, payload)


def headline_width(model_type: str, field: str) -> int:
    kind = run_sweep.FIELD_LAYOUT[model_type][field][0]
    return 32 if kind == "state" else 24


def next_width(model_type: str, field: str, current: int) -> int | None:
    maximum = headline_width(model_type, field)
    larger = [value for value in WIDTH_STEPS if current < value <= maximum]
    return min(larger) if larger else None


def neuron_bits(model_type: str, fields: dict[str, int]) -> int:
    return run_sweep.field_precision(model_type, fields)["neuron_bits"]


def headline_fields(model_type: str) -> dict[str, int]:
    return {
        field: headline_width(model_type, field)
        for field in run_sweep.FIELD_LAYOUT[model_type]
    }


def state_at_headline_fields(
    model_type: str, fields: dict[str, int]
) -> dict[str, int]:
    result = dict(fields)
    for field, (kind, _integer_bits) in run_sweep.FIELD_LAYOUT[model_type].items():
        if kind == "state":
            result[field] = headline_width(model_type, field)
    return result


def failing_source_plans() -> list[dict]:
    plans = [load(path) for path in sorted((SOURCE / "plans").glob("*.json"))]
    return [plan for plan in plans if not plan["full_tolerance_pass"]]


def estimate(output: Path = OUTPUT, jobs: int = 8) -> dict:
    """Write a conservative to-headline estimate before any repair runs."""
    rows = []
    total_cpu_seconds = 0.0
    for plan in failing_source_plans():
        minimum = load(Path(plan["full_minimum_path"]))
        measured = float(minimum["timings_seconds"]["wall"])
        maximum_steps = sum(
            len([
                value for value in WIDTH_STEPS
                if bits < value <= headline_width(plan["type"], field)
            ])
            for field, bits in plan["final_fields"].items()
        )
        cpu_seconds = measured * maximum_steps
        total_cpu_seconds += cpu_seconds
        rows.append({
            "run_name": plan["run_name"],
            "width": plan["width"],
            "measured_initial_full_wall_seconds": measured,
            "maximum_steps_to_headline": maximum_steps,
            "conservative_cpu_hours": cpu_seconds / 3600.0,
        })
    payload = {
        "method": (
            "existing full-test wall time multiplied by every remaining "
            "one-step raise through the headline; divided by worker count"
        ),
        "jobs": jobs,
        "failing_rows": len(rows),
        "rows": rows,
        "conservative_cpu_hours": total_cpu_seconds / 3600.0,
        "conservative_parallel_hours": total_cpu_seconds / jobs / 3600.0,
        "exceeds_12_hours": total_cpu_seconds / jobs > 12 * 3600,
        "ordering": "N512 first, then N128",
    }
    write_json(output / "timing-estimate.json", payload)
    return payload


def step_payload(
    *,
    step: int,
    fields: dict[str, int],
    model_type: str,
    result_path: Path,
    result: dict,
    threshold: float,
    reused: bool,
    raised_field: str | None = None,
) -> dict:
    accuracy = (
        float(result["sanafe_accuracy"]["fraction"])
        if result.get("status") == "ok" else None
    )
    return {
        "step": step,
        "raised_field": raised_field,
        "fields": dict(fields),
        "neuron_bits": neuron_bits(model_type, fields),
        "result_path": str(result_path),
        "reused_existing_full_test_json": reused,
        "status": result.get("status"),
        "accuracy": accuracy,
        "full_tolerance_pass": (
            accuracy is not None and accuracy + 1e-12 >= threshold
        ),
    }


def initial_repair_plan(source: dict) -> dict:
    headline_path = Path(source["full_headline_path"])
    minimum_path = Path(source["full_minimum_path"])
    headline = load(headline_path)
    minimum = load(minimum_path)
    threshold = float(headline["sanafe_accuracy"]["fraction"]) - 0.01
    fields = dict(source["final_fields"])
    return {
        "run_name": source["run_name"],
        "type": source["type"],
        "width": source["width"],
        "seed": source["seed"],
        "collapsed": source["collapsed"],
        "source_plan": str(SOURCE / "plans" / f"{source['run_name']}.json"),
        "single_field_margins": dict(source["single_field_margins"]),
        "initial_fields": fields,
        "headline_full_path": str(headline_path),
        "headline_full_accuracy": float(headline["sanafe_accuracy"]["fraction"]),
        "threshold": threshold,
        "steps": [step_payload(
            step=0,
            fields=fields,
            model_type=source["type"],
            result_path=minimum_path,
            result=minimum,
            threshold=threshold,
            reused=True,
        )],
    }


def adopt_completed_collapsed_steps(plan: dict, output: Path) -> None:
    """Record already-measured collapsed-row JSONs without running anything."""
    if not plan["collapsed"]:
        return
    while True:
        step = len(plan["steps"])
        path = output / "full" / plan["run_name"] / f"repair-{step}.json"
        if not path.is_file():
            return
        result = load(path)
        fields = dict(result["precision"]["field_bits_overrides"])
        previous = plan["steps"][-1]["fields"]
        changed = [field for field in fields if fields[field] != previous[field]]
        if len(changed) != 1:
            raise RuntimeError(
                f"{plan['run_name']} step {step}: expected one raised field, "
                f"found {changed}"
            )
        plan["steps"].append(step_payload(
            step=step,
            fields=fields,
            model_type=plan["type"],
            result_path=path,
            result=result,
            threshold=plan["threshold"],
            reused=True,
            raised_field=changed[0],
        ))


def choose_raise(plan: dict) -> tuple[str, int]:
    current = plan["steps"][-1]["fields"]
    eligible = []
    for field, bits in current.items():
        raised = next_width(plan["type"], field, bits)
        if raised is None:
            continue
        removed = headline_width(plan["type"], field) - bits
        eligible.append((
            float(plan["single_field_margins"][field]),
            -removed,
            field,
            raised,
        ))
    if not eligible:
        raise RuntimeError(f"repair exhausted headline widths for {plan['run_name']}")
    _margin, _removed, field, raised = min(eligible)
    return field, raised


def repair(width: int, jobs: int, output: Path = OUTPUT) -> dict:
    if not (output / "timing-estimate.json").is_file():
        estimate(output, jobs)
    sources = [plan for plan in failing_source_plans() if plan["width"] == width]
    discovered = {run.name: run for run in frontier_experiments.frontier_runs()}
    plans = {}
    for source in sources:
        path = output / "plans" / f"{source['run_name']}.json"
        plans[source["run_name"]] = load(path) if path.is_file() else initial_repair_plan(source)
        adopt_completed_collapsed_steps(plans[source["run_name"]], output)
        write_json(path, plans[source["run_name"]])

    started = time.perf_counter()
    rounds = 0
    while True:
        tasks = []
        scheduled = []
        for name, plan in plans.items():
            ordered_steps = len(plan["steps"]) - 1
            if (
                plan["collapsed"]
                or plan["steps"][-1]["full_tolerance_pass"]
                or ordered_steps >= MAX_ORDERED_STEPS
            ):
                continue
            field, raised = choose_raise(plan)
            fields = dict(plan["steps"][-1]["fields"])
            fields[field] = raised
            step = len(plan["steps"])
            path = output / "full" / name / f"repair-{step}.json"
            tasks.append((
                discovered[name],
                SWEEP / "sample_ids_full.json",
                path,
                fields,
                "SPEC-FRONTIER-REPAIR R1 full-test one-field raise",
            ))
            scheduled.append((name, step, field, fields, path, path.is_file()))
        if not tasks:
            break
        frontier_experiments._run_tasks(tasks, jobs)
        for name, step, field, fields, path, reused in scheduled:
            result = load(path)
            plan = plans[name]
            plan["steps"].append(step_payload(
                step=step,
                fields=fields,
                model_type=plan["type"],
                result_path=path,
                result=result,
                threshold=plan["threshold"],
                reused=reused,
                raised_field=field,
            ))
            write_json(output / "plans" / f"{name}.json", plan)
        rounds += 1

    state_tasks = []
    state_scheduled = []
    for name, plan in plans.items():
        if (
            plan["collapsed"]
            or plan["steps"][-1]["full_tolerance_pass"]
            or "state_at_headline" in plan
        ):
            continue
        fields = state_at_headline_fields(
            plan["type"], plan["steps"][-1]["fields"]
        )
        path = output / "full" / name / "state-at-headline.json"
        state_tasks.append((
            discovered[name],
            SWEEP / "sample_ids_full.json",
            path,
            fields,
            "SPEC-FRONTIER-REPAIR amendment state-at-headline trial",
        ))
        state_scheduled.append((name, fields, path, path.is_file()))
    if state_tasks:
        frontier_experiments._run_tasks(state_tasks, jobs)
        for name, fields, path, reused in state_scheduled:
            plan = plans[name]
            plan["state_at_headline"] = step_payload(
                step=MAX_ORDERED_STEPS + 1,
                fields=fields,
                model_type=plan["type"],
                result_path=path,
                result=load(path),
                threshold=plan["threshold"],
                reused=reused,
                raised_field="all_state_fields",
            )
            write_json(output / "plans" / f"{name}.json", plan)

    for name, plan in plans.items():
        ordered_final = plan["steps"][-1]
        if plan["collapsed"]:
            rule = "collapsed_not_repaired"
            final = ordered_final
        elif ordered_final["full_tolerance_pass"]:
            rule = "ordered_raise"
            final = ordered_final
        elif plan["state_at_headline"]["full_tolerance_pass"]:
            rule = "state_at_headline"
            final = plan["state_at_headline"]
        else:
            rule = "headline_fallback"
            headline_path = Path(plan["headline_full_path"])
            final = step_payload(
                step=MAX_ORDERED_STEPS + 2,
                fields=headline_fields(plan["type"]),
                model_type=plan["type"],
                result_path=headline_path,
                result=load(headline_path),
                threshold=plan["threshold"],
                reused=True,
                raised_field="headline_fallback",
            )
        plan["repair_rule"] = rule
        plan["final"] = final
        plan["repair_steps"] = (
            len(plan["steps"]) - 1 + int("state_at_headline" in plan)
        )
        plan["final_fields"] = dict(final["fields"])
        plan["final_neuron_bits"] = final["neuron_bits"]
        plan["final_full_accuracy"] = final["accuracy"]
        plan["full_tolerance_pass"] = final["full_tolerance_pass"]
        write_json(output / "plans" / f"{name}.json", plan)

    manifest_path = output / f"manifest-N{width}.json"
    previous_manifest = load(manifest_path) if manifest_path.is_file() else None
    ran_experiments = rounds > 0 or bool(state_tasks)
    elapsed = time.perf_counter() - started
    width_manifest = {
        "status": (
            "ok" if all(
                plan["repair_rule"] == "collapsed_not_repaired"
                or plan["full_tolerance_pass"]
                for plan in plans.values()
            )
            else "failed"
        ),
        "width": width,
        "runs": len(plans),
        "rounds_this_invocation": (
            rounds if ran_experiments or previous_manifest is None
            else previous_manifest["rounds_this_invocation"]
        ),
        "wall_seconds_this_invocation": (
            elapsed if ran_experiments or previous_manifest is None
            else previous_manifest["wall_seconds_this_invocation"]
        ),
        "repair_rule_counts": dict(sorted(Counter(
            plan["repair_rule"] for plan in plans.values()
        ).items())),
        "plans": [str(output / "plans" / f"{name}.json") for name in sorted(plans)],
    }
    write_json(manifest_path, width_manifest)
    manifests = [
        load(path) for path in (output / "manifest-N512.json", output / "manifest-N128.json")
        if path.is_file()
    ]
    write_json(output / "manifest.json", {
        "status": "ok" if len(manifests) == 2 and all(row["status"] == "ok" for row in manifests) else "partial",
        "width_manifests": manifests,
        "wall_seconds": sum(float(row["wall_seconds_this_invocation"]) for row in manifests),
    })
    return width_manifest


def speculate(
    run_names: list[str], after_step: int, through_step: int,
    jobs: int, output: Path = OUTPUT,
) -> dict:
    """Precompute later deterministic repair candidates in otherwise-idle slots.

    Selection is still performed sequentially by :func:`repair`; these files
    are merely reusable full-test JSONs for configurations whose field order
    is already fixed by the subset margins.
    """
    discovered = {run.name: run for run in frontier_experiments.frontier_runs()}
    tasks = []
    configurations = []
    for name in run_names:
        plan = load(output / "plans" / f"{name}.json")
        fields = dict(plan["steps"][-1]["fields"])
        simulated = {**plan, "steps": list(plan["steps"])}
        for step in range(len(plan["steps"]), through_step + 1):
            field, raised = choose_raise(simulated)
            fields[field] = raised
            placeholder = {
                "step": step,
                "fields": dict(fields),
                "full_tolerance_pass": False,
            }
            simulated["steps"].append(placeholder)
            if step <= after_step:
                continue
            path = output / "full" / name / f"repair-{step}.json"
            tasks.append((
                discovered[name], SWEEP / "sample_ids_full.json", path,
                dict(fields),
                "SPEC-FRONTIER-REPAIR R1 precomputed sequential candidate",
            ))
            configurations.append({
                "run_name": name, "step": step, "raised_field": field,
                "fields": dict(fields), "result_path": str(path),
            })
    started = time.perf_counter()
    frontier_experiments._run_tasks(tasks, jobs)
    payload = {
        "status": "ok",
        "after_step": after_step,
        "through_step": through_step,
        "configurations": configurations,
        "wall_seconds": time.perf_counter() - started,
    }
    write_json(output / "speculative-candidates.json", payload)
    return payload


def first_spike_difference(expected: list[torch.Tensor], observed: list[torch.Tensor]) -> dict | None:
    checked = 0
    timesteps = expected[0].shape[1]
    for timestep in range(timesteps):
        for layer in range(len(expected)):
            exp = expected[layer][0, timestep].to(torch.bool)
            obs = observed[layer][timestep].to(torch.bool)
            different = torch.nonzero(exp != obs).flatten()
            if different.numel():
                neuron = int(different[0])
                return {
                    "layer": layer,
                    "timestep_zero_based": timestep,
                    "neuron": neuron,
                    "reference_spike": bool(exp[neuron]),
                    "plugin_spike": bool(obs[neuron]),
                    "equal_spike_values_checked_before_divergence": checked + neuron,
                }
            checked += exp.numel()
    return None


def csilif_diagnostic(output: Path = OUTPUT / "csilif-diagnostic") -> dict:
    """Compare legacy and corrected mixed-width references on SHD sample 0."""
    sys.path.insert(0, str(ROOT / "build"))
    import sanafe

    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    run = next(
        item for item in frontier_experiments.frontier_runs()
        if item.name == "CSiLIF-N512-s9"
    )
    fields = {
        "alpha_imag": 8, "alpha_real": 8, "b": 6,
        "bias": 6, "u_imag": 14, "u_real": 12,
    }
    module, model = run_sweep._make_model(run)
    dataset = module.SHDDataset(module.SHD_TEST)
    sample, _label = dataset.sample(0)
    precision = run_sweep._precision_config(
        module, model, run.model_type, 32, 24, dataset, run
    )
    precision["field_bits_overrides"] = fields
    config = run_sweep._fixed_config(module, "CSiLIF", precision)
    corrected_output, corrected_hidden = model.forward(
        sample.unsqueeze(0), init="zero", arithmetic="fixed", sequential=True,
        fixed_config=config,
    )
    # Reproduce the pre-fix call path: only the global widths reached forward,
    # so forward rebuilt a config without any field overrides.
    legacy_output, legacy_hidden = model.forward(
        sample.unsqueeze(0), init="zero", arithmetic="fixed", sequential=True,
        state_bits=config.state_bits, param_bits=config.param_bits,
        state_int_bits=config.state_int_bits, alpha_int_bits=config.alpha_int_bits,
        gain_int_bits=config.gain_int_bits, bias_int_bits=config.bias_int_bits,
    )
    arch_path = output / "diagnostic.arch.yaml"
    constants = run_sweep.write_architecture(
        arch_path, "CSiLIF", precision, field_bits=fields
    )
    network, core_layers = run_sweep.build_network(
        sanafe, sanafe.load_arch(str(arch_path)), model, "CSiLIF", 512,
        sample, constants,
    )
    chip = sanafe.SpikingChip(sanafe.load_arch(str(arch_path)))
    chip.load(network)
    chip.reset()
    simulation = chip.sim(
        run_sweep.N_STEPS + 2, timing_model="detailed",
        processing_threads=1, scheduler_threads=1, spike_trace=True,
    )
    observed = run_sweep.simulator_spikes(simulation["spike_trace"], 512)
    corrected_counts = [
        run_sweep._metrics(run_sweep._counts(corrected_hidden[index][0], observed[index]))
        for index in range(2)
    ]
    legacy_counts = [
        run_sweep._metrics(run_sweep._counts(legacy_hidden[index][0], observed[index]))
        for index in range(2)
    ]
    legacy_formats = module.FixedPointConfig(
        state_bits=config.state_bits, param_bits=config.param_bits,
        state_int_bits=config.state_int_bits, alpha_int_bits=config.alpha_int_bits,
        gain_int_bits=config.gain_int_bits, bias_int_bits=config.bias_int_bits,
    ).formats()
    payload = {
        "status": "ok" if all(row["agreement"] == 1.0 for row in corrected_counts) else "failed",
        "run_name": run.name,
        "sample_id": 0,
        "fields": fields,
        "first_divergent_configuration_value": {
            "name": "u_real.total_bits",
            "legacy_reference": legacy_formats["u_real"].bits,
            "plugin_and_corrected_reference": config.formats()["u_real"].bits,
        },
        "first_legacy_reference_plugin_spike_divergence": first_spike_difference(legacy_hidden, observed),
        "first_corrected_reference_plugin_spike_divergence": first_spike_difference(corrected_hidden, observed),
        "legacy_reference_plugin_layers": legacy_counts,
        "corrected_reference_plugin_layers": corrected_counts,
        "legacy_argmax": int(torch.argmax(legacy_output, dim=1)[0]),
        "corrected_argmax": int(torch.argmax(corrected_output, dim=1)[0]),
        "cause": (
            "icons/sweep/run_sweep.py _reference_forward constructed the mixed-width "
            "FixedPointConfig but passed only global scalar widths to CSiLIFReference.forward"
        ),
        "fix": (
            "pass fixed_config through CSiLIFReference.forward and accuracy so per-field "
            "overrides reach _fixed_hidden"
        ),
        "architecture": str(arch_path),
        "mapped_layers": core_layers,
    }
    write_json(output / "diagnostic.json", payload)
    return payload


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    sub = result.add_subparsers(dest="action", required=True)
    estimate_parser = sub.add_parser("estimate")
    estimate_parser.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
    repair_parser = sub.add_parser("repair")
    repair_parser.add_argument("--width", type=int, required=True, choices=(512, 128))
    repair_parser.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
    speculate_parser = sub.add_parser("speculate")
    speculate_parser.add_argument("--run", action="append", required=True)
    speculate_parser.add_argument("--after-step", type=int, required=True)
    speculate_parser.add_argument("--through-step", type=int, required=True)
    speculate_parser.add_argument("--jobs", type=int, default=6, choices=range(1, 9))
    sub.add_parser("csilif-diagnostic")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.action == "estimate":
        print(json.dumps(estimate(jobs=args.jobs), indent=2, sort_keys=True))
    elif args.action == "repair":
        print(json.dumps(repair(args.width, args.jobs), indent=2, sort_keys=True))
    elif args.action == "speculate":
        print(json.dumps(
            speculate(
                args.run, args.after_step, args.through_step, args.jobs
            ),
            indent=2,
            sort_keys=True,
        ))
    else:
        print(json.dumps(csilif_diagnostic(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
