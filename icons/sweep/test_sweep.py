from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from icons.sweep import run_sweep
from icons.sweep.run_sweep import RunSpec
from icons.sweep.summarize import headline_table, summarize


def _fake_archive(root: Path) -> Path:
    archive = root / "runs"
    for name in run_sweep._expected_names():
        matched_type = next(
            kind for kind, pattern in run_sweep.RUN_PATTERNS.items()
            if pattern.fullmatch(name)
        )
        match = run_sweep.RUN_PATTERNS[matched_type].fullmatch(name)
        assert match
        width, seed = map(int, match.groups())
        directory = archive / name
        checkpoint = directory / "checkpoints" / "best_model.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(name.encode())
        digest = hashlib.sha256(name.encode()).hexdigest()
        (directory / "run.json").write_text(
            json.dumps(
                {
                    "status": "ok", "model": matched_type,
                    "nb_hiddens": width, "seed": seed, "test_acc": 0.5,
                    "tag": "-lr0.01-d0.25" if matched_type == "LIF" else "",
                    "checkpoint_sha256": digest,
                }
            )
        )
        (directory / "collapse.json").write_text(json.dumps({"collapsed": False}))
    return archive


def _fake_identity(path: Path) -> tuple[str, int]:
    name = path.parent.parent.name
    kind = next(
        kind for kind, pattern in run_sweep.RUN_PATTERNS.items()
        if pattern.fullmatch(name)
    )
    match = run_sweep.RUN_PATTERNS[kind].fullmatch(name)
    assert match
    return kind, int(match.group(1))


def test_discovery_refuses_missing_not_ok_and_type_mismatch(tmp_path, monkeypatch):
    archive = _fake_archive(tmp_path)
    monkeypatch.setattr(run_sweep, "checkpoint_identity", _fake_identity)
    missing = archive / run_sweep._expected_names()[0]
    moved = tmp_path / "held"
    missing.rename(moved)
    with pytest.raises(FileNotFoundError, match="missing 1 required"):
        run_sweep.discover_runs(archive)
    moved.rename(missing)

    run_path = missing / "run.json"
    run = json.loads(run_path.read_text())
    run["status"] = "failed"
    run_path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="status"):
        run_sweep.discover_runs(archive)
    run["status"] = "ok"
    run["model"] = "LIF"
    run_path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="directory says"):
        run_sweep.discover_runs(archive)


def test_checkpoint_sha_mismatch_is_refused(tmp_path, monkeypatch):
    archive = _fake_archive(tmp_path)
    monkeypatch.setattr(run_sweep, "checkpoint_identity", _fake_identity)
    target = archive / run_sweep._expected_names()[0] / "checkpoints" / "best_model.pth"
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        run_sweep.discover_runs(archive)


def test_arch_neuron_bits_are_read_from_mutable_p3_source(tmp_path):
    source = tmp_path / "p3.cpp"
    text = run_sweep.P3_SOURCE.read_text()
    source.write_text(text.replace('{"LIF", 49}', '{"LIF", 50}', 1))
    path = tmp_path / "arch.yaml"
    precision = {
        "state_bits": 32, "param_bits": 24, "state_int_bits": 10,
        "alpha_int_bits": 1, "bias_int_bits": 4,
    }
    constants = run_sweep.write_architecture(
        path, "LIF", precision, p3_source=source
    )
    assert constants["neuron_bits"]["LIF"] == 50
    assert "neuron_bits: 50" in path.read_text()
    assert "neuron_bits: 49" not in path.read_text()


def test_default_arch_is_byte_identical_to_finished_unified_sweep(tmp_path):
    result_path = run_sweep.DEFAULT_RESULTS / "LIF-N64-s9-lr0.01-d0.25.json"
    if not result_path.exists():
        pytest.skip("full sweep results are archived, not in the release tree")
    result = json.loads(result_path.read_text())
    expected = Path(result["architecture"]["path"])
    generated = tmp_path / "arch.yaml"
    run_sweep.write_architecture(generated, "LIF", result["precision"])
    assert generated.read_bytes() == expected.read_bytes()


def test_split_arch_budget_is_read_from_mutable_p3_source(tmp_path):
    source = tmp_path / "p3.cpp"
    source.write_text(
        run_sweep.P3_SOURCE.read_text().replace(
            "static_cast<size_t>(calibration) * 1024UL",
            "static_cast<size_t>(calibration) * 2048UL",
            1,
        )
    )
    path = tmp_path / "split.yaml"
    precision = {
        "state_bits": 32, "param_bits": 24, "state_int_bits": 10,
        "alpha_int_bits": 1, "bias_int_bits": 4,
    }
    constants = run_sweep.write_architecture(
        path, "LIF", precision, p3_source=source,
        memory_mode="split", split_calibration=49,
    )
    assert constants["memory_bits"] == 49 * 2048
    assert "memory_bits: 100352" in path.read_text()
    assert "memory_mode: split" in path.read_text()


def test_split_mode_requires_calibration():
    with pytest.raises(SystemExit):
        run_sweep.parse_args(["--memory-mode", "split", "discover"])


def test_headline_field_decomposition_reproduces_p3_constants():
    constants = run_sweep.read_p3_constants()
    for model_type, expected in constants["neuron_bits"].items():
        derived = run_sweep.field_precision(model_type)
        assert derived["neuron_bits"] == expected
        assert derived["fixed_overhead"] == {"spike": 1}


def test_field_override_changes_neuron_bits_and_capacity_exactly(tmp_path):
    precision = {
        "state_bits": 32, "param_bits": 24, "state_int_bits": 10,
        "alpha_int_bits": 1, "bias_int_bits": 5,
        "field_bits_overrides": {"u": 16},
    }
    path = tmp_path / "field.yaml"
    constants = run_sweep.write_architecture(
        path, "LIF", precision, field_bits={"u": 16},
        memory_mode="split", split_budget_bits=4096,
    )
    assert constants["neuron_bits"]["LIF"] == 41
    assert constants["field_precision"]["LIF"]["fields"] == {
        "u": 16, "alpha": 12, "bias": 12,
    }
    assert run_sweep._layer_capacity(constants, 41, 140) == 4096 // 41
    text = path.read_text()
    assert "u_bits: 16" in text
    assert "neuron_bits: 41" in text


def test_csilif_reference_forward_preserves_mixed_field_widths():
    from icons import reference

    calls = []

    class RecordingModel:
        def forward(self, _x, **kwargs):
            calls.append(kwargs)
            return "output", "hidden"

    precision = {
        "state_bits": 32,
        "param_bits": 24,
        "state_int_bits": 8,
        "alpha_int_bits": 0,
        "gain_int_bits": 1,
        "bias_int_bits": 2,
        "field_bits_overrides": {
            "u_real": 12,
            "u_imag": 14,
            "alpha_real": 8,
            "alpha_imag": 8,
            "b": 6,
            "bias": 6,
        },
    }
    run_sweep._reference_forward(
        RecordingModel(),
        SimpleNamespace(FixedPointConfig=reference.FixedPointConfig),
        "CSiLIF",
        object(),
        precision,
        {},
    )
    fixed_config = calls[0]["fixed_config"]
    assert fixed_config.formats()["u_real"].bits == 12
    assert fixed_config.formats()["u_imag"].bits == 14
    assert fixed_config.formats()["alpha_real"].bits == 8
    assert fixed_config.formats()["alpha_imag"].bits == 8
    assert fixed_config.formats()["gain"].bits == 6
    assert fixed_config.formats()["bias"].bits == 6


def test_frontier_repair_state_at_headline_changes_only_state_fields():
    from icons.sweep import frontier_repair

    fields = {
        "a": 6,
        "alpha": 24,
        "b": 6,
        "beta": 10,
        "bias": 8,
        "u": 24,
        "w": 32,
    }
    assert frontier_repair.state_at_headline_fields("adLIF", fields) == {
        **fields,
        "u": 32,
        "w": 32,
    }
    assert frontier_repair.MAX_ORDERED_STEPS == 6


def test_frontier_repair_adopts_completed_collapsed_json(tmp_path):
    from icons.sweep import frontier_repair

    plan = {
        "collapsed": True,
        "run_name": "collapsed-row",
        "type": "LIF",
        "threshold": 0.8,
        "steps": [{"fields": {"alpha": 8, "bias": 6, "u": 16}}],
    }
    result_path = tmp_path / "full" / "collapsed-row" / "repair-1.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps({
        "status": "ok",
        "sanafe_accuracy": {"fraction": 0.7},
        "precision": {
            "field_bits_overrides": {"alpha": 10, "bias": 6, "u": 16}
        },
    }))

    frontier_repair.adopt_completed_collapsed_steps(plan, tmp_path)

    assert len(plan["steps"]) == 2
    assert plan["steps"][-1]["raised_field"] == "alpha"
    assert plan["steps"][-1]["reused_existing_full_test_json"] is True
    assert plan["steps"][-1]["accuracy"] == 0.7


@pytest.mark.parametrize(
    ("name", "needle", "unchanged"),
    [
        ("access", "energy_access_per_bit:", "energy_update_per_op:"),
        ("update", "energy_update_per_op:", "energy_access_per_bit:"),
        ("synapse", "energy_process_spike:", "energy_north_hop:"),
        ("network", "energy_north_hop:", "energy_process_spike:"),
    ],
)
def test_each_cost_scale_changes_only_its_component(
    tmp_path, name, needle, unchanged
):
    precision = {
        "state_bits": 32, "param_bits": 24, "state_int_bits": 10,
        "alpha_int_bits": 1, "bias_int_bits": 5,
    }
    baseline = tmp_path / "baseline.yaml"
    scaled = tmp_path / f"{name}.yaml"
    run_sweep.write_architecture(baseline, "LIF", precision)
    factors = dict(run_sweep.DEFAULT_SCALES)
    factors[name] = 2.0
    constants = run_sweep.write_architecture(
        scaled, "LIF", precision, scales=factors
    )
    base_lines = baseline.read_text().splitlines()
    scaled_lines = scaled.read_text().splitlines()
    changed = [
        (left.strip(), right.strip())
        for left, right in zip(base_lines, scaled_lines) if left != right
    ]
    assert any(needle in left for left, _right in changed)
    assert not any(unchanged in left for left, _right in changed)
    assert constants["scale_factors"][name] == 2.0


def test_core_memory_override_changes_only_analytic_binding():
    default = run_sweep.read_p3_constants()
    small = run_sweep.read_p3_constants(core_memory_bits=24 * 1024 * 8)
    default_capacity = run_sweep._layer_capacity(default, 49, 700)
    small_capacity = run_sweep._layer_capacity(small, 49, 700)
    assert default_capacity == 278
    assert small_capacity == (24 * 1024 * 8) // (49 + 700 * 8)
    assert small_capacity < default_capacity
    assert small["neuron_bits"] == default["neuron_bits"]


def test_split_budget_override_changes_exact_capacity():
    budget = 49 * 256
    constants = run_sweep.read_p3_constants(
        memory_mode="split", split_budget_bits=budget
    )
    assert constants["memory_bits"] == budget
    assert run_sweep._layer_capacity(constants, 49, 700) == 256
    assert constants["neuron_bits"] == run_sweep.read_p3_constants()["neuron_bits"]


def _spec(tmp_path: Path, *, collapsed: bool = False, seed: int = 9) -> RunSpec:
    checkpoint = tmp_path / f"checkpoint-{seed}.pth"
    checkpoint.write_bytes(b"checkpoint")
    return RunSpec(
        name=f"LIF-N64-s{seed}-lr0.01-d0.25", model_type="LIF", width=64,
        seed=seed, tag="-lr0.01-d0.25", directory=tmp_path,
        checkpoint=checkpoint, run_json=tmp_path / "run.json",
        collapse_json=tmp_path / "collapse.json",
        checkpoint_sha256=hashlib.sha256(b"checkpoint").hexdigest(),
        training_test_acc=0.5, collapsed=collapsed,
    )


def test_failed_run_writes_json_and_summarizer_counts_it(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    monkeypatch.setattr(run_sweep, "_make_model", lambda _run: (_ for _ in ()).throw(RuntimeError("boom")))
    output = tmp_path / "results" / f"{spec.name}.json"
    result = run_sweep.run_one(
        spec, {"id": "two", "sample_ids": [0, 1]}, output
    )
    assert result["status"] == "failed"
    assert json.loads(output.read_text())["error"]["message"] == "boom"
    report = summarize(tmp_path / "results", tmp_path / "RESULTS.md")
    assert report["failed_jsons"] == 1
    assert "counted 1 failed JSON" in (tmp_path / "RESULTS.md").read_text()


def _headline_row(seed: int, value: float, collapsed: bool) -> dict:
    return {
        "status": "ok", "type": "LIF", "width": 64, "seed": seed,
        "collapsed": collapsed, "cores_used": {"total": value, "cores": []},
        "energy": {"per_inference_j": {"total": value}},
        "spikes_per_inference": {"total": value},
        "simulated_latency": {"per_inference_s": value},
        "sanafe_accuracy": {"fraction": value},
        "float64_reference_agreement": {"argmax_fraction": value},
    }


def test_summarize_excludes_collapsed_from_mean_but_reports_count():
    table = headline_table(
        [_headline_row(9, 1.0, False), _headline_row(15, 3.0, False),
         _headline_row(17, 100.0, True)]
    )
    row = next(item for item in table if item["type"] == "LIF" and item["width"] == 64)
    assert row["n"] == 2
    assert row["collapsed"] == 1
    assert row["cores"].startswith("2 ")


def test_tiny_real_sanafe_split_end_to_end(tmp_path):
    archive = run_sweep.DEFAULT_ARCHIVE
    runs = run_sweep.discover_runs(archive)
    spec = next(
        run for run in runs
        if run.model_type == "LIF" and run.width == 64 and run.seed == 9
    )
    output = tmp_path / f"{spec.name}.json"
    result = run_sweep.run_one(
        spec, {"id": "tiny-real-0-1", "sample_ids": [0, 1]}, output,
        command="pytest tiny real split end-to-end",
        memory_mode="split", split_calibration=49,
    )
    assert result["status"] == "ok", result.get("error")
    for field in (
        "run_name", "type", "width", "seed", "tag", "collapsed", "checkpoint",
        "training_test_acc", "precision", "sample_set", "cores_used", "cost_model",
        "energy", "time_steps_per_inference", "simulated_latency",
        "spikes_per_inference", "sanafe_accuracy", "float64_reference_agreement",
        "git_sha", "architecture", "timings_seconds", "command",
        "memory_mode", "memory_bits", "split_calibration",
    ):
        assert field in result
    assert result["memory_mode"] == "split"
    assert result["memory_bits"] == 49 * 1024
    assert result["split_calibration"] == 49
    hidden = [
        core for core in result["cores_used"]["cores"]
        if core["layer"].startswith("hidden")
    ]
    assert hidden
    assert all(core["binding_limit"] == "memory" for core in hidden)
    assert all(core["memory_bits"] // 49 == 1024 for core in hidden)
    assert result["sample_set"]["count"] == 2
    assert result["architecture"]["sha256"] == run_sweep.sha256_file(
        Path(result["architecture"]["path"])
    )
