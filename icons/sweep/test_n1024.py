from __future__ import annotations

import json
import sys
from pathlib import Path


SWEEP = Path(__file__).resolve().parent
if str(SWEEP) not in sys.path:
    sys.path.insert(0, str(SWEEP))

import n1024


def test_expected_inventory_and_never_learned() -> None:
    assert len(n1024.expected_names()) == 12
    assert n1024.NEVER_LEARNED == {
        "adLIF-N1024-s15",
        "adLIF-N1024-s17",
    }


def test_timing_decision_threshold() -> None:
    base = {
        "run_name": "LIF-N1024-s9-lr0.01-d0.25",
        "memory_mode": "unified",
        "timings_seconds": {"wall": 10 * 3600 * 6 / 20},
    }
    assert n1024.timing_decision(base)["seed9_only"] is False
    base["timings_seconds"]["wall"] += 1
    assert n1024.timing_decision(base)["seed9_only"] is True


def test_gpu_random_init_is_not_reported_as_zero(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "gpu-as-is.json").write_text(
        json.dumps({
            "configuration": {"code_path_label": "CPU torch.rand state initialization"},
            "accuracy": {"value": 0.9},
        }),
        encoding="utf-8",
    )
    fake = type("FakeRun", (), {"directory": directory})()
    value, note = n1024._gpu_zero_init(fake)
    assert value is None
    assert "random-state" in note
