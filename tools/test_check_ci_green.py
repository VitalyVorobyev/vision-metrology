"""The release gate's decision, on the ways a CI run on `main` really ends."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_ci_green", Path(__file__).with_name("check-ci-green.py")
)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

STEP = [{"name": "Test", "conclusion": "failure"}]


def job(name, conclusion, steps=STEP):
    return {"name": name, "conclusion": conclusion, "steps": steps}


def test_a_green_run_passes():
    assert gate.verdict([job("Rust Quality (ubuntu)", "success")]) == ([], [])


def test_a_macos_job_without_a_runner_only_warns():
    blocking, warnings = gate.verdict(
        [job("Rust Quality (ubuntu)", "success"), job("Tests (macos-latest)", "cancelled", [])]
    )
    assert blocking == []
    assert len(warnings) == 1


def test_a_macos_job_that_ran_and_did_not_pass_blocks():
    for conclusion in ("failure", "cancelled", "timed_out"):
        blocking, _ = gate.verdict(
            [job("Rust Quality (ubuntu)", "success"), job("Tests (macos-latest)", conclusion)]
        )
        assert blocking, conclusion


def test_a_superseded_run_blocks():
    jobs = [job("Rust Quality (ubuntu)", "cancelled", []), job("Tests (macos-latest)", "cancelled", [])]
    assert gate.verdict(jobs)[0]


def test_a_run_without_jobs_blocks():
    assert gate.verdict([])[0]
