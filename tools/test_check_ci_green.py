"""The release gate's decision, on the ways a CI run on `main` really ends."""

import importlib.util
import re
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_ci_green", Path(__file__).with_name("check-ci-green.py")
)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

STEP = [{"name": "Test", "conclusion": "failure"}]


def job(name, conclusion, steps=STEP):
    return {"name": name, "conclusion": conclusion, "steps": steps}


def run(**changed):
    """Every required job, green except for the ones given as name=(conclusion, steps)."""
    jobs = {prefix: job(prefix, "success") for prefix in gate.REQUIRED}
    for prefix, (conclusion, steps) in changed.items():
        name = next(p for p in gate.REQUIRED if prefix in p.lower())
        jobs[name] = job(name, conclusion, steps)
    return list(jobs.values())


def test_a_green_run_passes():
    assert gate.verdict(run()) == ([], [])


def test_a_macos_job_without_a_runner_only_warns():
    blocking, warnings = gate.verdict(run(macos=("cancelled", [])))
    assert blocking == []
    assert len(warnings) == 1


def test_a_macos_job_that_ran_and_did_not_pass_blocks():
    for conclusion in ("failure", "cancelled", "timed_out"):
        assert gate.verdict(run(macos=(conclusion, STEP)))[0], conclusion


def test_a_windows_job_without_a_runner_blocks():
    assert gate.verdict(run(windows=("cancelled", [])))[0]


def test_a_skipped_job_blocks():
    assert gate.verdict(run(python=("skipped", [])))[0]


def test_a_missing_job_blocks():
    for i in range(len(gate.REQUIRED)):
        jobs = run()
        del jobs[i]
        assert gate.verdict(jobs)[0], gate.REQUIRED[i]


def test_a_superseded_run_blocks():
    assert gate.verdict([job(p, "cancelled", []) for p in gate.REQUIRED])[0]


def test_a_run_without_jobs_blocks():
    assert gate.verdict([])[0]


def test_the_required_jobs_are_those_of_the_workflow():
    workflow = Path(__file__).parents[1] / ".github" / "workflows" / gate.WORKFLOW
    names = re.findall(r"^    name: (.+)$", workflow.read_text(), re.MULTILINE)
    not_required = {"Changed paths", "Book (mdBook + KaTeX)", "Playbook (WASM + Web)"}
    assert not_required <= set(names)
    for name in set(names) - not_required:
        assert any(p.startswith(name) or name.startswith(p) for p in gate.REQUIRED), name
    for prefix in gate.REQUIRED:
        assert any(prefix.startswith(name) or name.startswith(prefix) for name in names), prefix
