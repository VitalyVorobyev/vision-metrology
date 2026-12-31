"""Which pushes and pull requests may skip the code jobs, on a repository made for the test."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("changed-code.sh")


def git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    done = subprocess.run(["git", *who, *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.fixture
def decide(tmp_path):
    """Commits the files on top of a base and returns what the script prints for the event."""
    repo, bin_ = tmp_path / "repo", tmp_path / "bin"
    repo.mkdir()
    bin_.mkdir()
    gh = bin_ / "gh"
    gh.write_text('#!/bin/sh\n[ "$PASSED" = error ] && exit 1\necho "$PASSED"\n')
    gh.chmod(0o755)
    git(repo, "init", "-q")
    git(repo, "remote", "add", "origin", str(repo))
    git(repo, "commit", "-q", "--allow-empty", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")

    def run(*files, event="push", before=base, passed="1"):
        for file in files:
            path = repo / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "--allow-empty", "-m", "change")
        env = {
            **os.environ,
            "PATH": f"{bin_}:{os.environ['PATH']}",
            "EVENT": event,
            "BEFORE": before,
            "PASSED": passed,
        }
        done = subprocess.run([SCRIPT], cwd=repo, env=env, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    return run


DOCS = ("docs/dev/roadmap.md", ".claude/agents/reviewer.md", "CONTRIBUTING.md")


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_only_documentation_skips(decide, event):
    assert decide(*DOCS, event=event) == "code=false"


@pytest.mark.parametrize("event", ["push", "pull_request"])
@pytest.mark.parametrize(
    "file",
    ["README.md", "CHANGELOG.md", "book/src/intro.md", "docs/ribbon.md", "docs/evidence/surface.md",
     "Cargo.lock", ".github/workflows/ci.yml", "crates/a/CONTRIBUTING.md"],
)  # fmt: skip
def test_anything_else_beside_it_is_code(decide, event, file):
    assert decide(*DOCS, file, event=event) == "code=true"


def test_every_commit_of_a_push_counts(decide):
    decide("src/lib.rs")
    assert decide(*DOCS) == "code=true"


@pytest.mark.parametrize(
    "unclear",
    [{"passed": "0"}, {"passed": "error"}, {"before": "0" * 40}, {"before": ""},
     {"event": "workflow_dispatch"}],
)  # fmt: skip
def test_the_unclear_is_code(decide, unclear):
    """Among them a push whose predecessor was cancelled or failed."""
    assert decide(*DOCS, **unclear) == "code=true"


def test_no_change_is_code(decide):
    assert decide() == "code=true"
