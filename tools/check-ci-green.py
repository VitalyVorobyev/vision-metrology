#!/usr/bin/env python3
"""Refuse to publish a commit whose CI run on `main` did not pass.

    python3 tools/check-ci-green.py [SHA]        # default: HEAD

Reads the newest CI run of the commit's push to `main` through the `gh` CLI, waits for it to
finish, and checks every job. GitHub sometimes assigns no macOS runner and cancels the job
before its first step; such a job is reported as a warning, because the release checklist
covers macOS by hand. A macOS job that ran and failed still blocks.

Exit status: 0 when the commit may be published, 1 otherwise.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

WORKFLOW = "ci.yml"
WAIT_S = 90 * 60
POLL_S = 60


def verdict(jobs: list[dict]) -> tuple[list[str], list[str]]:
    """The reasons a finished run blocks a release, and its warnings."""
    blocking, warnings = [], []
    for job in jobs:
        name, conclusion = job["name"], job["conclusion"]
        if conclusion in ("success", "skipped"):
            continue
        never_ran = conclusion == "cancelled" and not job.get("steps")
        if never_ran and "macos" in name.lower():
            warnings.append(f"{name}: no runner was assigned; test it on a Mac")
        else:
            blocking.append(f"{name}: {conclusion}")
    if not any(job["conclusion"] == "success" for job in jobs):
        blocking.append("no job of the run succeeded")
    return blocking, warnings


def gh_json(*args: str):
    out = subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def newest_run(sha: str) -> dict | None:
    runs = gh_json(
        "run", "list", "--workflow", WORKFLOW, "--commit", sha, "--branch", "main",
        "--event", "push", "--limit", "1", "--json", "databaseId,status,url",
    )  # fmt: skip
    return runs[0] if runs else None


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    sha = subprocess.run(
        ["git", "rev-parse", f"{ref}^{{commit}}"], check=True, capture_output=True, text=True
    ).stdout.strip()

    deadline = time.monotonic() + WAIT_S
    while True:
        run = newest_run(sha)
        if run is None:
            print(f"::error::{sha} has no CI run from a push to main")
            return 1
        if run["status"] == "completed":
            break
        if time.monotonic() > deadline:
            print(f"::error::the CI run did not finish in time: {run['url']}")
            return 1
        print(f"waiting for {run['url']} ({run['status']})", flush=True)
        time.sleep(POLL_S)

    jobs = gh_json("run", "view", str(run["databaseId"]), "--json", "jobs")["jobs"]
    blocking, warnings = verdict(jobs)
    for w in warnings:
        print(f"::warning::{w}")
    for b in blocking:
        print(f"::error::{b}")
    if blocking:
        print(f"Not publishing {sha}. Re-run the failed jobs, then this one: {run['url']}")
        return 1
    print(f"{sha} passed CI: {run['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
