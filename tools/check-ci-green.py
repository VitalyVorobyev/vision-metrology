#!/usr/bin/env python3
"""Refuse to publish a commit whose CI run on `main` did not pass.

    python3 tools/check-ci-green.py [SHA]        # default: HEAD

Reads the newest CI run of the commit's push to `main` through the `gh` CLI, waits for it to
finish, and checks every job. macOS is not in that run: `tools/test-mac.sh` covers it by hand.

Exit status: 0 when the commit may be published, 1 otherwise.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

WORKFLOW = "ci.yml"
WAIT_S = 90 * 60
#: How long a run may take to appear after a push of `main` and the tag together.
APPEAR_S = 10 * 60
POLL_S = 60
#: Jobs that must be in the run, by the start of their name. A job that is renamed, removed or
#: skipped blocks the release until this list says otherwise.
#: `Book` and `Playbook` build the site, not a package: if present they must pass.
REQUIRED = (
    "Invariant numbering",
    "WASM package",
    "Rust Quality",
    "Feature matrix",
    "Public API",
    "MSRV",
    "Lowest nalgebra",
    "Downstream with calibration-rs",
    "Examples",
    "Python bindings",
    "Cross-platform Build/Test (windows",
    "Release-profile tests (ubuntu",
    "Release-profile tests (windows",
    "Lab",
)


def verdict(jobs: list[dict]) -> list[str]:
    """The reasons a finished run blocks a release."""
    blocking = [f"{j['name']}: {j['conclusion']}" for j in jobs if j["conclusion"] != "success"]
    for prefix in REQUIRED:
        if not any(job["name"].startswith(prefix) for job in jobs):
            blocking.append(f"{prefix}: not in the run")
    return blocking


def gh_json(*args: str):
    """The JSON a `gh` command prints; retried, since one failed request must not end a wait."""
    for attempt in range(5):
        done = subprocess.run(["gh", *args], capture_output=True, text=True)
        if done.returncode == 0:
            return json.loads(done.stdout)
        print(f"gh failed: {done.stderr.strip()}", flush=True)
        time.sleep(5 * 2**attempt)
    raise SystemExit("::error::GitHub did not answer; run this job again")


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

    start = time.monotonic()
    while True:
        run = newest_run(sha)
        waited = time.monotonic() - start
        if run is None:
            if waited > APPEAR_S:
                print(f"::error::{sha} has no CI run from a push to main")
                return 1
            print("waiting for the CI run to appear", flush=True)
            time.sleep(POLL_S)
            continue
        if run["status"] == "completed":
            break
        if waited > WAIT_S:
            print(f"::error::the CI run did not finish in time: {run['url']}")
            return 1
        print(f"waiting for {run['url']} ({run['status']})", flush=True)
        time.sleep(POLL_S)

    jobs = gh_json("run", "view", str(run["databaseId"]), "--json", "jobs")["jobs"]
    blocking = verdict(jobs)
    for b in blocking:
        print(f"::error::{b}")
    if blocking:
        print(f"Not publishing {sha}. Re-run the failed jobs, then this one: {run['url']}")
        return 1
    print(f"{sha} passed CI: {run['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
