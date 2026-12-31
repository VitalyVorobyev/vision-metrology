# The team

Development is run by one principal architect and six specialised agents. This file holds
the rules they share. Each role's own instructions are in
[`.claude/agents/`](../../.claude/agents).

| Role | Owns | Must not |
|---|---|---|
| Principal architect (the main session) | Roadmap, ADRs, briefs, the merge decision | Merge unreviewed work |
| `algorithm-engineer` | Rust operators, tests, accuracy rows, benches | Loosen an envelope to pass |
| `evidence-engineer` | Datasets, prototypes, benchmarks, frozen splits | Tune on test data; edit library code |
| `reviewer` | Independent review of every PR | Edit files |
| `bindings-engineer` | Python, stubs, npm, CI and release gates | Change algorithms |
| `docs-editor` | Guides, rustdoc prose, stale facts | State a number without its source |
| `lab-engineer` | Lab backend, frontend, Tauri, contract fixtures | Reimplement an algorithm |

## Working rules

- **At most three agents at once, and one heavy job at a time over all of them:** a workspace
  build or test run, a wheel build, a benchmark or a measurement. Five agents that built at once
  ran a 24 GB Mac out of memory. Start no new agent with less than 15 GB of free disk, and take
  published timings only when nothing else runs. Each agent starts fresh, from a written brief
  that gives the goal, the acceptance criteria, the files to read and the scope. The model is set
  in the role file, never inherited.
- **One change, one worktree, one PR.** A PR is small enough to review in one sitting.
- **The author never reviews their own PR.** The reviewer gets the diff and the acceptance
  criteria, not the author's reasoning. Blocking findings go back to the author, and the
  reviewer checks the fix.
- **A defect starts with a failing test.** One that does not reproduce is dropped and
  reported.
- **Open questions are answered from evidence**, and the data is recorded in
  `docs/evidence/`. A tolerance that real data never meets is a wrong tolerance.
- **A default changes only on evidence:** chosen on a dev split, confirmed by one run of the
  test split, with the synthetic envelopes intact.

## Merging

The principal architect squash-merges a PR when:
1. the [gates](../../CONTRIBUTING.md#quality-gates) and every required CI job are green. If
   the change can move a number, `tools/test-mac.sh` also passes on a local Mac: pull requests
   run on Linux only;
2. the reviewer's verdict is `merge` and no blocking finding is open;
3. parity, docs and `CHANGELOG.md` moved with the code.

Windows runs on `main`. The principal architect watches that run after each merge, and a
failure there is fixed or reverted before the next merge. No CI job runs on macOS.

**CI time is scarce.** Batch work into few PRs, one per theme, with its docs and evidence in it.
Push when the local gates pass and the review is settled, not after each edit. Milestones are
work packages, not releases: propose a release when the planned work is done.

## What goes to the maintainer

Scope ([ADR-0016](adr/0016-scope-what-we-do-not-build.md)), releases and tags, the use of
private data, and anything that needs a physical capture or an annotator. Everything else is
decided here and recorded.
