# Contributing

Development workflow for the `vision-metrology` workspace. User documentation is in
[README.md](README.md), the crate READMEs and [`docs/`](docs). Design context for
contributors is in [`docs/dev/`](docs/dev):
- [system design](docs/dev/system-design.md): layering, invariants, the ADR index;
- [roadmap](docs/dev/roadmap.md);
- [backlog](docs/dev/backlog.md).

## Quality gates

From a checkout without Git LFS objects, first run
`git lfs pull --include="docs/assets/sources/*.png"` to fetch the offline fixtures.

Run from the workspace root before every commit:

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
python3 tools/check-invariants.py
```

CI runs these and more:

| Job | What it runs |
|---|---|
| Rust quality | fmt, clippy, test, doc |
| Feature matrix | `cargo hack clippy` over each `vision-metrology` feature and the `vm-primitives` feature powerset |
| MSRV | `cargo check --workspace --all-targets --all-features` on the `rust-version` toolchain of the root `Cargo.toml` |
| Lowest nalgebra | clippy after `cargo update -p nalgebra --precise 0.34.0`, the bottom of the supported range; test and doc on pushes to `main` only |
| Downstream with calibration-rs | `tools/downstream-smoke/check.sh`: a standalone crate on `vision-metrology` and `vision-calibration-core` must resolve to one nalgebra and run |
| Public API | `tools/check-semver.sh`: `cargo semver-checks` of `vm-primitives` and `vision-metrology` against their last release on crates.io. A breaking change fails, unless `CHANGELOG.md` has a "### Migration" section under `[Unreleased]` |
| Invariant numbering | `python3 tools/check-invariants.py` |
| Examples | the self-asserting examples listed in `ci.yml` |
| Python bindings | `pip install crates/vm-python`, then the tests of the bindings, the type stubs against the extension (`mypy.stubtest`), `mypy` over the examples, the Python examples, the evaluation tools, the release gate and the lab backend |
| Cross-platform | build and test on Windows, on pushes to `main` only |
| WASM package | `crates/vm-wasm` tests, the schema check, the `wasm-pack` build, `tools/check-npm-pack.sh` and `node tools/smoke-npm.mjs` |
| Release-profile tests | `cargo test --release --workspace --all-features` on Linux, without link-time optimisation on a PR; on Windows on pushes to `main` only |
| Book | the mdBook build, its figures and formulas, and the site's landing page |
| Playbook | the browser playground's WASM crate and web bundle |
| Lab | frontend typecheck, lint, test and build; desktop crate fmt, clippy and test, which includes the contract replay |

**macOS** is tested on a developer's Mac, because GitHub's macOS machines are often unavailable.
`tools/test-mac.sh` runs the workspace tests in the test and release profiles. Run it before a
release, and before merging a change that can move a number.

**Documentation only.** A PR or a push to `main` that changes nothing but `docs/dev/`, `.claude/`,
`AGENTS.md`, `CLAUDE.md` and this file runs only the invariant check and the book
(`tools/changed-code.sh`). On `main` the run before must have passed, or everything runs.

**`main` is protected.** A GitHub ruleset takes changes through a pull request only, squashed, with no
exception for anybody. It requires the jobs above that report under one name on every pull request. The
release-profile tests change their name when they are skipped, so the ruleset cannot require them: look at them
before merging. Whoever renames a required job also renames it in the ruleset, or no pull request can merge.

The lab's test commands are in
[`lab/ARCHITECTURE.md`](lab/ARCHITECTURE.md#tests), and its run instructions in [`lab/README.md`](lab/README.md#run-it).

The other workflows:
- `audit.yml` runs weekly and on demand (`gh workflow run audit.yml --ref <branch>`):
  - `cargo audit` over every committed lock file, and `cargo deny check` over the
    workspace, with no ignores. A licence missing from `deny.toml`'s allow-list is a
    deliberate review, not a config fix.
  - Miri over the modules with `unsafe` code. New `unsafe` code needs a test in one of the
    modules the job runs, or the job needs the new module.
  - The Rust tests with the workspace's crates not optimised. Every other run optimises them.
  - `tools/fuzz.sh`: the targets in `fuzz/` load shape models, surface references and calibration
    documents, for two minutes each.
- `bench.yml` runs on demand and writes a criterion table to the job summary. Shared
  runners make its numbers indicative only.
- `python-wheels.yml` runs on every push to `main` that is not documentation only, and on PRs
  that touch the bindings, a manifest or the README: it builds the abi3 wheels for
  Linux x86_64 and aarch64, macOS (universal2, cross-built on Linux) and Windows, and the
  sdist. It installs each wheel except the macOS one into a clean venv on its own platform,
  under Python 3.10 and 3.13, and runs
  `crates/vm-python/tests/test_readme_quickstart.py`, which executes the documentation's
  self-contained Python snippets as written. No job waits for a GitHub macOS machine, so
  test that wheel on a Mac: download the `wheels-macos-universal2` artifact, install it into
  a clean venv and run the same file. Only a published release, or a manual run with an
  existing tag (`gh workflow run python-wheels.yml -f tag=vX.Y.Z`), uploads to PyPI, over a
  trusted publisher.
- `release-crates.yml` runs on every PR and push to `main`: `cargo package` for
  `vm-primitives` and `vision-metrology` together, which builds each from its packaged
  sources, and `cargo publish --dry-run -p vm-primitives`. A version tag publishes both to
  crates.io over trusted publishing.
- `release-npm.yml` runs on a version tag and publishes `@vitavision/vision-metrology`
  to npm over a trusted publisher (environment `npm`); a pre-release version goes to the
  `next` dist-tag. The first version of the package is published by hand.
- `publish-docs.yml` publishes the rustdoc to GitHub Pages on every push to `main`.
- `ci.yml` runs the `sequence_bench`, `registration_eval`, `decimation_eval`, `surface_eval` and
  `repeatability` Python tests on synthetic data.

## Releasing

1. Cut `[Unreleased]` in `CHANGELOG.md` as the new version, and bump the workspace version in
   the root `Cargo.toml`. `pyproject.toml` takes it from there. The path dependencies between
   the crates, `playbook/wasm`, the lab (`package.json`, `tauri.conf.json`, its `Cargo.toml`)
   and four `Cargo.lock` files repeat it. So do, as `major.minor`, the dependency lines in
   `crates/vision-metrology/README.md` (two), `book/src/quickstart.md` and
   `crates/doc-snippets/Cargo.toml`.
2. Merge that change to `main`, and start the audit on it: `gh workflow run audit.yml --ref main`.
   It must pass before the tag; nothing checks that.
3. On a Mac, run `tools/test-mac.sh` on that commit and test its macOS wheel (above), then push the tag `vX.Y.Z`. The tag
   publishes both crates and the npm package over OIDC trusted publishing (crates.io workflow `release-crates.yml`, environment `crates-io`;
   npm workflow `release-npm.yml`, environment `npm`). A published GitHub release for the
   tag publishes the wheels (`python-wheels.yml`, environment `pypi`). Nothing is stored
   as a token.

Every publish job waits for `tools/check-ci-green.py`: the tagged commit's CI run on `main`
must have passed, job by job. A run that a later push cancelled blocks the release until it is
re-run. A commit that skipped jobs, because it changed documentation only, cannot be released:
tag the release commit. It does not cover macOS.

**MSRV.** It is `rust-version` in the root `Cargo.toml`, explained in
[ADR-0002](docs/dev/adr/0002-dependency-and-toolchain-policy.md). Clippy's
`incompatible_msrv` lint catches `std` items newer than the floor. `rust-toolchain.toml`
pins day-to-day work to stable, and the MSRV job overrides it.

**What a crate ships.** Each library crate's `include` list in its `Cargo.toml` is the
allow-list for crates.io: sources, README, licence texts, benches and, for
`vision-metrology`, the integration tests with fixtures under 64 KiB. The examples stay in
the repository. Check a change with `cargo package -p vm-primitives -p vision-metrology --list`.

**nalgebra.** The workspace accepts `>=0.34, <0.36` (ADR-0002), and `Cargo.lock` stays on
the newest version. Code must compile against both ends: use only nalgebra API that 0.34
has, and run the lowest-nalgebra job's `cargo update` locally when unsure. Do not commit
that lock change.

## Python bindings

```bash
cd crates/vm-python
python -m venv .venv && . .venv/bin/activate
pip install maturin pytest numpy
maturin develop --release
pytest tests/
```

- **Names.** The Rust lib target is named `vm_python`, not `vision_metrology`, so it
  cannot collide with the `vision-metrology` crate's lib target. The importable name
  `vision_metrology` comes from the `#[pymodule]` function and from `module-name` in
  `pyproject.toml`. The crate sets `doctest = false`, because its examples are Python.
- **Stubs.** `python/vision_metrology/__init__.pyi` is maintained by hand. Update it in the
  same change as the binding. CI compares it with the extension:
  `python -m mypy.stubtest vision_metrology --ignore-disjoint-bases --allowlist
  crates/vm-python/stubtest-allowlist.txt`. A constructor is `__new__`, and a class is
  `@final`.
- **Parity** is [invariant 15](docs/dev/system-design.md#invariants).
- **Version.** `pyproject.toml` declares `dynamic = ["version"]`, so the wheel takes the
  workspace version from `Cargo.toml`.
- **Documentation snippets run.** `tests/test_readme_quickstart.py` executes every Python
  block that starts with an `import` in the top-level and the bindings README, the book and
  the guides in `docs/`, and a `print(...)  # 1.0 2.0` line must print those numbers.
  Fragments with placeholder names start with something else.

## WASM package

`crates/vm-wasm` is the source of `@vitavision/vision-metrology`. Its config documents
mirror the library configs field by field, so a new library field fails to compile there
until it is exposed or passed through. After changing one, regenerate the committed
schemas with `cargo xtask emit-schemas`.

```bash
wasm-pack build crates/vm-wasm --target web --release
tools/bundle-npm.sh        # name, README, licences, schemas
tools/check-npm-pack.sh
node tools/smoke-npm.mjs
```

## Tests

- **Placement.** Unit tests are inline (`#[cfg(test)] mod tests`). Integration tests live
  in `crates/*/tests/`, including the accuracy suite (`tests/accuracy.rs`) and the
  cross-algorithm checks.
- **One behaviour, one test.** Look for a test to sharpen before you add one. Settings that are
  refused, and cases that differ only in numbers, are rows of one table. A test must fail when
  the behaviour is wrong: try it, by breaking the code. Python tests hold what the binding adds
  (names, units, types, errors, threads), and lab tests what the lab adds; Rust holds the
  algorithm. Do not test a derive, a getter or a test helper that is easy to read.
- **Fixtures are deterministic synthetic images with known geometry**, anti-aliased when
  subpixel accuracy is asserted. There is no unseeded RNG.
- **Assertions state the expected geometry and the tolerance:**

  ```rust
  assert!(err < 0.01, "sub-pixel residual expected, got err={err}");
  ```

- **The accuracy suite pins envelopes** at about 1.5× the measured worst case. A new
  operator adds a row, and its numbers go into
  [`docs/performance.md`](docs/performance.md).
- **The invariance tables** (`crates/*/tests/invariance/`) say how each operator answers a
  shifted, scaled, turned, brighter or damaged input, and a new operator adds its row.
- **The CaliperBench golden fixture** (`tests/fixtures/caliperbench_golden.json`) holds
  what CaliperBench's own baselines return on small inline images, and
  `tests/caliperbench_protocol.rs` checks `examples/caliperbench_run.rs` against it. It is
  generated, not edited. Regenerate it when CaliperBench's baselines change, with
  CaliperBench's environment:

  ```bash
  uv run --directory /path/to/caliperbench python "$PWD/tools/gen_caliperbench_golden.py"
  ```

  The script refuses a case whose outcome hangs on a near-tie, because `f32` and
  `float64` could decide it differently.
- **Doctests are API smoke tests.** The two crate READMEs are the crate-level rustdoc
  (`#![doc = include_str!("../README.md")]`), so their examples compile and run. The
  unpublished crate `crates/doc-snippets` does the same for the Rust snippets of the root
  README, the book and the guides in `docs/`; add a new page to its list.
- **Public datasets** (DamSegment, HRF, HPatches, Commons parts) are fetched and verified by
  [`tools/datasets`](tools/datasets/README.md) into the git-ignored `data/`. The ribbon and
  registration evaluations and the reduced photographs need them; the unit and accuracy tests do not.
- **Evidence tiers.** Every operator reports the tiers that apply to it. *Synthetic*: exact
  ground truth, in CI, deterministic. *Public real*: a registered dataset with a frozen
  split, reported with bootstrap intervals. *Private*: application sequences under opaque
  labels, aggregates only. Tracked files never name private data beyond those labels.
- **Review by a person.** [`tools/review`](tools/review/README.md) shows results on real images
  and keeps the remarks. A remark becomes a failing test before the fix.
- **Private datasets** are not distributed, and no test needs one:
  - the can-end frames, which the examples `inspect_canend`, `pose_audit` and `pose_truth` read;
  - the glue-rig sequence in `data/glue-rig`, which the example `align_crops` reads.

## Benchmarks

Criterion, `harness = false`, one `[[bench]]` per file. IDs follow `operation_size`, and
the representative image size is 1280×1024.

```bash
cargo bench -p vm-primitives --bench downsample   # also: edge1d, edge2d, morph
cargo bench -p vision-metrology --bench match_shape
# also: build_graph, curve, detect_shape, extract, segment, boundaries, measure, ribbon, measure_numeric, warp, corr,
# and five_megapixels: one case at 2448x2048 for each operator that reads the whole image
cargo bench -p vm-primitives --bench downsample -- downsample2x2_to_f32_u8_1280x1024
```

The experimental similarity benches in `corr` need `--features corr-experimental`.

Add a benchmark when you add or change a hot path, and put before/after numbers in the PR
description. Published numbers live in [`docs/performance.md`](docs/performance.md);
update it when a change moves them. Numbers from shared CI runners compare ratios within one
run, never absolute times across runs.

## Documentation

- **Audience decides location.**
  - User-facing: `README.md`, crate READMEs, rustdoc (`//!`, `///`), `docs/*.md`,
    `book/`, `CHANGELOG.md`, `lab/README.md`.
  - Contributor-facing: this file, `AGENTS.md`, `CLAUDE.md`, `docs/dev/`,
    `lab/ARCHITECTURE.md`, `lab/contract/README.md`, `.claude/skills/`, plain `//`
    comments, and test-file headers.

  User-facing text never links into `docs/dev/` and never mentions plan labels, PR numbers
  or history. Invariant citations go in `//` comments.
- **State what is true now.** History belongs in `CHANGELOG.md` and nowhere else.
- **Say it once.** Each fact has one home, and other places link to it:
  - module tables: the crate READMEs;
  - invariants: `docs/dev/system-design.md`;
  - numbers: headline in `docs/performance.md`, full tables in `docs/evidence/`.
- **Decisions are ADRs**, written to the rules in system design's
  [Decisions](docs/dev/system-design.md#decisions) section.
- **Finished roadmap items leave `docs/dev/roadmap.md`** for `CHANGELOG.md` `[Unreleased]`.
- **Invariant numbering** is append-only
  ([system design](docs/dev/system-design.md#invariants)). `tools/check-invariants.py`
  checks that every citation resolves, and rejects plan labels outside the roadmap and the
  changelog, links into `docs/dev/` from user-facing files, and one external project name.
  It also enforces the size cap of invariant 14 against the list in `backlog.md`.
  It refuses the old word for a ribbon; an external name that holds it goes into the script's
  `RETIRED_WORD_NAMES`.
- **Private datasets only test the workspace.** Their adapters live in the git-ignored
  `tools/private/` and write a neutral manifest that the tracked tools read
  (`tools/registration_eval/README.md`). Tracked files report private runs only under
  opaque labels and as aggregates. `tools/check-invariants.py` fails if anything under
  `tools/private/` is tracked, and, when the local, git-ignored
  `tools/private/forbidden-terms.txt` exists, if a tracked file contains one of its terms
  (one per line). CI has no such list and skips that check.
- **Public datasets go through the registry**, [`tools/datasets/`](tools/datasets/README.md),
  before anything is evaluated on them: the licence as stated at the source, a fetch with
  checksums into the git-ignored `data/`, and a dev/test split of IDs committed before the
  first run, with settings frozen on dev. Its README holds the intake checklist.
  `tools/check-invariants.py` fails when one of them names a dataset that the
  registry lacks or has not marked `verified`.

### Illustrations

`docs/assets/showcase-*.png`, `pyramid-levels.png` and `chart-*.svg` are generated from the open-licensed
photographs in `docs/assets/sources/`, from drawn scenes and from tables in `docs/evidence/`:

```bash
cargo run --release -p vision-metrology --example gen_showcase --all-features
```

Re-run it and commit the results when a change alters what a figure shows. A behaviour change fails the
run instead of quietly changing a picture:

- **A figure from a real photo asserts a number against truth that does not come from the library**, such as labels read from the
  photo before looking at the result, and its caption states that number. Otherwise the caption says "Illustration".
- **A drawn or simulated figure says so in its caption**, with the error that the generator asserts.
- **`claim` in `gen_showcase/claim.rs` holds the assertion.** Give it results that are wrong on purpose. The run stops when one passes.
- **No caption says more than its assertion.** Look at the figure at full size before you commit it.
- **A caption says to how many pixels the figure is checked** where the truth is too coarse for its number.

Figures share one size and colour code and carry no text; see
`gen_showcase/draw.rs`. Charts hold their own text; see `gen_showcase/charts.rs`.

Timings are machine-dependent and live only in `docs/assets/showcase-benchmarks.json`. A run keeps those that are there.
Pass `-- --time` on an idle machine to measure them again, with the date and the commit. Then copy the new times to the rows
"On photographs" of the performance guide. `tools/build-site.py` stops when they differ.
Follow the [offline fixture rules](tools/datasets/README.md#offline-examples).
Run `cargo test --release -p vision-metrology --test real_images` for the
annotated PCB checks and `cargo bench -p vision-metrology --bench real_pcb`
for isolated stage timings. This prints the threshold sweep:

```bash
cargo test --release -p vision-metrology --all-features --test real_images -- --include-ignored --nocapture
```

Build the user book locally and check all figures and KaTeX expressions with:

```bash
./tools/build-book.sh
```

`docs/assets/birdseye-mosaic.png` comes from a real two-camera calibration, which is not
distributed:

```bash
WRITE_ASSETS=1 cargo run --release -p vision-metrology --example birdseye_mosaic -- \
  --data-dir <dataset>
```

It estimates the target plane from the two frames and refuses to write the asset unless
the rectified views agree (overlap ZNCC at least 0.75).

## Commits and pull requests

- Write descriptive commit messages, and adjust tests in the same commit as a behaviour
  change.
- Docs move with the code: [invariant 16](docs/dev/system-design.md#invariants).
- User-visible changes get a line in `CHANGELOG.md` under `[Unreleased]`.
