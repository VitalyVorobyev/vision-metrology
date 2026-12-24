"""The user documentation's Python snippets, run as written, plus an import check of the
installed package.

The snippets are read from the READMEs, the book and the user guides at run time rather than
copied here, so this test cannot drift from them. A snippet runs when it is self-contained, that is, when it
starts with an `import`; the others show fragments with placeholder names. A `print`
whose line ends in a comment of numbers (`print(a, b)  # 19.5 40.5`) must print those
numbers.

It needs only numpy and the installed wheel, so the wheel smoke job runs it as a plain
script in a clean virtual environment:

    python crates/vm-python/tests/test_readme_quickstart.py

pytest collects the same checks in the bindings job.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import io
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PAGES = [
    REPO / "README.md",
    REPO / "crates" / "vm-python" / "README.md",
    *sorted((REPO / "book" / "src").rglob("*.md")),
    *sorted((REPO / "docs").glob("*.md")),
]

_BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
_EXPECTED = re.compile(r"^\s*print\(.*\)\s*#\s*(-?[\d.]+(?:\s+-?[\d.]+)*)\s*$")


def snippets() -> list[tuple[str, str]]:
    """Every self-contained ```python block in the documentation, labelled `file:line`."""
    out = []
    for path in PAGES:
        text = path.read_text(encoding="utf-8")
        for m in _BLOCK.finditer(text):
            code = m.group(1)
            if code.lstrip().startswith(("import ", "from ")):
                line = text.count("\n", 0, m.start()) + 2
                out.append((f"{path.relative_to(REPO)}:{line}", code))
    return out


def run_snippet(label: str, code: str) -> None:
    buf = io.StringIO()
    # Where cargo runs the Rust snippets, so that both name a file the same way.
    before = os.getcwd()
    os.chdir(REPO / "crates" / "doc-snippets")
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, label, "exec"), {"__name__": "__readme__"})
    finally:
        os.chdir(before)
    printed = buf.getvalue().splitlines()
    prints = [ln for ln in code.splitlines() if ln.lstrip().startswith("print(")]
    expected = [(i, _EXPECTED.match(ln)) for i, ln in enumerate(prints)]
    if not any(m for _, m in expected):
        return
    assert len(printed) == len(prints), f"{label}: {len(printed)} lines for {len(prints)} prints"
    for i, m in expected:
        if m is None:
            continue
        want = [float(v) for v in m.group(1).split()]
        got = [float(v) for v in printed[i].split()]
        assert len(got) == len(want) and all(
            math.isclose(g, w, abs_tol=1e-4) for g, w in zip(got, want)
        ), f"{label}: printed {printed[i]!r}, the page says {m.group(1)!r}"


def test_documentation_snippets_run() -> None:
    found = snippets()
    # A page with Python on it has at least one snippet that runs.
    covered = {label.rsplit(":", 1)[0] for label, _ in found}
    with_python = {
        str(p.relative_to(REPO)) for p in PAGES if _BLOCK.search(p.read_text(encoding="utf-8"))
    }
    assert covered == with_python
    for label, code in found:
        run_snippet(label, code)


def test_book_python_api_map() -> None:
    import vision_metrology as vm

    path = REPO / "book" / "src" / "reference" / "api-map.md"
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = line.split("|")
        if len(cells) == 6 and line.startswith("| "):
            names.extend(re.findall(r"`([\w.]+)`", cells[4]))
    assert names, "missing Python API table"
    for name in names:
        obj = vm
        for part in name.split("."):
            assert hasattr(obj, part), f"book lists missing Python API {name}"
            obj = getattr(obj, part)


def test_installed_package() -> None:
    import vision_metrology as vm
    from vision_metrology import experimental

    pkg = Path(vm.__file__).resolve().parent
    assert (pkg / "py.typed").is_file(), "the wheel must ship py.typed"
    assert (pkg / "__init__.pyi").is_file(), "the wheel must ship the stubs"
    assert hasattr(experimental, "SimilarityEstimator")

    # The wheel's version comes from Cargo.toml (`dynamic = ["version"]`).
    cargo = (REPO / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^\[workspace\.package\][^\[]*?^version\s*=\s*"([^"]+)"', cargo, re.M | re.S)
    assert m, "no [workspace.package] version in Cargo.toml"
    assert importlib.metadata.version("vision-metrology") == m.group(1)


if __name__ == "__main__":
    import vision_metrology

    print(f"vision_metrology from {Path(vision_metrology.__file__).parent}")
    test_installed_package()
    test_documentation_snippets_run()
    print("ok: " + ", ".join(label for label, _ in snippets()))
    sys.exit(0)
