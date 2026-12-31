"""The documentation check's rule on the old word for a ribbon."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_invariants", Path(__file__).with_name("check-invariants.py")
)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

OLD = "be" + "ad"  # this file is checked too
LOG = "## [Unreleased]\n### Changed\n{}\n### Migration\n{}\n## [0.5.0] – 2026-12-24\n### Changed\n{}\n"
GITHUB = "https://github.com/VitalyVorobyev/vision-metrology/blob/"


@pytest.mark.parametrize(
    "rel, text, found",
    [
        ("crates/a/src/lib.rs", f"/// A {OLD}.", 1),
        ("crates/a/src/lib.rs", f"struct Tracked{OLD.title()}; const {OLD.upper()}_Y: f32 = 1.0;", 2),
        (f"docs/{OLD}.md", "A ribbon.", 1),
        (f"docs/assets/showcase-{OLD}.png", "", 1),
        # The guide says it once, for the people who search for it.
        ("docs/ribbon.md", f"Use it for sealant {OLD}s.", 0),
        ("docs/ribbon.md", f"Use it for sealant {OLD}s.\nA {OLD}.", 1),
        # History and the table of old names stay.
        ("CHANGELOG.md", LOG.format("", OLD, OLD), 0),
        ("CHANGELOG.md", LOG.format(OLD, "", ""), 1),
        ("docs/other.md", LOG.format("", OLD, OLD), 2),
        # A release's files keep their names, and a digest is not a word.
        ("docs/a.md", f"[old]({GITHUB}v0.5.0/tests/{OLD}/basins.rs)", 0),
        ("docs/a.md", f"[now]({GITHUB}main/docs/{OLD}.md)", 1),
        ("Cargo.lock", f'checksum = "{"0" * 30}{OLD}{"1" * 30}"', 0),
        ("bun.lock", f'"sha512-{"x/+" * 20}{OLD.title()}{"y" * 20}=="', 0),
        # Too short for a digest: SHA-256 is 43 characters without its padding.
        ("docs/a.md", f"sha256-{OLD}-tracker", 1),
    ],
)
def test_the_old_word_is_refused_outside_the_allowed_places(rel, text, found):
    assert len(check.retired_word_problems(rel, text)) == found
