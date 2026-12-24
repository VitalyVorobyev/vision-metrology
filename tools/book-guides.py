#!/usr/bin/env python3
"""mdBook preprocessor: put the user guides of `docs/` into the book.

The chapters in `book/src/guides/` are empty files named after the guides. Each gets the text of
its guide here, so a guide is written once and GitHub shows it too. A link to another guide or to
its image stays inside the book; one to any other file of the repository goes to GitHub.
"""

import json
import posixpath
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GITHUB = "https://github.com/VitalyVorobyev/vision-metrology/blob/main/"
# `](target)` of a link or an image, and `[name]: target` of a reference.
LINK = re.compile(r"(\]\()([^)\s]+)|^(\[[^\]\n]+\]: )(\S+)$", re.MULTILINE)


def in_book(target: str) -> str:
    """The address, as seen from `book/src/guides/`, of what a guide links to."""
    if target.startswith(("#", "http://", "https://")):
        return target
    path, hash_, anchor = target.partition("#")
    path = posixpath.normpath(posixpath.join("docs", path))
    if not (REPO / path).exists():
        raise SystemExit(f"a guide links to {path}, which does not exist")
    folder, name = posixpath.split(path)
    if folder == "docs" and (REPO / "book/src/guides" / name).exists():
        return name + hash_ + anchor
    if folder == "docs/assets":
        return "../assets/" + name
    return GITHUB + path + hash_ + anchor


def relink(link: re.Match) -> str:
    return (link[1] or link[3]) + in_book(link[2] or link[4])


def fill(items: list) -> None:
    for item in items:
        chapter = item.get("Chapter") if isinstance(item, dict) else None
        if chapter is None:
            continue
        if (chapter["path"] or "").startswith("guides/"):
            guide = "docs/" + posixpath.basename(chapter["path"])
            text = (REPO / guide).read_text(encoding="utf-8")
            # Not inside code blocks, where `](` is code.
            parts = re.split(r"(^ *```.*?^ *```$)", text, flags=re.MULTILINE | re.DOTALL)
            parts[::2] = [LINK.sub(relink, p) for p in parts[::2]]
            chapter["content"] = "".join(parts)
            chapter["source_path"] = "../../" + guide  # for the edit button
        fill(chapter["sub_items"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["supports"]:
        sys.exit(0)
    _context, book = json.load(sys.stdin)
    fill(book["sections"])
    json.dump(book, sys.stdout)
