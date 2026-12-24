"""Stored recipes: `recipes/recipe-N.json`, each the document that is also exported.

A recipe names its model and its calibration by id and by the SHA-256 of the stored file. The
id finds them; the hash says whether what was found is what the recipe was made with.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

import vm_lab.store as store_mod
from vm_lab.recipe_schemas import FORMAT, FORMAT_VERSION, Recipe, RecipeIn, RecipeListOut, RecipeOut, UnreadableRecipeOut
from vm_lab.store import store

_FLOAT_MAX = float(np.finfo(np.float32).max)
#: How deep a document may be nested, as in the desktop app's JSON reader.
_MAX_DEPTH = 127


class NameTakenError(ValueError):
    """Another recipe has the name."""


class ReplacedError(ValueError):
    """The model or the calibration is not the one that the draft was made with."""


def _dir() -> Path:
    return store_mod.settings.recipes_dir


def _path(recipe_id: str) -> Path:
    """Its file. `KeyError` when there is none, or when the id is not one the lab gives."""
    path = _dir() / f"{recipe_id}.json"
    if not re.fullmatch(r"recipe-\d+", recipe_id) or not path.is_file():
        raise KeyError(recipe_id)
    return path


def reason(exc: ValidationError) -> str:
    """The first thing wrong with a document, with where it is."""
    first = exc.errors(include_url=False)[0]
    where = ".".join(str(part) for part in first["loc"])
    message = first["msg"].removeprefix("Value error, ")
    return f"{where}: {message}" if where else message


def refuse_unusable(value: Any, where: str = "", depth: int = 0) -> None:
    """`ValueError` for JSON that Python reads and the desktop app does not: a number beyond
    float32, which it computes in, half of a surrogate pair, or deep nesting. The last two
    could be stored or answered by neither."""
    if depth > _MAX_DEPTH:
        raise ValueError("the JSON is nested too deeply")
    if isinstance(value, dict):
        for key, inner in value.items():
            refuse_unusable(key, where)
            refuse_unusable(inner, f"{where}.{key}" if where else str(key), depth + 1)
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            refuse_unusable(inner, f"{where}.{i}", depth + 1)
    elif isinstance(value, str):
        try:
            value.encode()
        except UnicodeEncodeError:
            raise ValueError(f"{where or 'the document'}: not valid Unicode text") from None
    elif isinstance(value, (int, float)) and not abs(value) <= _FLOAT_MAX:
        raise ValueError(f"{where}: not a finite number")


def _refuse_converted(given: Any, read: Any, where: str = "") -> None:
    """Pydantic reads the text "12" and `true` as numbers. The desktop app does not."""
    if isinstance(given, dict):
        for key, inner in given.items():
            _refuse_converted(inner, read[key], f"{where}.{key}" if where else str(key))
    elif isinstance(given, list):
        for i, inner in enumerate(given):
            _refuse_converted(inner, read[i], f"{where}.{i}")
    elif type(given) is not type(read) and not (type(given) is int and type(read) is float):
        # A gap without its settings is stored with the defaults.
        if given is not None:
            raise ValueError(f"{where}: {json.dumps(given)} has the wrong type")


def parse(text: str | bytes) -> Recipe:
    """A recipe document, or `ValueError` with what is wrong. The version is looked at first:
    the fields of another version say nothing."""
    try:
        doc = json.loads(text)
    except RecursionError:
        raise ValueError("the JSON is nested too deeply") from None
    except ValueError as exc:
        raise ValueError(f"not valid JSON: {exc}") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ValueError(f'not a recipe: its format is not "{FORMAT}"')
    version = doc.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise ValueError(f"recipe format {json.dumps(version)} is not known; this lab reads format {FORMAT_VERSION}")
    refuse_unusable(doc)
    try:
        recipe = Recipe.model_validate(doc)
    except ValidationError as exc:
        raise ValueError(reason(exc)) from None
    _refuse_converted(doc, recipe.model_dump(mode="json"))
    return recipe


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reference_problem(kind: str, ref: Any, registry: dict[str, Any]) -> str | None:
    record = registry.get(ref.id)
    if record is None:
        return f"{kind} {ref.id} is missing"
    try:
        same = _sha256(record.path) == ref.sha256
    except OSError as exc:
        return f"{kind} {ref.id} cannot be read: {exc.strerror}"
    return None if same else f"{kind} {ref.id} is not the one the recipe was made with"


def problems(recipe: Recipe) -> list[str]:
    """Why the recipe cannot be run with what the lab holds now."""
    found = [_reference_problem("model", recipe.model, store.models)]
    cal = recipe.calibration
    if cal is not None:
        found.append(_reference_problem("calibration", cal, store.calibrations))
        if found[-1] is None:
            found.append(_camera_problem(cal.id, cal.camera_index))
    return [problem for problem in found if problem is not None]


def _camera_problem(calibration_id: str, index: int) -> str | None:
    try:
        cameras = store.get_calibration(calibration_id)
        if index >= len(cameras):
            return f"calibration {calibration_id} has no camera {index}"
        store_mod.usable_camera(cameras, index)
    except ValueError as exc:
        return str(exc)
    return None


def _link(recipe: Recipe) -> None:
    """Point an imported recipe at the models and calibrations here that it was made with:
    they may have other ids. What is not found is left for `problems` to name."""
    for ref, registry in ((recipe.model, store.models), (recipe.calibration, store.calibrations)):
        if ref is None or ref.sha256 is None:
            continue
        ids = sorted(registry, key=lambda key: (key != ref.id, len(key), key))
        for candidate in ids:
            try:
                if _sha256(registry[candidate].path) == ref.sha256:
                    ref.id = candidate
                    break
            except OSError:
                continue


def _out(recipe_id: str, recipe: Recipe) -> RecipeOut:
    return RecipeOut(id=recipe_id, recipe=recipe, problems=problems(recipe))


def _all() -> dict[str, Recipe | str]:
    """Every stored recipe, or why it cannot be read, in the order they were made."""
    out: dict[str, Recipe | str] = {}
    paths = [p for p in _dir().glob("recipe-*.json") if re.fullmatch(r"recipe-\d+", p.stem)]
    for path in sorted(paths, key=lambda p: int(p.stem.removeprefix("recipe-"))):
        try:
            out[path.stem] = parse(path.read_bytes())
        except (OSError, ValueError) as exc:
            out[path.stem] = str(exc)
    return out


def list_recipes() -> RecipeListOut:
    stored = _all()
    return RecipeListOut(
        recipes=[_out(i, r) for i, r in stored.items() if isinstance(r, Recipe)],
        unreadable=[UnreadableRecipeOut(id=i, reason=r) for i, r in stored.items() if isinstance(r, str)],
    )


def get(recipe_id: str) -> Recipe:
    """`KeyError` for no such recipe, `ValueError` for one that cannot be read."""
    return parse(_path(recipe_id).read_bytes())


def _names(but: str | None = None) -> set[str]:
    return {r.name for i, r in _all().items() if isinstance(r, Recipe) and i != but}


def _free_name(wanted: str) -> str:
    taken, name, n = _names(), wanted, 2
    while name in taken:
        name = f"{wanted[: 100 - len(f' {n}')]} {n}"
        n += 1
    return name


def _claim_name(name: str, but: str | None = None) -> None:
    if name in _names(but):
        raise NameTakenError(f"another recipe is called {name}")


def _write(recipe_id: str, recipe: Recipe) -> RecipeOut:
    """Replace the file as a whole, so that a crash leaves the old one or the new one."""
    path = _dir() / f"{recipe_id}.json"
    part = path.with_suffix(".part")
    part.write_text(json.dumps(recipe.model_dump(mode="json"), indent=2) + "\n")
    os.replace(part, path)
    return _out(recipe_id, recipe)


def _add(recipe: Recipe) -> RecipeOut:
    # Counts the deleted ones too, by the file that `delete` leaves.
    number = store_mod._highest_id(_dir(), "recipe") + 1
    recipe_id, _ = store_mod._claim(_dir(), "recipe", number, (".json",))
    return _write(recipe_id, recipe)


def _stamped(draft: RecipeIn, version: int) -> Recipe:
    """The draft as a document, with the hashes of the model and the calibration it names.
    One that has a hash was chosen before, and must still be the same: what the user sees of
    the recipe was made with it. `KeyError` when one of them does not exist."""
    doc = draft.model_dump()
    refuse_unusable(doc)
    for kind, registry in (("model", store.models), ("calibration", store.calibrations)):
        ref = doc[kind]
        if ref is None:
            continue
        if ref["id"] not in registry:
            raise KeyError(f"{kind}: {ref['id']}")
        present = _sha256(registry[ref["id"]].path)
        if ref["sha256"] not in (None, present):
            raise ReplacedError(f"{kind} {ref['id']} is not the one the recipe was made with: choose it again")
        ref["sha256"] = present
    return Recipe(**doc, version=version)


def create(draft: RecipeIn) -> RecipeOut:
    _claim_name(draft.name)
    return _add(_stamped(draft, 1))


def update(recipe_id: str, draft: RecipeIn) -> RecipeOut:
    old = get(recipe_id)
    _claim_name(draft.name, but=recipe_id)
    new = _stamped(draft, old.version)
    if new.model_dump() == old.model_dump():
        return _out(recipe_id, old)
    return _write(recipe_id, new.model_copy(update={"version": old.version + 1}))


def rename(recipe_id: str, name: str) -> RecipeOut:
    old = get(recipe_id)
    _claim_name(name, but=recipe_id)
    return _write(recipe_id, old.model_copy(update={"name": name}))


def duplicate(recipe_id: str) -> RecipeOut:
    old = get(recipe_id)
    name = _free_name(f"{old.name[:95]} copy")
    return _add(old.model_copy(update={"name": name, "version": 1}))


def import_text(text: str) -> RecipeOut:
    recipe = parse(text)
    _link(recipe)
    recipe.name = _free_name(recipe.name)
    return _add(recipe)


def delete(recipe_id: str) -> None:
    """Also one that cannot be read. An empty file keeps its number, so that no other recipe
    gets the id while a run or a page still names this one."""
    path = _path(recipe_id)
    path.with_suffix(".deleted").touch()
    path.unlink()
