"""`/api/recipes`: stored inspection recipes, and running one over frames."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException, Request

from vm_lab import recipes
from vm_lab.inspection import inspect_frame
from vm_lab.recipe_schemas import (
    RecipeImportRequest,
    RecipeIn,
    RecipeListOut,
    RecipeOut,
    RecipeRenameRequest,
    RecipeRunRequest,
    RecipeRunResponse,
)


async def _usable_body(request: Request) -> None:
    """Refuse what no answer could repeat, before the validation quotes it in one."""
    if await request.body():
        try:
            recipes.refuse_unusable(await request.json())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


router = APIRouter(prefix="/api/recipes", tags=["recipes"], dependencies=[Depends(_usable_body)])


@contextmanager
def _answers(recipe_id: str = "") -> Iterator[None]:
    """What the store raises, as the HTTP answer that says it."""
    try:
        yield
    except (recipes.NameTakenError, recipes.ReplacedError) as exc:
        raise HTTPException(409, str(exc)) from None
    except KeyError as exc:
        missing = str(exc.args[0])
        what = f"recipe: {recipe_id}" if missing == recipe_id else missing
        raise HTTPException(404, f"no such {what}") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("", response_model=RecipeListOut)
async def list_recipes() -> RecipeListOut:
    return recipes.list_recipes()


@router.post("", response_model=RecipeOut)
async def create_recipe(req: RecipeIn) -> RecipeOut:
    with _answers():
        return recipes.create(req)


@router.post("/import", response_model=RecipeOut)
async def import_recipe(req: RecipeImportRequest) -> RecipeOut:
    with _answers():
        return recipes.import_text(req.text)


@router.put("/{recipe_id}", response_model=RecipeOut)
async def update_recipe(recipe_id: str, req: RecipeIn) -> RecipeOut:
    with _answers(recipe_id):
        return recipes.update(recipe_id, req)


@router.post("/{recipe_id}/rename", response_model=RecipeOut)
async def rename_recipe(recipe_id: str, req: RecipeRenameRequest) -> RecipeOut:
    with _answers(recipe_id):
        return recipes.rename(recipe_id, req.name)


@router.post("/{recipe_id}/duplicate", response_model=RecipeOut)
async def duplicate_recipe(recipe_id: str) -> RecipeOut:
    with _answers(recipe_id):
        return recipes.duplicate(recipe_id)


@router.delete("/{recipe_id}")
async def delete_recipe(recipe_id: str) -> dict[str, str]:
    with _answers(recipe_id):
        recipes.delete(recipe_id)
    return {"deleted": recipe_id}


@router.post("/{recipe_id}/run", response_model=RecipeRunResponse)
async def run_recipe(recipe_id: str, req: RecipeRunRequest) -> RecipeRunResponse:
    with _answers(recipe_id):
        recipe = recipes.get(recipe_id)
    if req.version is not None and req.version != recipe.version:
        raise HTTPException(409, f"the recipe is now version {recipe.version}, not {req.version}: start the run again")
    problems = recipes.problems(recipe)
    if problems:
        raise HTTPException(409, "the recipe cannot be run: " + "; ".join(problems))
    return RecipeRunResponse(
        recipe_id=recipe_id,
        name=recipe.name,
        version=recipe.version,
        unit=recipe.unit,
        frames=[inspect_frame(recipe, image_id, req.overlay) for image_id in req.image_ids],
    )
