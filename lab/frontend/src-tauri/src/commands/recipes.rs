//! `recipes_*` and `text_file_save`: mirrors `lab/backend/src/vm_lab/routers/recipes.py`. A
//! draft arrives as JSON, so that it goes through the same checks as an imported file.

use std::path::Path;

use serde_json::Value;

use crate::error::{AppError, AppResult};
use crate::recipe::draft;
use crate::state::{AppState, RecipeListOut, RecipeOut};

pub fn recipes_list(state: &AppState) -> AppResult<RecipeListOut> {
    state.list_recipes()
}

pub fn recipes_create(state: &AppState, req: Value) -> AppResult<RecipeOut> {
    state.create_recipe(draft(req)?)
}

pub fn recipes_update(state: &AppState, recipe_id: &str, req: Value) -> AppResult<RecipeOut> {
    state.update_recipe(recipe_id, draft(req)?)
}

pub fn recipes_rename(state: &AppState, recipe_id: &str, name: &str) -> AppResult<RecipeOut> {
    state.rename_recipe(recipe_id, name)
}

pub fn recipes_duplicate(state: &AppState, recipe_id: &str) -> AppResult<RecipeOut> {
    state.duplicate_recipe(recipe_id)
}

pub fn recipes_import(state: &AppState, text: &str) -> AppResult<RecipeOut> {
    state.import_recipe(text)
}

pub fn recipes_delete(state: &AppState, recipe_id: &str) -> AppResult<()> {
    state.delete_recipe(recipe_id)
}

/// Write a file the user named in the save dialog: a recipe or a table of results.
pub fn text_file_save(path: &Path, text: &str) -> AppResult<()> {
    let extension = path.extension().and_then(|e| e.to_str());
    if !extension.is_some_and(|e| ["csv", "json"].contains(&&*e.to_ascii_lowercase())) {
        return Err("the lab writes .csv and .json files".into());
    }
    std::fs::write(path, text).map_err(|e| AppError(format!("writing {}: {e}", path.display())))
}
