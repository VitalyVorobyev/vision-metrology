//! The Tauri commands of recipes and inspection: a thin layer over `commands`, as in `lib.rs`.

use crate::{blocking, commands, state, state_err};

#[tauri::command]
pub async fn recipes_list(app: tauri::AppHandle) -> Result<state::RecipeListOut, String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_list(state).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn recipes_create(
    app: tauri::AppHandle,
    req: serde_json::Value,
) -> Result<state::RecipeOut, String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_create(state, req).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn recipes_update(
    app: tauri::AppHandle,
    recipe_id: String,
    req: serde_json::Value,
) -> Result<state::RecipeOut, String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_update(state, &recipe_id, req).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn recipes_rename(
    app: tauri::AppHandle,
    recipe_id: String,
    name: String,
) -> Result<state::RecipeOut, String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_rename(state, &recipe_id, &name).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn recipes_duplicate(
    app: tauri::AppHandle,
    recipe_id: String,
) -> Result<state::RecipeOut, String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_duplicate(state, &recipe_id).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn recipes_import(
    app: tauri::AppHandle,
    text: String,
) -> Result<state::RecipeOut, String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_import(state, &text).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn recipes_delete(app: tauri::AppHandle, recipe_id: String) -> Result<(), String> {
    blocking(&app, move |state| {
        commands::recipes::recipes_delete(state, &recipe_id).map_err(state_err)
    })
    .await
}

/// Without `timed`: a run is one command per frame, and has its own progress.
#[tauri::command]
pub async fn recipes_run(
    app: tauri::AppHandle,
    recipe_id: String,
    req: commands::inspect::RecipeRunRequest,
) -> Result<commands::inspect::RecipeRunResponse, String> {
    blocking(&app, move |state| {
        commands::inspect::recipes_run(state, &recipe_id, &req).map_err(state_err)
    })
    .await
}

#[tauri::command]
pub async fn image_check(
    app: tauri::AppHandle,
    image_id: String,
) -> Result<commands::inspect::ImageCheckOut, String> {
    blocking(&app, move |state| {
        commands::inspect::image_check(state, &image_id).map_err(state_err)
    })
    .await
}

/// Ask where to save a text file, and write it there. `false` when the user cancels. The
/// dialog is opened here, so that the webview can write only where the user said.
#[tauri::command]
pub async fn text_file_save(
    app: tauri::AppHandle,
    suggested_name: String,
    text: String,
) -> Result<bool, String> {
    use tauri_plugin_dialog::DialogExt;

    let handle = app.clone();
    blocking(&app, move |_state| {
        let extension = suggested_name
            .rsplit('.')
            .next()
            .unwrap_or("csv")
            .to_string();
        let chosen = handle
            .dialog()
            .file()
            .set_file_name(&suggested_name)
            .add_filter(extension.to_uppercase(), &[&extension])
            .blocking_save_file();
        let Some(chosen) = chosen else {
            return Ok(false);
        };
        let path = chosen.into_path().map_err(|e| e.to_string())?;
        commands::recipes::text_file_save(&path, &text).map_err(state_err)?;
        Ok(true)
    })
    .await
}
