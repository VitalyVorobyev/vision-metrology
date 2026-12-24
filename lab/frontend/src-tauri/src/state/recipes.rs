//! Stored recipes: `recipes/recipe-N.json`, each the document that is also exported. Mirrors
//! `lab/backend/src/vm_lab/recipes.py`.
//!
//! A recipe names its model and its calibration by id and by the SHA-256 of the stored file.
//! The id finds them; the hash says whether what was found is what the recipe was made with.

use std::path::{Path, PathBuf};
use std::sync::MutexGuard;

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{AppState, calibrations_dir, highest_id, models_dir, replace_file, write_new};
use crate::error::{AppError, AppResult, not_found};
use crate::recipe::{Recipe, RecipeIn, name};

pub(super) fn recipes_dir(root: &Path) -> PathBuf {
    root.join("recipes")
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeOut {
    pub id: String,
    pub recipe: Recipe,
    /// Why it cannot be run now, such as a deleted model; empty when it can.
    pub problems: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnreadableRecipeOut {
    pub id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeListOut {
    pub recipes: Vec<RecipeOut>,
    /// Stored recipes this version cannot read. They are left as they are.
    pub unreadable: Vec<UnreadableRecipeOut>,
}

fn sha256(path: &Path) -> std::io::Result<String> {
    Ok(format!("{:x}", Sha256::digest(std::fs::read(path)?)))
}

/// The number of a recipe's id, and of nothing else.
fn number(id: &str) -> Option<u64> {
    let digits = id.strip_prefix("recipe-")?;
    let all_digits = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    all_digits.then(|| digits.parse().ok()).flatten()
}

impl AppState {
    fn model_file(&self, id: &str) -> PathBuf {
        models_dir(&self.data_dir).join(format!("{id}.bin"))
    }

    fn calibration_file(&self, id: &str) -> PathBuf {
        calibrations_dir(&self.data_dir).join(format!("{id}.json"))
    }

    fn model_ids(&self) -> Vec<String> {
        let models = self.models.lock().expect("models mutex poisoned");
        models.keys().cloned().collect()
    }

    fn calibration_ids(&self) -> Vec<String> {
        let calibrations = self
            .calibrations
            .lock()
            .expect("calibrations mutex poisoned");
        calibrations.keys().cloned().collect()
    }

    /// Why the recipe cannot be run with what the lab holds now.
    pub fn recipe_problems(&self, recipe: &RecipeIn) -> Vec<String> {
        let check = |kind: &str, id: &String, hash: &Option<String>, ids: &[String], file| {
            if !ids.contains(id) {
                return Some(format!("{kind} {id} is missing"));
            }
            match sha256(file) {
                Err(e) => Some(format!("{kind} {id} cannot be read: {e}")),
                Ok(actual) if Some(&actual) != hash.as_ref() => Some(format!(
                    "{kind} {id} is not the one the recipe was made with"
                )),
                Ok(_) => None,
            }
        };
        let m = &recipe.model;
        let file = self.model_file(&m.id);
        let mut found = Vec::from_iter(check("model", &m.id, &m.sha256, &self.model_ids(), &file));
        if let Some(c) = &recipe.calibration {
            let file = self.calibration_file(&c.id);
            let ids = self.calibration_ids();
            let fault = check("calibration", &c.id, &c.sha256, &ids, &file)
                .or_else(|| self.camera_problem(&c.id, c.camera_index));
            found.extend(fault);
        }
        found
    }

    fn camera_problem(&self, calibration_id: &str, index: usize) -> Option<String> {
        let calibrations = self
            .calibrations
            .lock()
            .expect("calibrations mutex poisoned");
        let entry = calibrations.get(calibration_id)?;
        if entry.cameras.as_ref().is_ok_and(|c| index >= c.len()) {
            return Some(format!(
                "calibration {calibration_id} has no camera {index}"
            ));
        }
        entry.camera(index).err().map(|e| e.0)
    }

    /// Point an imported recipe at the models and calibrations here that it was made with:
    /// they may have other ids. What is not found is left for `recipe_problems` to name.
    fn link(&self, recipe: &mut RecipeIn) {
        let find = |id: &mut String,
                    hash: &Option<String>,
                    mut ids: Vec<String>,
                    file: &dyn Fn(&str) -> PathBuf| {
            let Some(hash) = hash else { return };
            ids.sort_by_key(|key| (key != id, key.len(), key.clone()));
            let same = |key: &String| sha256(&file(key)).is_ok_and(|actual| actual == *hash);
            if let Some(found) = ids.into_iter().find(same) {
                *id = found;
            }
        };
        let m = &mut recipe.model;
        find(&mut m.id, &m.sha256, self.model_ids(), &|id| {
            self.model_file(id)
        });
        if let Some(c) = &mut recipe.calibration {
            find(&mut c.id, &c.sha256, self.calibration_ids(), &|id| {
                self.calibration_file(id)
            });
        }
    }

    /// Held over every change of the folder: two commands can run at once.
    fn recipes_lock(&self) -> MutexGuard<'_, ()> {
        self.recipes.lock().expect("recipes mutex poisoned")
    }

    /// Its file, or that there is no such recipe.
    fn recipe_file(&self, id: &str) -> AppResult<PathBuf> {
        let path = recipes_dir(&self.data_dir).join(format!("{id}.json"));
        if number(id).is_none() || !path.is_file() {
            return Err(not_found("recipe", id));
        }
        Ok(path)
    }

    pub fn recipe(&self, id: &str) -> AppResult<Recipe> {
        Recipe::parse(&std::fs::read(self.recipe_file(id)?)?)
    }

    fn recipe_out(&self, id: &str, recipe: Recipe) -> RecipeOut {
        RecipeOut {
            id: id.to_string(),
            problems: self.recipe_problems(&recipe.content),
            recipe,
        }
    }

    /// Every stored recipe, or why it cannot be read, in the order they were made.
    fn all_recipes(&self) -> AppResult<Vec<(String, AppResult<Recipe>)>> {
        let mut ids = Vec::new();
        for entry in std::fs::read_dir(recipes_dir(&self.data_dir))? {
            let file = entry?.file_name();
            let id = file.to_str().and_then(|f| f.strip_suffix(".json"));
            ids.extend(id.and_then(|id| Some((number(id)?, id.to_string()))));
        }
        ids.sort();
        Ok(ids
            .into_iter()
            .map(|(_, id)| {
                let recipe = self.recipe(&id);
                (id, recipe)
            })
            .collect())
    }

    pub fn list_recipes(&self) -> AppResult<RecipeListOut> {
        let mut out = RecipeListOut {
            recipes: Vec::new(),
            unreadable: Vec::new(),
        };
        for (id, recipe) in self.all_recipes()? {
            match recipe {
                Ok(recipe) => out.recipes.push(self.recipe_out(&id, recipe)),
                Err(AppError(reason)) => out.unreadable.push(UnreadableRecipeOut { id, reason }),
            }
        }
        Ok(out)
    }

    fn name_is_taken(&self, name: &str, but: Option<&str>) -> AppResult<bool> {
        Ok(self
            .all_recipes()?
            .iter()
            .any(|(id, r)| Some(&**id) != but && r.as_ref().is_ok_and(|r| r.content.name == name)))
    }

    fn claim_name(&self, name: &str, but: Option<&str>) -> AppResult<()> {
        if self.name_is_taken(name, but)? {
            return Err(AppError(format!("another recipe is called {name}")));
        }
        Ok(())
    }

    /// `wanted`, or that with the first free number after it.
    fn free_name(&self, wanted: &str) -> AppResult<String> {
        let (mut name, mut n) = (wanted.to_string(), 2);
        while self.name_is_taken(&name, None)? {
            let suffix = format!(" {n}");
            let kept: String = wanted.chars().take(100 - suffix.len()).collect();
            name = kept + &suffix;
            n += 1;
        }
        Ok(name)
    }

    fn add_recipe(&self, recipe: Recipe) -> AppResult<RecipeOut> {
        let dir = recipes_dir(&self.data_dir);
        // Counts the deleted ones too, by the file that `delete_recipe` leaves.
        let id = format!("recipe-{}", highest_id(&dir, "recipe")? + 1);
        write_new(&dir.join(format!("{id}.json")), &to_file(&recipe)?)?;
        Ok(self.recipe_out(&id, recipe))
    }

    fn replace_recipe(&self, id: &str, recipe: Recipe) -> AppResult<RecipeOut> {
        let path = recipes_dir(&self.data_dir).join(format!("{id}.json"));
        replace_file(&path, &to_file(&recipe)?)?;
        Ok(self.recipe_out(id, recipe))
    }

    /// Give the draft the hashes of the model and the calibration it names, which must exist.
    /// One that has a hash was chosen before, and must still be the same: what the user sees
    /// of the recipe was made with it.
    fn stamp(&self, draft: &mut RecipeIn) -> AppResult<()> {
        let stamp = |kind: &str, id: &str, hash: &mut Option<String>, file: &Path| {
            let present = sha256(file)?;
            if hash.as_ref().is_some_and(|hash| *hash != present) {
                return Err(AppError(format!(
                    "{kind} {id} is not the one the recipe was made with: choose it again"
                )));
            }
            *hash = Some(present);
            Ok(())
        };
        let m = &mut draft.model;
        if !self.model_ids().contains(&m.id) {
            return Err(not_found("model", &m.id));
        }
        stamp("model", &m.id, &mut m.sha256, &self.model_file(&m.id))?;
        if let Some(c) = &mut draft.calibration {
            if !self.calibration_ids().contains(&c.id) {
                return Err(not_found("calibration", &c.id));
            }
            let file = self.calibration_file(&c.id);
            stamp("calibration", &c.id, &mut c.sha256, &file)?;
        }
        Ok(())
    }

    pub fn create_recipe(&self, mut draft: RecipeIn) -> AppResult<RecipeOut> {
        let _lock = self.recipes_lock();
        self.claim_name(&draft.name, None)?;
        self.stamp(&mut draft)?;
        self.add_recipe(Recipe::new(draft, 1))
    }

    /// Store a changed recipe as its next version. One without a change stays as it is.
    pub fn update_recipe(&self, id: &str, mut draft: RecipeIn) -> AppResult<RecipeOut> {
        let _lock = self.recipes_lock();
        let old = self.recipe(id)?;
        self.claim_name(&draft.name, Some(id))?;
        self.stamp(&mut draft)?;
        let mut new = Recipe::new(draft, old.version);
        if to_file(&new)? == to_file(&old)? {
            return Ok(self.recipe_out(id, old));
        }
        new.version += 1;
        self.replace_recipe(id, new)
    }

    pub fn rename_recipe(&self, id: &str, to: &str) -> AppResult<RecipeOut> {
        let _lock = self.recipes_lock();
        let mut recipe = self.recipe(id)?;
        recipe.content.name = name(to)?;
        self.claim_name(&recipe.content.name, Some(id))?;
        self.replace_recipe(id, recipe)
    }

    pub fn duplicate_recipe(&self, id: &str) -> AppResult<RecipeOut> {
        let _lock = self.recipes_lock();
        let mut recipe = self.recipe(id)?;
        let kept: String = recipe.content.name.chars().take(95).collect();
        recipe.content.name = self.free_name(&format!("{kept} copy"))?;
        recipe.version = 1;
        self.add_recipe(recipe)
    }

    pub fn import_recipe(&self, text: &str) -> AppResult<RecipeOut> {
        let mut recipe = Recipe::parse(text.as_bytes())?;
        let _lock = self.recipes_lock();
        self.link(&mut recipe.content);
        recipe.content.name = self.free_name(&recipe.content.name)?;
        self.add_recipe(recipe)
    }

    /// Delete a recipe, also one that cannot be read. An empty file keeps its number, so that
    /// no other recipe gets the id while a run or a page still names this one.
    pub fn delete_recipe(&self, id: &str) -> AppResult<()> {
        let _lock = self.recipes_lock();
        let path = self.recipe_file(id)?;
        std::fs::write(path.with_extension("deleted"), b"")?;
        Ok(std::fs::remove_file(path)?)
    }
}

/// The file of a recipe. Written from the values, not through a JSON tree, which would
/// spell an `f32` 0.7 as 0.699999988079071.
fn to_file(recipe: &Recipe) -> AppResult<Vec<u8>> {
    let mut text = serde_json::to_vec_pretty(recipe)?;
    text.push(b'\n');
    Ok(text)
}
