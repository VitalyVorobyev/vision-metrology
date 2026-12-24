//! Recipes on the desktop: the runs of `lab/contract/fixtures/recipe_*.json`, the rules of
//! `recipe_rules.json`, and the files on disk. `lab/backend/tests/test_recipes.py` is the
//! browser server's half.

mod common;

use common::{assert_agrees, fixtures_dir, golden};
use serde_json::{Value, json};
use vm_lab_desktop::commands::{calibration, images, inspect, models, recipes};
use vm_lab_desktop::state::{AppState, RecipeOut};

struct Lab {
    state: AppState,
    /// Placeholder of a fixture and the id here.
    ids: Vec<(&'static str, String)>,
    dir: tempfile::TempDir,
}

/// A lab holding what the recipe fixtures were made with.
fn lab() -> Lab {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let read = |name: &str| std::fs::read(fixtures_dir().join(name)).expect(name);
    let mut ids = Vec::new();
    for (placeholder, name) in [
        ("$PLATE_ID", "plate.png"),
        ("$PLATE_GOOD_ID", "plate_good.png"),
        ("$PLATE_BAD_ID", "plate_bad.png"),
        ("$PLATE_EMPTY_ID", "plate_empty.png"),
        ("$PLATE_MM_ID", "plate_mm.png"),
        ("$PLATE_MM_MOVED_ID", "plate_mm_moved.png"),
        ("$PLATE_CROWD_ID", "plate_crowd.png"),
    ] {
        let image = images::images_upload(&state, name.into(), &read(name)).expect(name);
        ids.push((placeholder, image.id));
    }
    for (placeholder, image) in [("$PLATE_MODEL_ID", 0), ("$PLATE_MM_MODEL_ID", 4)] {
        let request = json!({"image_id": ids[image].1, "roi": [90.0, 70.0, 140.0, 100.0],
                             "min_contrast": 0.2, "origin": [160.0, 120.0]});
        let request = serde_json::from_value(request).expect("teach request");
        let model = models::models_create(&state, request).expect("teach");
        ids.push((placeholder, model.id));
    }
    let raw = read("plate_calibration.json");
    let rig = calibration::calibration_upload(&state, "plate_calibration.json".into(), raw);
    ids.push(("$PLATE_CALIBRATION_ID", rig.expect("calibration").id));
    Lab { state, ids, dir }
}

impl Lab {
    /// `value` with the ids of this lab for the placeholders, or the other way round.
    fn here(&self, value: &Value) -> Value {
        let mut text = value.to_string();
        for (placeholder, id) in &self.ids {
            text = text.replace(&format!("\"{placeholder}\""), &format!("\"{id}\""));
        }
        serde_json::from_str(&text).expect("JSON")
    }

    fn create(&self, recipe: &Value) -> RecipeOut {
        recipes::recipes_create(&self.state, self.here(recipe)).expect("create")
    }

    fn run(&self, id: &str, request: &Value) -> Result<Value, String> {
        let request = serde_json::from_value(self.here(request)).expect("run request");
        inspect::recipes_run(&self.state, id, &request)
            .map(|out| serde_json::to_value(out).expect("JSON"))
            .map_err(|e| e.to_string())
    }

    /// The rules' recipe, stored.
    fn stored(&self) -> RecipeOut {
        self.create(&golden("recipe_rules")["recipe"])
    }

    fn listed(&self) -> Value {
        serde_json::to_value(recipes::recipes_list(&self.state).expect("list")).expect("JSON")
    }
}

/// The overlay leaves out what FastAPI writes as `null`.
fn without_nulls(value: &Value) -> Value {
    match value {
        Value::Object(map) => map
            .iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (k.clone(), without_nulls(v)))
            .collect(),
        Value::Array(items) => items.iter().map(without_nulls).collect(),
        other => other.clone(),
    }
}

#[test]
fn the_runs_match_the_goldens() {
    let lab = lab();
    for name in [
        "recipe_px",
        "recipe_mm",
        "recipe_missing",
        "recipe_crowd",
        "recipe_crowd_close",
        "recipe_allowance",
    ] {
        let fixture = golden(name);
        let recipe = lab.create(&fixture["request"]["recipe"]);
        assert_eq!(recipe.problems, [""; 0]);
        let actual = lab.run(&recipe.id, &fixture["request"]["run"]).expect(name);
        let expected = lab.here(&fixture["response"]);
        let expected: Value =
            serde_json::from_str(&expected.to_string().replace("$RECIPE_ID", &recipe.id))
                .expect("JSON");
        let frames = |run: &Value| run["frames"].as_array().expect("frames").clone();
        for (a, e) in frames(&actual).iter().zip(&frames(&expected)) {
            let parts = |frame: &Value| frame["parts"].as_array().expect("parts").clone();
            for (a, e) in parts(a).iter().zip(&parts(e)) {
                assert_agrees(&a["overlay"], &without_nulls(&e["overlay"]), "overlay");
                // Much closer than the tolerance of the other values: these are the result.
                let dimensions = |part: &Value| part["dimensions"].as_array().unwrap().clone();
                for (a, e) in dimensions(a).iter().zip(&dimensions(e)) {
                    for field in ["value", "sigma"] {
                        let (a, e) = (a[field].as_f64(), e[field].as_f64());
                        let same = a.zip(e).map_or(a == e, |(a, e)| (a - e).abs() < 1e-3);
                        assert!(same, "{name}: {field} {a:?} != {e:?}");
                    }
                }
            }
        }
        // Every field but the overlay, compared above, and with it every null.
        let bare = |run: &Value| {
            let mut run = run.clone();
            for frame in run["frames"].as_array_mut().expect("frames") {
                for part in frame["parts"].as_array_mut().expect("parts") {
                    part["overlay"] = json!([]);
                }
            }
            run
        };
        assert_agrees(&bare(&actual), &bare(&expected), name);
    }
}

/// The normal of the measuring plane may have any length, with `d` in that length.
#[test]
fn a_plane_measures_the_same_whatever_the_length_of_its_normal() {
    let lab = lab();
    let fixture = golden("recipe_mm");
    let value = |scale: f64| {
        let mut recipe = fixture["request"]["recipe"].clone();
        recipe["name"] = json!(format!("times {scale}"));
        recipe["calibration"]["plane"] =
            json!({"nx": 0.0, "ny": 0.0, "nz": scale, "d": 0.5 * scale});
        let run = lab.run(&lab.create(&recipe).id, &fixture["request"]["run"]);
        let run = run.expect("run");
        let value = &run["frames"][0]["parts"][0]["dimensions"][0]["value"];
        value.as_f64().expect("measured")
    };
    let unit = value(1.0);
    for scale in [2.0, 0.1] {
        assert!((value(scale) - unit).abs() < 1e-4, "{scale}: {unit}");
    }
}

#[test]
fn a_document_that_breaks_a_rule_is_refused() {
    let lab = lab();
    let rules = golden("recipe_rules");
    let stored = serde_json::to_value(&lab.stored().recipe).expect("JSON");
    let text = stored.to_string();
    recipes::recipes_import(&lab.state, &text).expect("unchanged, it is imported");
    for rule in rules["refused"].as_array().expect("rules") {
        let mut document = stored.clone();
        let at = rule["at"].as_str().expect("a path");
        let (way, last) = at.rsplit_once('.').unwrap_or(("", at));
        let way = if way.is_empty() {
            String::new()
        } else {
            format!("/{}", way.replace('.', "/"))
        };
        let node = document.pointer_mut(&way).expect(at);
        if rule["value"] == "$remove" {
            node.as_object_mut().expect(at).remove(last);
        } else {
            node[last] = rule["value"].clone();
        }
        let error = recipes::recipes_import(&lab.state, &document.to_string())
            .expect_err(at)
            .to_string();
        let says = rule["says"].as_str().expect("says");
        assert!(error.contains(says), "{at} = {}: {error}", rule["value"]);
    }
    for file in rules["not_recipes"].as_array().expect("files") {
        let file = file.as_str().expect("text");
        assert!(recipes::recipes_import(&lab.state, file).is_err(), "{file}");
    }
    assert!(recipes::recipes_import(&lab.state, &"[".repeat(1_000_000)).is_err());
    assert_eq!(lab.listed()["recipes"].as_array().unwrap().len(), 2);
}

#[test]
fn a_recipe_is_stored_changed_and_deleted() {
    let lab = lab();
    let draft = golden("recipe_rules")["recipe"].clone();
    let made = lab.stored();
    let update = |id: &str, draft: &Value| recipes::recipes_update(&lab.state, id, lab.here(draft));
    let same = update(&made.id, &draft).expect("update");
    assert_eq!(
        same.recipe.version, 1,
        "without a change it is no new version"
    );
    let mut changed = draft.clone();
    changed["parts_per_frame"] = json!(2);
    assert_eq!(
        update(&made.id, &changed).expect("update").recipe.version,
        2
    );
    let renamed = recipes::recipes_rename(&lab.state, &made.id, "  other ").expect("rename");
    assert_eq!(
        (&*renamed.recipe.content.name, renamed.recipe.version),
        ("other", 2)
    );
    let copy = || {
        recipes::recipes_duplicate(&lab.state, &made.id)
            .expect("copy")
            .recipe
    };
    let first = copy();
    assert_eq!((&*first.content.name, first.version), ("other copy", 1));
    assert_eq!(copy().content.name, "other copy 2");
    assert!(recipes::recipes_rename(&lab.state, "recipe-2", "other").is_err());

    // Another process, as after a restart, reads the same.
    let again = AppState::rehydrated(lab.dir.path().to_path_buf()).expect("state");
    let listed = serde_json::to_value(recipes::recipes_list(&again).expect("list")).unwrap();
    assert_eq!(listed, lab.listed());

    recipes::recipes_delete(&lab.state, &made.id).expect("delete");
    for id in [
        &*made.id,
        "recipe-9",
        "../models/model-1",
        "recipe-",
        "recipe-+2",
    ] {
        assert!(recipes::recipes_delete(&lab.state, id).is_err(), "{id}");
    }
    assert_eq!(lab.listed()["recipes"].as_array().unwrap().len(), 2);
}

#[test]
fn a_recipe_says_what_it_is_missing() {
    let lab = lab();
    let made = lab.stored();
    let document = serde_json::to_value(&made.recipe).expect("JSON");
    let import = |edit: &dyn Fn(&mut Value)| {
        let mut document = document.clone();
        edit(&mut document);
        recipes::recipes_import(&lab.state, &document.to_string()).expect("import")
    };
    // In another lab the same model may have another id, and another model may have this one.
    let linked = import(&|d| d["model"]["id"] = json!("model-77"));
    assert_eq!(linked.problems, [""; 0]);
    assert_eq!(linked.recipe.content.model.id, made.recipe.content.model.id);
    let other = import(&|d| d["model"]["sha256"] = json!("0".repeat(64)));
    assert_eq!(
        other.problems,
        ["model model-1 is not the one the recipe was made with"]
    );
    let run = json!({"image_ids": ["$PLATE_GOOD_ID"]});
    let refused = lab.run(&other.id, &run).expect_err("another model");
    assert!(refused.contains("not the one"), "{refused}");

    let in_mm = lab.create(&golden("recipe_mm")["request"]["recipe"]);
    models::models_delete(&lab.state, "model-2").expect("delete");
    calibration::calibration_delete(&lab.state, "cal-1").expect("delete");
    let refused = lab.run(&in_mm.id, &run).expect_err("nothing to run with");
    assert!(
        refused.contains("model model-2 is missing; calibration cal-1 is missing"),
        "{refused}"
    );
}

#[test]
fn a_stored_recipe_of_another_version_is_listed_and_kept() {
    let lab = lab();
    let made = lab.stored();
    let path = lab
        .dir
        .path()
        .join("recipes")
        .join(format!("{}.json", made.id));
    let text = std::fs::read_to_string(&path).expect("file");
    let newer = text.replace("\"format_version\": 1", "\"format_version\": 2");
    assert_ne!(newer, text);
    std::fs::write(&path, &newer).expect("write");
    assert_eq!(
        lab.listed(),
        json!({"recipes": [], "unreadable": [{"id": made.id, "reason":
            "recipe format 2 is not known; this lab reads format 1"}]})
    );
    assert_eq!(lab.stored().id, "recipe-2");
    assert_eq!(std::fs::read_to_string(&path).expect("file"), newer);
}

#[test]
fn a_frame_that_cannot_be_read_fails_alone_and_an_old_version_does_not_run() {
    let lab = lab();
    let made = lab.stored();
    let broken = lab.dir.path().join("images/img-3.png");
    std::fs::write(broken, b"no longer a PNG").expect("write");
    let run = json!({"image_ids": ["$PLATE_BAD_ID", "img-99", "$PLATE_GOOD_ID"], "version": 1});
    let out = lab.run(&made.id, &run).expect("run");
    let frame = |i: usize| &out["frames"][i];
    let verdict = |i: usize| &frame(i)["parts"][0]["verdict"];
    assert_eq!(
        [verdict(0), verdict(1), verdict(2)],
        ["error", "error", "pass"]
    );
    assert_eq!(frame(1)["error"], "no such image: img-99");
    assert_eq!(
        frame(0)["parts"][0]["dimensions"][0]["reason"],
        frame(0)["error"]
    );

    let mut changed = golden("recipe_rules")["recipe"].clone();
    changed["min_used"] = json!(0.5);
    recipes::recipes_update(&lab.state, &made.id, lab.here(&changed)).expect("update");
    let refused = lab.run(&made.id, &run).expect_err("version 1 is gone");
    assert!(refused.contains("now version 2"), "{refused}");
}

/// A recipe that one app exports is a recipe to the other, value for value.
#[test]
fn a_document_of_the_browser_server_is_read_and_written_alike() {
    let lab = lab();
    let made = lab.stored();
    let path = lab
        .dir
        .path()
        .join("recipes")
        .join(format!("{}.json", made.id));
    let mut written: Value = serde_json::from_slice(&std::fs::read(path).expect("file")).unwrap();
    // The hash of the model's file, which another processor may round differently.
    written["model"]["sha256"] = json!("$SHA256");
    assert_eq!(
        lab.here(&golden("recipe_document")),
        written,
        "the file differs from the one the browser server writes"
    );
}

#[test]
fn only_tables_and_recipes_are_written_as_text() {
    let dir = tempfile::tempdir().expect("tempdir");
    let save = |name: &str| recipes::text_file_save(&dir.path().join(name), "a,b\r\n");
    save("results.csv").expect("a table");
    save("recipe.JSON").expect("a recipe");
    for name in ["results", "run.sh", ".csv"] {
        assert!(save(name).is_err(), "{name}");
    }
    let read = std::fs::read_to_string(dir.path().join("results.csv")).expect("file");
    assert_eq!(read, "a,b\r\n");
}

/// As version 0.5.0 wrote it.
#[test]
fn a_recipe_without_an_allowance_is_read_as_one_of_zero() {
    let lab = lab();
    let made = lab.stored();
    let path = lab.dir.path().join(format!("recipes/{}.json", made.id));
    let mut old: Value = serde_json::from_slice(&std::fs::read(&path).expect("file")).unwrap();
    for dimension in old["dimensions"].as_array_mut().expect("dimensions") {
        let allowance = dimension.as_object_mut().unwrap().remove("allowance");
        assert_eq!(allowance, Some(json!(0.0)));
    }
    std::fs::write(&path, old.to_string()).expect("write");
    let again = AppState::rehydrated(lab.dir.path().to_path_buf()).expect("state");
    let listed = serde_json::to_value(recipes::recipes_list(&again).expect("list")).unwrap();
    assert_eq!(listed["unreadable"], json!([]));
    assert_eq!(listed["recipes"][0], serde_json::to_value(&made).unwrap());
}

/// A misspelled setting inside a request was ignored, and the default used.
#[test]
fn a_misspelled_setting_inside_a_request_is_refused() {
    use vm_lab_desktop::types::{FindRequest, MeasureRequest};
    let ids = json!({"image_id": "img-1", "model_id": "model-1", "objects": []});
    let circle = json!({"kind": "circle", "cx": 1.0, "cy": 1.0, "r": 5.0, "n_calipers": 16});
    for (pointer, name) in [
        ("", "plane"),
        ("/objects/0", "measure"),
        ("/objects/0", "fit"),
    ] {
        let mut request = ids.clone();
        request["objects"] = json!([circle]);
        assert!(serde_json::from_value::<MeasureRequest>(request.clone()).is_ok());
        request.pointer_mut(pointer).expect("there")[name] = json!({"offest": 1.0});
        let error = serde_json::from_value::<MeasureRequest>(request).expect_err(name);
        assert!(error.to_string().contains("offest"), "{error}");
    }
    let request = json!({"image_id": "img-1", "model_id": "model-1", "tuning": {"offest": 1.0}});
    let error = serde_json::from_value::<FindRequest>(request).expect_err("tuning");
    assert!(error.to_string().contains("offest"), "{error}");
}

/// Half of a surrogate pair is JSON, and cannot be written to a file.
#[test]
fn text_that_is_not_unicode_and_deep_nesting_are_refused() {
    let lab = lab();
    let made = serde_json::to_value(lab.stored().recipe).expect("JSON");
    let name = format!("\"name\":{}", made["name"]);
    let nested = format!("{}{}", "[".repeat(200), "]".repeat(200));
    for value in ["\"\\ud800\"", &nested] {
        let text = made
            .to_string()
            .replace(&name, &format!("\"name\":{value}"));
        assert!(text.contains(value), "{text}");
        assert!(recipes::recipes_import(&lab.state, &text).is_err());
        assert!(
            serde_json::from_str::<Value>(&text).is_err(),
            "as a request"
        );
    }
}

/// Both files are replaced behind their ids. What the user chooses again has no hash.
#[test]
fn a_draft_made_with_another_model_or_calibration_is_refused() {
    let lab = lab();
    let chosen = lab.here(&golden("recipe_mm")["request"]["recipe"]);
    let made = lab.create(&chosen);
    let mut draft = serde_json::to_value(&made.recipe.content).expect("JSON");
    draft["parts_per_frame"] = json!(2);
    let update = |draft: &Value| recipes::recipes_update(&lab.state, &made.id, draft.clone());
    for (kind, id, file) in [
        ("model", "model-2", "models/model-2.bin"),
        ("calibration", "cal-1", "calibrations/cal-1.json"),
    ] {
        let path = lab.dir.path().join(file);
        let mut bytes = std::fs::read(&path).expect("file");
        bytes.push(b' ');
        std::fs::write(&path, bytes).expect("write");
        let says = format!("{kind} {id} is not the one the recipe was made with");
        let mut new = draft.clone();
        new["name"] = json!("new");
        for refused in [
            update(&draft).expect_err("another file"),
            recipes::recipes_create(&lab.state, new).expect_err("another file"),
        ] {
            assert!(refused.to_string().contains(&says), "{refused}");
        }
        draft[kind] = chosen[kind].clone();
    }
    let saved = update(&draft).expect("chosen again");
    assert_eq!((saved.problems.len(), saved.recipe.version), (0, 2));
}

/// A run in several requests would go on with the other recipe.
#[test]
fn the_id_of_a_deleted_recipe_is_not_given_again() {
    let lab = lab();
    let draft = lab.here(&golden("recipe_rules")["recipe"]);
    let text = serde_json::to_string(&lab.stored().recipe).expect("JSON");
    for n in 1..=3 {
        recipes::recipes_delete(&lab.state, &format!("recipe-{n}")).expect("delete");
        assert_eq!(lab.listed(), json!({"recipes": [], "unreadable": []}));
        // Another process, as after a restart.
        let again = AppState::rehydrated(lab.dir.path().to_path_buf()).expect("state");
        let made = match n {
            2 => recipes::recipes_import(&again, &text),
            _ => recipes::recipes_create(&again, draft.clone()),
        };
        assert_eq!(made.expect("stored").id, format!("recipe-{}", n + 1));
        assert!(again.recipe(&format!("recipe-{n}")).is_err());
    }
}

/// `n . X + d = 0`: with the normal along z, d = 5 is z = -5, nearer to this camera.
#[test]
fn a_positive_d_moves_the_plane_against_its_normal() {
    let lab = lab();
    let value = |d: f64| {
        let mut recipe = golden("recipe_mm")["request"]["recipe"].clone();
        recipe["name"] = json!(format!("d {d}"));
        recipe["calibration"]["plane"] = json!({"nz": 1.0, "d": d});
        let id = lab.create(&recipe).id;
        let run = lab.run(&id, &json!({"image_ids": ["$PLATE_MM_ID"]}));
        run.expect("run")["frames"][0]["parts"][0]["dimensions"][0]["value"]
            .as_f64()
            .expect("measured")
    };
    let (near, on, far) = (value(5.0), value(0.0), value(-5.0));
    assert!(near < on && on < far, "{near} {on} {far}");
}

/// Of 20 calipers around the left hole of the taught plate, all but `used` look at a covered
/// part of its edge.
#[test]
fn a_fit_that_uses_exactly_the_least_share_of_calipers_counts() {
    let lab = lab();
    let mut recipe = golden("recipe_rules")["recipe"].clone();
    recipe["objects"][0]["n_calipers"] = json!(20);
    let limits = json!({"name": "hole", "kind": "diameter", "a": recipe["objects"][0]["label"],
                        "nominal": 24.0, "lower": 23.0, "upper": 25.0});
    recipe["dimensions"] = json!([limits]);
    let plate = image::open(fixtures_dir().join("plate.png")).expect("plate");
    for (share, used) in [(0.55, 11), (0.6, 12), (0.8, 16), (0.85, 17)] {
        let mut pixels = plate.to_luma8();
        for (x, y, pixel) in pixels.enumerate_pixels_mut() {
            let (x, y) = (f64::from(x) - 128.0, f64::from(y) - 120.0);
            let turn = y.atan2(x).to_degrees().rem_euclid(360.0);
            let covered = 9.0 < turn && turn < 9.0 + 18.0 * f64::from(20 - used);
            if covered && x.hypot(y) < 20.0 {
                pixel.0 = [200];
            }
        }
        let file = lab.dir.path().join("covered.png");
        pixels.save(&file).expect("save");
        let bytes = std::fs::read(&file).expect("file");
        let frame = images::images_upload(&lab.state, "covered.png".into(), &bytes).expect("up");
        let part = |least: f64| {
            let mut recipe = recipe.clone();
            recipe["name"] = json!(format!("{least} of {used}"));
            recipe["min_used"] = json!(least);
            let run = lab.run(&lab.create(&recipe).id, &json!({"image_ids": [frame.id]}));
            run.expect("run")["frames"][0]["parts"][0].clone()
        };
        let reason = format!("left hole: the fit used {used} of 20 calipers");
        assert_eq!(part(1.0)["dimensions"][0]["reason"], reason);
        let exactly = part(share);
        assert_eq!(exactly["verdict"], "pass", "{share}: {exactly}");
        assert_eq!(part(share + 0.001)["verdict"], "uncertain", "{share}");
    }
}

/// A file opened by path is the user's own, and a camera may write the next frame over it.
#[test]
fn a_file_that_was_overwritten_is_read_again() {
    let lab = lab();
    let made = lab.stored();
    let frame = lab.dir.path().join("frame.png");
    let write = |name: &str| {
        std::fs::copy(fixtures_dir().join(name), &frame).expect("copy");
    };
    let open = || {
        let paths = vec![frame.display().to_string()];
        images::images_open_paths(&lab.state, paths).map(|opened| opened[0].clone())
    };
    let verdict = |id: &str| {
        let run = lab.run(&made.id, &json!({"image_ids": [id]})).expect("run");
        run["frames"][0]["parts"][0]["verdict"].clone()
    };
    let tier = |id: &str, tier: &str| images::image_tier_path(&lab.state, id, tier).expect("tier");
    let level = |path: &str| {
        image::open(path)
            .expect("tier")
            .to_luma8()
            .get_pixel(160, 120)
            .0
    };

    write("plate_good.png");
    let good = open().expect("open");
    assert_eq!(verdict(&good.id), "pass");
    let (thumb, full) = (tier(&good.id, "thumb"), tier(&good.id, "full"));

    // Opened again, it is the same image with the new pixels everywhere.
    write("plate_empty.png");
    let empty = open().expect("open again");
    assert_eq!(empty.id, good.id);
    assert_ne!(empty.sha256, good.sha256);
    assert_eq!(verdict(&good.id), "not_found");
    assert_ne!(tier(&good.id, "thumb"), thumb);
    assert_ne!(level(&tier(&good.id, "full")), [200]);
    assert!(
        !std::path::Path::new(&full).exists(),
        "the old tiers are gone"
    );
    let again = AppState::rehydrated(lab.dir.path().to_path_buf()).expect("state");
    let stored = images::images_list(&again);
    let stored = stored
        .iter()
        .find(|image| image.id == good.id)
        .expect("kept");
    assert_eq!(stored.sha256, empty.sha256);

    // A run looks at the file itself, whether it was opened again or not.
    write("plate_good.png");
    assert_eq!(verdict(&good.id), "pass");
    assert_eq!(level(&tier(&good.id, "full")), [200]);
    write("plate_empty.png");
    assert_eq!(verdict(&good.id), "not_found");
    std::fs::write(&frame, b"no longer a PNG").expect("write");
    assert_eq!(verdict(&good.id), "error");
    assert!(open().is_err());
    write("plate_good.png");
    assert_eq!(verdict(&good.id), "pass");
    std::fs::remove_file(&frame).expect("remove");
    assert_eq!(verdict(&good.id), "error");
}
