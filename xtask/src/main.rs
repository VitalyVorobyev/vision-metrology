//! Workspace tasks. `emit-schemas [--check]` writes the JSON Schemas of the
//! `vm-wasm` config documents into `schemas/`, or checks the committed ones.

use std::path::Path;
use std::process::ExitCode;

use schemars::{JsonSchema, schema_for};
use serde_json::{Number, Value};
use vm_wasm::caliper::CaliperConfig;
use vm_wasm::contour_primitives::ContourPrimitivesConfig;
use vm_wasm::laser_stripe::LaserStripeConfig;
use vm_wasm::shape_match::ShapeMatchConfig;

const USAGE: &str = "usage: cargo run -p xtask -- emit-schemas [--check]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["emit-schemas"] => false,
        ["emit-schemas", "--check"] => true,
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match emit(check) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn emit(check: bool) -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../schemas");
    let schemas = [
        ("shape_match_config", schema::<ShapeMatchConfig>()),
        ("caliper_config", schema::<CaliperConfig>()),
        ("laser_stripe_config", schema::<LaserStripeConfig>()),
        (
            "contour_primitives_config",
            schema::<ContourPrimitivesConfig>(),
        ),
    ];
    let mut stale = Vec::new();
    if !check {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    for (name, schema) in schemas {
        let path = dir.join(format!("{name}.json"));
        let mut text = serde_json::to_string_pretty(&schema).map_err(|e| e.to_string())?;
        text.push('\n');
        if !check {
            std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        } else if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
            stale.push(name);
        }
    }
    if stale.is_empty() {
        println!("schemas {}", if check { "up to date" } else { "written" });
        Ok(())
    } else {
        Err(format!(
            "out of date: {}; run `cargo run -p xtask -- emit-schemas` and commit",
            stale.join(", ")
        ))
    }
}

fn schema<T: JsonSchema>() -> Value {
    let mut value = schema_for!(T).to_value();
    narrow_floats(&mut value);
    value
}

/// Print `f32` values as written: schemars widens `0.9` to
/// `0.8999999761581421`.
fn narrow_floats(node: &mut Value) {
    match node {
        Value::Object(map) => map.values_mut().for_each(narrow_floats),
        Value::Array(items) => items.iter_mut().for_each(narrow_floats),
        Value::Number(n) if n.is_f64() => {
            let wide = n.as_f64().unwrap_or_default();
            let narrow = wide as f32;
            if f64::from(narrow) == wide
                && let Some(short) = format!("{narrow}")
                    .parse::<f64>()
                    .ok()
                    .and_then(Number::from_f64)
            {
                *n = short;
            }
        }
        _ => {}
    }
}
