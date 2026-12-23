//! Which public functions a crate has, and whether each has a row.

/// The public functions of every `pub mod` of a crate, as `module::function`: the lower-case
/// names that the module's `mod.rs` re-exports, and the functions it defines itself. It does
/// not see a new type or a new method: those rows are up to their author.
pub fn public_functions(src: &std::path::Path) -> Vec<String> {
    let read = |p: std::path::PathBuf| {
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"))
    };
    let modules = |text: &str| -> Vec<String> {
        let names = text.lines().filter_map(|l| {
            l.trim()
                .strip_prefix("pub mod ")?
                .strip_suffix(';')
                .map(String::from)
        });
        names.collect()
    };
    let mut out = Vec::new();
    let mut open: Vec<String> = modules(&read(src.join("lib.rs")));
    while let Some(module) = open.pop() {
        let dir = src.join(module.replace("::", "/"));
        let file = if dir.join("mod.rs").exists() {
            dir.join("mod.rs")
        } else {
            dir.with_extension("rs")
        };
        let text = read(file);
        let text = text.split("#[cfg(test)]").next().unwrap_or_default();
        open.extend(modules(text).into_iter().map(|m| format!("{module}::{m}")));
        let uses = text
            .split("\npub use ")
            .skip(1)
            .filter_map(|u| u.split(';').next());
        let exported = uses.flat_map(|u| {
            let names = u.rsplit_once("::").map_or(u, |(_, names)| names);
            names
                .split([',', '{', '}', ' ', '\n'])
                .map(str::to_owned)
                .collect::<Vec<_>>()
        });
        let own = text
            .split("\npub ")
            .skip(1)
            .filter_map(|item| {
                item.strip_prefix("const ")
                    .unwrap_or(item)
                    .strip_prefix("fn ")
            })
            .filter_map(|f| f.split(['(', '<']).next().map(str::to_owned));
        let functions = exported
            .chain(own)
            .filter(|n| n.starts_with(|c: char| c.is_ascii_lowercase()));
        out.extend(functions.map(|f| format!("{module}::{f}")));
        out.push(format!("{module}::"));
    }
    out.sort();
    out.dedup();
    out
}

/// Every public module, and every public function, must be the start of a row's name.
pub fn assert_complete(src: &std::path::Path, rows: &[&str]) {
    let covers = |wanted: &str, row: &str| {
        row.strip_prefix(wanted).is_some_and(|rest| {
            wanted.ends_with("::") || !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_')
        })
    };
    let missing: Vec<String> = public_functions(src)
        .into_iter()
        .filter(|f| !rows.iter().any(|r| covers(f, r)))
        .collect();
    assert!(missing.is_empty(), "no row for: {}", missing.join(", "));
}
