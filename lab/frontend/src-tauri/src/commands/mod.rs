//! Command handlers as plain functions over `&AppState` — the layer `main.rs`'s
//! `#[tauri::command]` wrappers call into, and what `tests/contract_parity.rs` calls
//! directly (no GUI, no `tauri::State` needed to exercise this layer).

pub mod batch;
pub mod ribbon;
pub mod calibration;
pub mod displacement;
pub mod features;
pub mod features_seg;
pub mod find;
pub mod images;
pub mod inspect;
pub mod measure;
pub mod models;
pub mod mosaic;
pub mod preprocess;
pub mod recipes;
pub mod rectify;
pub mod samples;
pub mod scale_find;
pub mod teach;
