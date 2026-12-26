use std::fmt::Debug;

use anyhow::{Result, ensure};
use vision_metrology::prelude::*;

/// What a caption says must hold for the result, and must fail for results that are wrong on
/// purpose. A claim that a wrong result meets proves nothing.
pub fn claim<T: Debug>(
    figure: &str,
    holds: impl Fn(&T) -> bool,
    result: &T,
    wrong: &[(&str, T)],
) -> Result<()> {
    println!("  {figure}: {result:?}");
    ensure!(holds(result), "{figure}: the claim fails for {result:?}");
    for (what, other) in wrong {
        println!("    refused, {what}: {other:?}");
        ensure!(!holds(other), "{figure}: {what} passes too: {other:?}");
    }
    Ok(())
}

/// Four ways to move a result by `px`. Each is wrong.
pub fn moves(px: f32) -> [(&'static str, Vec2f); 4] {
    [
        ("moved up", Vec2f::new(0.0, -px)),
        ("moved down", Vec2f::new(0.0, px)),
        ("moved left", Vec2f::new(-px, 0.0)),
        ("moved right", Vec2f::new(px, 0.0)),
    ]
}
