use std::fmt::Debug;

use anyhow::{Result, ensure};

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
