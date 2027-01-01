//! Runs every Rust snippet of the book, the user guides and the root README as a doctest.
//!
//! These pages lie outside the published crates, so those crates cannot include them. A
//! line that starts with `# ` in a book snippet is setup: mdBook hides it. GitHub does
//! not, so the snippets in `docs/` spell out everything they need.

macro_rules! pages {
    ($($name:ident => $path:literal,)*) => {
        $(
            #[cfg(doctest)]
            #[doc = include_str!(concat!("../../../", $path))]
            mod $name {}
        )*

        #[cfg(test)]
        const PAGES: &[&str] = &[$($path),*];
    };
}

pages! {
    readme => "README.md",
    book_quickstart => "book/src/quickstart.md",
    book_coordinates => "book/src/foundations/coordinates.md",
    book_interpolation_pyramids => "book/src/foundations/interpolation-pyramids.md",
    book_linear_and_median => "book/src/filtering/linear-and-median.md",
    book_contours_and_primitives => "book/src/edges/contours-and-primitives.md",
    book_regions_and_blobs => "book/src/segmentation/regions-and-blobs.md",
    book_calipers_and_models => "book/src/metrology/calipers-and-models.md",
    book_curve_geometry => "book/src/metrology/curve-geometry.md",
    book_edge_tracking => "book/src/metrology/edge-tracking.md",
    book_fitting => "book/src/metrology/fitting.md",
    guide_ribbon => "docs/ribbon.md",
    guide_contour_deviation => "docs/contour-deviation.md",
    guide_curve => "docs/curve.md",
    guide_dimensions => "docs/dimensions.md",
    guide_edge_tracker => "docs/edge-tracker.md",
    guide_laser => "docs/laser.md",
    guide_measure => "docs/measure.md",
    guide_metric => "docs/metric.md",
    guide_profiles => "docs/profiles.md",
    guide_regions => "docs/regions.md",
    guide_registration => "docs/registration.md",
    guide_shape_matching => "docs/shape-matching.md",
    guide_surface => "docs/surface.md",
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::PAGES;

    fn markdown(dir: &Path, recurse: bool, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("a readable directory") {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                if recurse {
                    markdown(&path, recurse, out);
                }
            } else if path.extension().is_some_and(|e| e == "md") {
                out.push(path);
            }
        }
    }

    /// A page with a Rust snippet that is missing from `pages!` would go untested.
    #[test]
    fn every_page_with_a_rust_snippet_is_listed() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = vec![root.join("README.md")];
        markdown(&root.join("book/src"), true, &mut files);
        markdown(&root.join("docs"), false, &mut files);

        let with_rust: BTreeSet<String> = files
            .iter()
            .filter(|f| {
                let text = fs::read_to_string(f).expect("a readable page");
                assert!(
                    !text.contains("```rust,ignore"),
                    "{f:?}: an untested snippet"
                );
                text.contains("```rust")
            })
            .map(|f| {
                let relative = f.strip_prefix(&root).expect("a path under the root");
                relative.to_string_lossy().replace('\\', "/")
            })
            .collect();
        let listed: BTreeSet<String> = PAGES.iter().map(|p| (*p).to_owned()).collect();
        assert_eq!(with_rust, listed);
    }
}
