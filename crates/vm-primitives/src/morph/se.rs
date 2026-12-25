//! Structuring element definitions for morphological operations.

/// Flat structuring element shape for binary morphology.
///
/// Pixel values are treated as binary: `> 0` is foreground.
/// The structuring element is always centered on the pixel being processed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructuringElement {
    /// Square of side `2*radius + 1` (e.g., `radius = 1` gives the classic 3×3 square).
    Square(usize),
    /// Disk (filled circle) with the given pixel radius.
    ///
    /// A pixel `(dx, dy)` is inside the disk when `dx² + dy² ≤ radius²`.
    Disk(usize),
}

impl StructuringElement {
    /// Radius in pixels (half the kernel width, rounded down).
    pub fn radius(&self) -> usize {
        match self {
            Self::Square(r) | Self::Disk(r) => *r,
        }
    }

    /// Return `true` if the offset `(dx, dy)` from the center belongs to this SE.
    #[inline]
    pub fn contains(&self, dx: isize, dy: isize) -> bool {
        match self {
            Self::Square(r) => dx.unsigned_abs() <= *r && dy.unsigned_abs() <= *r,
            Self::Disk(r) => {
                let r2 = (*r * *r) as isize;
                dx * dx + dy * dy <= r2
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StructuringElement;

    /// `morph`'s own tests take the elements from `contains`.
    #[test]
    fn a_square_and_a_disk_hold_what_they_say() {
        for r in 0..5isize {
            let (square, disk) = (
                StructuringElement::Square(r as usize),
                StructuringElement::Disk(r as usize),
            );
            for (dx, dy) in (-6..=6).flat_map(|dy| (-6..=6).map(move |dx| (dx, dy))) {
                let at = format!("radius {r}, ({dx}, {dy})");
                assert_eq!(square.contains(dx, dy), dx.abs().max(dy.abs()) <= r, "{at}");
                assert_eq!(disk.contains(dx, dy), dx * dx + dy * dy <= r * r, "{at}");
            }
        }
    }
}
