/// Which neighbours of a pixel are connected to it.
///
/// Labelling, contour tracing and region boundaries all take it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Connectivity {
    /// The 4 neighbours that share an edge with the pixel: left, right, above and below.
    C4,
    /// Those and the 4 diagonal neighbours.
    ///
    /// Recommended for tracing edges, where a diagonal edge under [`C4`](Self::C4) breaks
    /// into single pixels.
    C8,
}
