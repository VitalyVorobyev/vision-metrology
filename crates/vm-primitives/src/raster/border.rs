/// Border replication strategy used when sampling outside image bounds.
///
/// Applies to both 1-D convolution helpers and 2-D sampling functions.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum BorderMode<T> {
    /// Replicate the nearest edge pixel for out-of-bounds coordinates.
    Clamp,
    /// Fill out-of-bounds coordinates with a constant value `T`.
    Constant(T),
    /// Mirror-reflect around the boundary without repeating edge pixels
    /// (gfx-rs / OpenCV BORDER_REFLECT_101 convention).
    ///
    /// For a 1-D buffer `[a, b, c, d]` the virtual sequence is
    /// `… c b a b c d c b …`.
    Reflect101,
}

impl<T> Default for BorderMode<T> {
    #[inline]
    fn default() -> Self {
        Self::Clamp
    }
}

impl<T> BorderMode<T> {
    /// Transform the constant fill value, leaving `Clamp` and `Reflect101` unchanged.
    #[inline]
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> BorderMode<U> {
        match self {
            BorderMode::Clamp => BorderMode::Clamp,
            BorderMode::Constant(v) => BorderMode::Constant(f(v)),
            BorderMode::Reflect101 => BorderMode::Reflect101,
        }
    }
}

/// Map a possibly out-of-bounds index `i` into `[0, len)` using `mode`.
///
/// Returns `None` when `mode` is `Constant` (the constant value should be
/// used directly) or when `len == 0`.
pub(crate) fn map_index<T>(i: isize, len: usize, mode: &BorderMode<T>) -> Option<usize> {
    match mode {
        BorderMode::Constant(_) => None,
        BorderMode::Clamp => {
            if len == 0 {
                return None;
            }
            if i < 0 {
                Some(0)
            } else {
                let idx = i as usize;
                Some(idx.min(len - 1))
            }
        }
        BorderMode::Reflect101 => {
            if len == 0 {
                return None;
            }
            if len == 1 {
                return Some(0);
            }

            let period = (2 * len - 2) as isize;
            let r = i.rem_euclid(period) as usize;
            if r < len {
                Some(r)
            } else {
                Some((2 * len - 2) - r)
            }
        }
    }
}

/// Map an index `i` into `[0, len)` using `mode`: returns `Some(i)` when already in
/// bounds, otherwise delegates to [`map_index`].
#[inline]
pub(crate) fn resolve_index<T>(i: isize, len: usize, mode: &BorderMode<T>) -> Option<usize> {
    if i >= 0 && (i as usize) < len {
        Some(i as usize)
    } else {
        map_index(i, len, mode)
    }
}
