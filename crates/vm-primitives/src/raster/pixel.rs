//! The scalar pixel types this library reads.
//!
//! [`Pixel`] gives each algorithm a single generic entry point instead of one
//! per pixel type (`detect_u8`, `detect_u16`, `detect_f32`), which would
//! triplicate the public surface, the docs and the tests. Monomorphisation emits
//! a specialised copy per type.
//!
//! The trait is **sealed**: only `u8`, `u16` and `f32` implement it, and only
//! this crate can add more. That keeps adding a pixel type a non-breaking
//! change for downstream crates.
//!
//! ## What is deliberately *not* here
//!
//! There is no `FULL_SCALE` constant. `u8` and `u16` have an obvious full scale,
//! but an `f32` image in this library carries whatever numeric range its
//! producer chose — [`to_f32`](Pixel::to_f32) on a `u8` yields `0.0..=255.0`,
//! while a caller's own `f32` buffer may be `0.0..=1.0`. Thresholds therefore
//! stay absolute and documented per config field rather than being silently
//! rescaled.

mod sealed {
    use core::ops::Add;

    /// The crate-private half of [`Pixel`](super::Pixel): it seals the trait
    /// against downstream implementations and carries the accumulator
    /// arithmetic the pyramid and the 1-D detector use. Nothing here is part
    /// of the public contract. Generic code bounded by `P: Pixel` calls these
    /// without importing anything.
    pub trait Sealed: Sized {
        /// Accumulator wide enough to sum a 2×2 block of this type without loss.
        ///
        /// `u32` for both integer types (`4 × u16::MAX` fits comfortably), `f32`
        /// for `f32` — which keeps float summation order and rounding identical
        /// to a hand-written `a + b + c + d`.
        type Acc: Copy + Add<Output = Self::Acc>;

        /// Widen for accumulation.
        fn to_acc(self) -> Self::Acc;

        /// Exact `f32` value of an accumulator.
        fn acc_to_f32(a: Self::Acc) -> f32;

        /// Borrow `s` as `&[f32]` when `Self` *is* `f32`, else `None`.
        ///
        /// Lets generic code skip the widening copy on the one type that needs
        /// none. Callers must treat `None` as "copy through `Pixel::to_f32`",
        /// never as an error.
        fn as_f32_slice(s: &[Self]) -> Option<&[f32]>;

        /// How many values an integer type has, from 0 up; `None` for `f32`.
        const LEVELS: Option<usize>;

        /// The value as a table index; 0 for `f32`, which has no table.
        fn level(self) -> usize;

        /// As [`from_f32_sat`](super::Pixel::from_f32_sat), from an `f64`.
        fn from_f64_sat(v: f64) -> Self;

        // Pixel arithmetic, saturating at the ends of an integer type. In `f32` a NaN
        // operand gives NaN, also for the smaller and the larger of two values.
        fn plus(self, o: Self) -> Self;
        fn minus(self, o: Self) -> Self;
        fn times(self, o: Self) -> Self;
        fn distance(self, o: Self) -> Self;
        fn smaller(self, o: Self) -> Self;
        fn larger(self, o: Self) -> Self;
    }

    /// The arithmetic half of [`Sealed`] for an unsigned integer type.
    macro_rules! integer_arithmetic {
        ($t:ty) => {
            const LEVELS: Option<usize> = Some(<$t>::MAX as usize + 1);

            #[inline]
            fn level(self) -> usize {
                usize::from(self)
            }

            #[inline]
            fn from_f64_sat(v: f64) -> Self {
                v.round() as $t
            }

            #[inline]
            fn plus(self, o: Self) -> Self {
                self.saturating_add(o)
            }

            #[inline]
            fn minus(self, o: Self) -> Self {
                self.saturating_sub(o)
            }

            #[inline]
            fn times(self, o: Self) -> Self {
                self.saturating_mul(o)
            }

            #[inline]
            fn distance(self, o: Self) -> Self {
                self.abs_diff(o)
            }

            #[inline]
            fn smaller(self, o: Self) -> Self {
                Ord::min(self, o)
            }

            #[inline]
            fn larger(self, o: Self) -> Self {
                Ord::max(self, o)
            }
        };
    }

    impl Sealed for u8 {
        integer_arithmetic!(u8);

        type Acc = u32;

        #[inline]
        fn to_acc(self) -> u32 {
            u32::from(self)
        }

        #[inline]
        fn acc_to_f32(a: u32) -> f32 {
            a as f32
        }

        #[inline]
        fn as_f32_slice(_: &[Self]) -> Option<&[f32]> {
            None
        }
    }

    impl Sealed for u16 {
        integer_arithmetic!(u16);

        type Acc = u32;

        #[inline]
        fn to_acc(self) -> u32 {
            u32::from(self)
        }

        #[inline]
        fn acc_to_f32(a: u32) -> f32 {
            a as f32
        }

        #[inline]
        fn as_f32_slice(_: &[Self]) -> Option<&[f32]> {
            None
        }
    }

    impl Sealed for f32 {
        const LEVELS: Option<usize> = None;

        #[inline]
        fn level(self) -> usize {
            0
        }

        #[inline]
        fn from_f64_sat(v: f64) -> Self {
            v as f32
        }

        #[inline]
        fn plus(self, o: Self) -> Self {
            self + o
        }

        #[inline]
        fn minus(self, o: Self) -> Self {
            self - o
        }

        #[inline]
        fn times(self, o: Self) -> Self {
            self * o
        }

        #[inline]
        fn distance(self, o: Self) -> Self {
            (self - o).abs()
        }

        #[inline]
        fn smaller(self, o: Self) -> Self {
            if self < o || self.is_nan() { self } else { o }
        }

        #[inline]
        fn larger(self, o: Self) -> Self {
            if self > o || self.is_nan() { self } else { o }
        }

        type Acc = f32;

        #[inline]
        fn to_acc(self) -> f32 {
            self
        }

        #[inline]
        fn acc_to_f32(a: f32) -> f32 {
            a
        }

        #[inline]
        fn as_f32_slice(s: &[Self]) -> Option<&[f32]> {
            Some(s)
        }
    }
}

/// A scalar pixel type: `u8`, `u16` or `f32`.
///
/// Implemented for exactly those three and sealed against others. Generic
/// algorithms take `&ImageView<'_, P>` where `P: Pixel`.
///
/// # Example
/// ```
/// use vm_primitives::Pixel;
///
/// fn mean<P: Pixel>(px: &[P]) -> f32 {
///     px.iter().map(|p| p.to_f32()).sum::<f32>() / px.len() as f32
/// }
///
/// assert_eq!(mean(&[0u8, 255]), 127.5);
/// assert_eq!(mean(&[0u16, 100]), 50.0);
/// assert_eq!(mean(&[1.0f32, 2.0]), 1.5);
/// ```
pub trait Pixel: sealed::Sealed + Copy + Default + PartialOrd + core::fmt::Debug + 'static {
    /// The additive identity, for clearing scratch buffers generically.
    const ZERO: Self;

    /// Value as `f32`. Exact for all three types.
    fn to_f32(self) -> f32;

    /// Nearest representable value of `v`, saturating at the type's range.
    ///
    /// Integer types round half-away-from-zero and clamp; `f32` is the
    /// identity. `NaN` maps to [`ZERO`](Pixel::ZERO) for the integer types,
    /// which is what Rust's `as` conversion already does.
    fn from_f32_sat(v: f32) -> Self;
}

impl Pixel for u8 {
    const ZERO: Self = 0;

    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }

    #[inline]
    fn from_f32_sat(v: f32) -> Self {
        // `as` saturates at the integer bounds and maps NaN to 0 since Rust 1.45.
        v.round() as u8
    }
}

impl Pixel for u16 {
    const ZERO: Self = 0;

    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }

    #[inline]
    fn from_f32_sat(v: f32) -> Self {
        v.round() as u16
    }
}

impl Pixel for f32 {
    const ZERO: Self = 0.0;

    #[inline]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline]
    fn from_f32_sat(v: f32) -> Self {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::Pixel;
    use super::sealed::Sealed;

    /// `Acc` must hold the largest 2x2 sum each type can produce.
    #[test]
    fn accumulator_holds_a_full_2x2_block() {
        let s = (0..4).fold(0u32, |a, _| a + u8::MAX.to_acc());
        assert_eq!(s, 1020);
        let s = (0..4).fold(0u32, |a, _| a + u16::MAX.to_acc());
        assert_eq!(s, 262_140);
        assert_eq!(u16::acc_to_f32(s), 262_140.0);
    }

    #[test]
    fn from_f32_saturates_and_rounds() {
        assert_eq!(u8::from_f32_sat(-5.0), 0);
        assert_eq!(u8::from_f32_sat(300.0), 255);
        assert_eq!(u8::from_f32_sat(2.5), 3);
        assert_eq!(u8::from_f32_sat(f32::NAN), 0);
        assert_eq!(u16::from_f32_sat(70_000.0), 65535);
        assert_eq!(f32::from_f32_sat(1.25), 1.25);
    }

    /// Only `f32` may claim the zero-copy path; the others must force a widen.
    #[test]
    fn only_f32_borrows_as_f32() {
        assert!(u8::as_f32_slice(&[1u8, 2]).is_none());
        assert!(u16::as_f32_slice(&[1u16, 2]).is_none());
        assert_eq!(f32::as_f32_slice(&[1.5f32, 2.5]), Some(&[1.5f32, 2.5][..]));
    }

    #[test]
    fn round_trips_through_f32() {
        for v in [0u8, 1, 127, 128, 254, 255] {
            assert_eq!(u8::from_f32_sat(v.to_f32()), v);
        }
        for v in [0u16, 1, 32767, 65535] {
            assert_eq!(u16::from_f32_sat(v.to_f32()), v);
        }
    }
}
