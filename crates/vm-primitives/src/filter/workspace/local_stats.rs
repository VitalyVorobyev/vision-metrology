use crate::filter::local_stats::{LocalStats, run};
use crate::raster::{AsImageView, BorderMode, Error, ImageView, Pixel};

use super::FilterWorkspace;

impl FilterWorkspace {
    /// [`local_stats`](crate::filter::local_stats) with explicit `border`, writing into `dst`,
    /// whose images are resized.
    ///
    /// Allocates nothing once warmed up to the size of `src` and `radius`.
    ///
    /// # Errors
    /// As [`local_stats`](crate::filter::local_stats).
    pub fn local_stats_into<V: AsImageView>(
        &mut self,
        src: V,
        radius: usize,
        mask: Option<ImageView<'_, u8>>,
        border: BorderMode<V::Pixel>,
        dst: &mut LocalStats,
    ) -> Result<(), Error>
    where
        V::Pixel: Pixel,
    {
        let src = src.as_view();
        run(
            &src,
            mask.as_ref(),
            radius,
            border,
            &mut self.local_stats,
            dst,
        )
    }
}
