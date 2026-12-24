//! One region of a label map, cut out with some room around it.

use vm_primitives::{Image, Rect2f};

use super::LabelMap;

/// The rows and columns around a region, which may reach past the image.
pub(super) struct Window {
    /// Image coordinates of the window's first pixel.
    pub(super) x: isize,
    pub(super) y: isize,
    pub(super) w: usize,
    pub(super) h: usize,
}

impl Window {
    /// The box of a region with `pad` more pixels on every side.
    pub(super) fn around(bbox: &Rect2f, pad: usize) -> Self {
        Self {
            x: bbox.x as isize - pad as isize,
            y: bbox.y as isize - pad as isize,
            w: bbox.width as usize + 2 * pad,
            h: bbox.height as usize + 2 * pad,
        }
    }

    /// The part of the window inside an image of `w` by `h` pixels.
    pub(super) fn inside(self, w: usize, h: usize) -> Self {
        let (x, y) = (self.x.max(0), self.y.max(0));
        Self {
            x,
            y,
            w: ((self.x + self.w as isize).min(w as isize) - x) as usize,
            h: ((self.y + self.h as isize).min(h as isize) - y) as usize,
        }
    }

    /// 255 where `test` holds for the label, with label 0 outside the image.
    pub(super) fn mask(&self, labels: &LabelMap, test: impl Fn(u32) -> bool) -> Image<u8> {
        let mut out = Vec::new();
        self.mask_into(labels, test, &mut out);
        Image::from_vec(self.w, self.h, out).expect("one value per pixel")
    }

    /// [`mask`](Self::mask) into a buffer that is used again.
    pub(super) fn mask_into(
        &self,
        labels: &LabelMap,
        test: impl Fn(u32) -> bool,
        out: &mut Vec<u8>,
    ) {
        let (w, h) = (labels.width() as isize, labels.height() as isize);
        let data = labels.labels().data();
        out.clear();
        for y in self.y..self.y + self.h as isize {
            out.extend((self.x..self.x + self.w as isize).map(|x| {
                let inside = (0..w).contains(&x) && (0..h).contains(&y);
                let label = if inside {
                    data[(y * w + x) as usize]
                } else {
                    0
                };
                if test(label) { 255 } else { 0 }
            }));
        }
    }
}
