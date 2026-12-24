//! From images of good parts to a list of defects.
//!
//! ```text
//! ShapeMatcher::find  →  ShapeMatch::model_frame_map  →  ReferenceModel::add
//!                                                     →  SurfaceInspector::inspect  →  blob_features
//! ```
//!
//! The parts are drawn: a plate with a hole and a slot, at another place and angle in each
//! image, with noise and a little change in brightness. One of them has a scratch and a stain.
//! The example fails if a defect is missed or a good part raises an alarm.
//!
//! ```text
//! cargo run --release -p vision-metrology --example surface_inspection
//! ```

use anyhow::{Context, Result, ensure};
use vision_metrology::prelude::*;

#[path = "common/plate.rs"]
mod plate;
use plate::photo;

/// Where the part lies in the first good image, with a margin.
const PART: Rect2f = Rect2f {
    x: 60.0,
    y: 60.0,
    width: 200.0,
    height: 140.0,
};

struct Station {
    matcher: ShapeMatcher,
    model: ShapeModel,
    crop: CropSpec,
}

impl Station {
    /// The part cut out of `image` as it lies in the first good image, and where the cut-out
    /// holds image data; `None` when there is no part.
    fn align(&mut self, image: &Image<u8>) -> Result<Option<(Image<u8>, Image<u8>)>> {
        let search = ShapeSearchConfig {
            min_score: Some(0.6),
            ..Default::default()
        };
        let found = self.matcher.find(image, &self.model, &search)?;
        let Some(part) = found.first() else {
            return Ok(None);
        };
        let map = part.model_frame_map(&self.crop)?;
        let (w, h) = self.crop.output_size()?;
        let (mut cut, mut valid) = (Image::zeros(w, h), Image::zeros(w, h));
        map.apply_with_mask(
            image.as_view(),
            cut.data_mut(),
            valid.data_mut(),
            Interp::Bilinear,
            BorderMode::Constant(0),
        )?;
        Ok(Some((cut, valid)))
    }
}

fn main() -> Result<()> {
    let pose = |k: u32| {
        let t = k as f32;
        (
            (160.0 + 9.0 * (t * 1.7).sin(), 130.0 + 7.0 * (t * 2.3).cos()),
            0.2 * (t * 0.9).sin(),
        )
    };
    let first = photo(0, (160.0, 130.0), 0.0, false);
    let mut station = Station {
        matcher: ShapeMatcher::new(),
        model: ShapeModelBuilder::new().build(&first, PART, &ShapeModelConfig::default())?,
        crop: CropSpec::new(PART, 1.0),
    };

    let (w, h) = station.crop.output_size()?;
    let mut reference = ReferenceModel::new(w, h)?;
    for k in 0..20 {
        let (at, angle) = pose(k);
        let (part, valid) = station
            .align(&photo(k, at, angle, false))?
            .context("a good part was not found")?;
        reference.add(&part, Some(valid.as_view()))?;
    }

    let limit = Some(Limit {
        absolute: 10.0,
        relative: 5.0,
    });
    let config = InspectConfig {
        bright: limit,
        dark: limit,
        ..Default::default()
    };
    let inspector = SurfaceInspector::new(&reference, &config)?;

    for (name, seed, defects, want) in
        [("a good part", 101, false, 0), ("a bad part", 102, true, 2)]
    {
        let (at, angle) = pose(seed);
        let (part, valid) = station
            .align(&photo(seed, at, angle, defects))?
            .context("the part was not found")?;
        let found = inspector.inspect(&part, Some(valid.as_view()))?;
        let marked = found.mask();
        let regions = label_components(&marked, Connectivity::C8);
        let list = blob_features(&regions, 8);
        println!("{name}: {} px judged, {} defects", found.judged, list.len());
        for d in &list {
            println!(
                "  {:4} px at ({:.0}, {:.0}), {:.0} by {:.0} px",
                d.pixel_count,
                d.centroid.x,
                d.centroid.y,
                d.min_area_rect.width,
                d.min_area_rect.height
            );
        }
        ensure!(list.len() == want, "{name}: expected {want} defects");
    }
    Ok(())
}
