//! The comparison with a learned reference.

use vision_metrology::surface::{InspectConfig, Limit, ReferenceModel, SurfaceInspector};
use vision_metrology::{Error, Image, Pixel};

use crate::relations::*;
use crate::scenes::PART;

const DRAWN: Claim = No("the scene is drawn anew at each size, on other pixels");

/// A reference with the scene as its mean and one grey level as its spread. The inspected image
/// is the scene with its darker pixels 30 levels up.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                          scene  reach run                    shift  scale  turn   gain   offset depth  stride tiny   poison
    OnImage("surface::ReferenceModel",         &PART, 1, spread,                  [Exact, DRAWN, Exact, Exact, Exact, Exact, Exact, Exact, Exact]),
    OnImage("surface::SurfaceInspector",       &PART, 1, deviation,               [Exact, DRAWN, Exact, Exact, Exact, Exact, Exact, Exact, Exact]),
    OnImage("surface::SurfaceInspector (mask)", &PART, 1, marks,                  [Exact, DRAWN, Exact, Exact, Exact, Exact, Exact, Exact, Exact]),
];

fn learn(i: &Raster, f: &Frame) -> Result<ReferenceModel, Error> {
    let mut model = ReferenceModel::new(i.w, i.h)?;
    on_any_depth!(i, |v| {
        model.add(v, None)?;
        for step in [f.gain as f32, -f.gain as f32] {
            let one = Image::from_fn(i.w, i.h, |x, y| {
                v.get(x, y).expect("inside").to_f32() + step
            });
            model.add(&one, None)?;
        }
    });
    Ok(model)
}

fn inspect(i: &Raster, f: &Frame) -> Result<vision_metrology::surface::Inspection, Error> {
    let limit = Some(Limit {
        absolute: 12.5 * f.gain as f32,
        relative: 4.0,
    });
    let cfg = InspectConfig {
        bright: limit,
        dark: limit,
        shift_tolerance: 1.0,
        ..Default::default()
    };
    let mut inspector = SurfaceInspector::new(&learn(i, f)?, &cfg)?;
    let (level, step) = ((60.0 * f.gain + f.offset) as f32, 30.0 * f.gain as f32);
    on_any_depth!(i, |v| {
        let lit = Image::from_fn(i.w, i.h, |x, y| {
            let v = v.get(x, y).expect("inside").to_f32();
            if v < level { v + step } else { v }
        });
        inspector.inspect(&lit, None)
    })
}

fn spread(i: &Raster, f: &Frame) -> Reading {
    learn(i, f).map_or_else(Reading::refused, |m| {
        Reading::field(&m.spread(), Unit::Contrast)
    })
}
fn deviation(i: &Raster, f: &Frame) -> Reading {
    inspect(i, f).map_or_else(Reading::refused, |o| {
        Reading::field(&o.deviation, Unit::Contrast)
    })
}
fn marks(i: &Raster, f: &Frame) -> Reading {
    inspect(i, f).map_or_else(Reading::refused, |o| Reading::field(&o.mask(), Unit::Plain))
}

#[test]
fn the_table_holds() {
    image_table(TABLE);
}
