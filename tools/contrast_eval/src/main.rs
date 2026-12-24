//! Which unit of gradient threshold transfers between images? See README.md for the
//! question, the decision rule and the splits.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use vision_metrology::Image;
use vm_primitives::SmoothKind;

mod hpatches;
mod parts;
mod units;

/// What is changed before the evaluation.
#[derive(Clone, Copy, Debug)]
pub enum Variant {
    Plain,
    Blur1,
    Blur2,
    /// The edge detector and the matcher without their binomial smoothing.
    NoSmooth,
    /// `ShapeModelTuning::pre_smooth = Binomial121`.
    PyramidSmooth,
    U16,
    F32,
}

impl Variant {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "plain" => Self::Plain,
            "blur1" => Self::Blur1,
            "blur2" => Self::Blur2,
            "no-smooth" => Self::NoSmooth,
            "pyramid-smooth" => Self::PyramidSmooth,
            "u16" => Self::U16,
            "f32" => Self::F32,
            _ => bail!("unknown variant {s}"),
        })
    }

    pub fn apply(self, img: &Image<u8>) -> Image<u8> {
        let sigma = match self {
            Self::Blur1 => 1.0,
            Self::Blur2 => 2.0,
            _ => return img.clone(),
        };
        let b = vm_primitives::filter::gaussian(img, sigma).expect("a valid sigma");
        let data = b
            .data()
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        Image::from_vec(img.width(), img.height(), data).expect("same size")
    }
}

pub fn load(path: &Path) -> Result<Image<u8>> {
    let img = image::open(path).context("opening an image")?.to_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok(Image::from_vec(w, h, img.into_raw())?)
}

/// FNV-1a with a final mix: a fixed, platform-independent order of the parts.
pub fn hash(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in "contrast-eval-v1|".bytes().chain(s.bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// 30% of the part ids are dev. The same id is on one side in every condition, so the
/// images of one part under several lights never straddle the split.
pub fn side(part: &str) -> &'static str {
    if hash(part) % 100 < 30 { "dev" } else { "test" }
}

/// `f` over `items` on a few threads, results in order.
pub fn parallel<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|s| {
        let work = || {
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(i) else {
                    return done;
                };
                done.push((i, f(item)));
            }
        };
        let hs: Vec<_> = (0..workers).map(|_| s.spawn(work)).collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("worker"))
            .collect()
    });
    out.sort_by_key(|r| r.0);
    out.into_iter().map(|r| r.1).collect()
}

/// Cost of each statistic on one image, as a multiple of the min/max pass of today.
fn cost(path: &Path) -> Result<()> {
    let img = load(path)?;
    let px = img.data();
    let mut sink = 0.0f32;
    let mut best = [f64::MAX; 5];
    let config = vm_primitives::Edge2DConfig {
        hysteresis: vm_primitives::Hysteresis::Manual {
            low: f32::MAX,
            high: f32::MAX,
        },
        ..Default::default()
    };
    let mut det = vm_primitives::Edge2DDetector::new();
    let mut field = vm_primitives::DirectionField::new();
    for _ in 0..40 {
        let mut time = |k: usize, f: &mut dyn FnMut() -> f32| {
            let t = Instant::now();
            sink += std::hint::black_box(f());
            best[k] = best[k].min(t.elapsed().as_secs_f64() * 1e3);
        };
        time(0, &mut || {
            // The library's own min/max pass.
            vision_metrology::matching::Contrast::FractionOfRange(0.1).resolve_for(&img)
        });
        time(1, &mut || {
            let mut h = [0u32; 256];
            px.iter().for_each(|&v| h[usize::from(v)] += 1);
            let at = |q: f64| {
                let mut left = (q * px.len() as f64) as i64;
                h.iter()
                    .position(|&c| {
                        left -= i64::from(c);
                        left < 0
                    })
                    .unwrap_or(255)
            };
            (at(0.999) - at(0.001)) as f32
        });
        time(2, &mut || {
            let mut v: Vec<f32> = px.iter().map(|&p| f32::from(p)).collect();
            units::quantile(&mut v, 0.999) - units::quantile(&mut v, 0.001)
        });
        time(3, &mut || {
            field.build(&img, SmoothKind::Binomial3, 0.0).expect("a valid setting");
            let mut v = field.mag().to_vec();
            units::quantile(&mut v, 0.99)
        });
        time(4, &mut || det.detect(&img, &config).unwrap().len() as f32);
    }
    let names = [
        "min/max (today)",
        "percentile range, u8 histogram",
        "percentile range, f32 selection",
        "gradient percentile",
        "(edge detector, for scale)",
    ];
    println!("{}x{}, best of 40, {sink:.0}", img.width(), img.height());
    for (n, b) in names.iter().zip(best) {
        println!("{n:34} {b:7.3} ms  {:5.1}x", b / best[0]);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let need = |name: &str| opt(name).with_context(|| format!("{name} is required"));
    let workers = opt("--workers").map_or(Ok(4), |v| v.parse())?;
    let variant = Variant::parse(&opt("--variant").unwrap_or("plain".into()))?;
    let split = || -> Result<&'static str> {
        match need("--split")?.as_str() {
            "dev" => Ok("dev"),
            "test" => Ok("test"),
            s => bail!("unknown split {s}"),
        }
    };
    let json = match args.first().map(String::as_str) {
        Some("cost") => return cost(&PathBuf::from(need("--image")?)),
        Some("parts") => {
            let text = std::fs::read_to_string(need("--manifest")?)?;
            let mut manifest: parts::Manifest = serde_json::from_str(&text)?;
            if let Some(sets) = opt("--sets") {
                manifest.conditions.retain(|c| sets.contains(&c.set));
            }
            let cap = opt("--cap").map(|v| v.parse()).transpose()?;
            serde_json::to_string(&parts::run(&manifest, split()?, variant, cap, workers)?)?
        }
        Some("hpatches") => {
            let ids: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(need("--ids")?)?)?;
            let ids: Vec<String> = serde_json::from_value(ids[split()?].clone())?;
            let root = PathBuf::from(need("--root")?);
            let floor = opt("--scene-floor").map(|v| v.parse()).transpose()?;
            let rows = parallel(&ids, workers, |id| {
                hpatches::sequence(&root.join(id), id, variant, floor)
            });
            let rows: Vec<_> = rows
                .into_iter()
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect();
            serde_json::to_string(&rows)?
        }
        _ => bail!("usage: contrast_eval parts|hpatches|cost [options]; see README.md"),
    };
    std::fs::write(need("--out")?, json)?;
    Ok(())
}
