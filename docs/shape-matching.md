# Shape-based object detection

Locate a modelled contour in an image under translation, rotation and uniform
scale — robustly against occlusion, clutter and changes in illumination.

![Pads of a Raspberry Pi Pico 2 board, with a cross on the one that was missed](assets/showcase-shape-matching.png)

One pad is taught (cyan), and 42 of the 43 are found within 5 px of their labels, with none extra. The rose cross is the pad
that was missed. The labels are approximate, so the places are checked to 2 px. The score cutoff of 0.65 was chosen on this photo: at 0.70, 38 are found ([more](evidence/pcb.md#pcb-examples)).

```rust
use vision_metrology::matching::{
    ShapeMatcher, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::{Error, Image, Rect2f};

fn locate(reference: &Image<u8>, scene: &Image<u8>) -> Result<(), Error> {
    let roi = Rect2f { x: 420.0, y: 350.0, width: 420.0, height: 320.0 };
    let model = ShapeModelBuilder::new()
        .build(&reference.as_view(), roi, &ShapeModelConfig::default())?;

    let cfg = ShapeSearchConfig { min_score: Some(0.6), ..Default::default() };
    for m in ShapeMatcher::new().find(&scene.as_view(), &model, &cfg)? {
        println!("score {:.3} at {:?}, {:.1} deg", m.score, m.position, m.angle().to_degrees());
    }
    Ok(())
}
```

Run it on your own images:

```bash
cargo run --release -p vision-metrology --example shape_matching -- \
    --model-image ref.bmp --roi 420,350,420,320 --scene scene.bmp --out overlay.png
```

## What the score means

For a model point with unit gradient direction `tᵢ` placed at scene position
`pᵢ`, the term is `cᵢ = (R·tᵢ) · ĝ(pᵢ)`, where `ĝ` is the scene's unit gradient
direction and is **zero** wherever the gradient is weaker than
`ShapeSearchConfig::min_contrast`. The score is the mean over all `n` model
points.

Dividing by `n` — the full point count, not the number of points that
contributed — is what makes the score readable:

| Score | Meaning |
|-------|---------|
| ~1.0 | every model edge found a scene edge pointing the same way |
| ~0.7 | roughly 30 % of the contour is missing, occluded, or misoriented |
| ~0.0 | no agreement at all |

Because only *directions* are compared, the measure is unaffected by any
monotonic change in illumination: halving the contrast leaves the score alone
until edges fall below `min_contrast`.

On the image it was taught from, a model scores close to 1, however many edges the part has. A model
that was built and saved by 0.5.0 or older can score as low as 0.6 there, if the part has more edges than
`tuning.max_points`: its points hold directions averaged over several edges. Teach it again.

`ShapeMatch::support` counts the points that found any gradient at all. When
`support / point_count` is high but `score` is low, the scene has edges where
the model expects them but pointing the wrong way — the signature of a wrong
pose on a busy scene, or of the wrong `Polarity`.

## Choosing a polarity

| Mode | Score | Accepts |
|------|-------|---------|
| `Match` (default) | `(1/n) Σ cᵢ` | only the polarity the model was built with |
| `IgnoreGlobal` | `abs((1/n) Σ cᵢ)` | the object **or** its full contrast inversion |
| `IgnoreLocal` | `(1/n) Σ abs(cᵢ)` | each edge inverted independently |

Use `IgnoreGlobal` when the same part is imaged under inverted contrast —
bright-field versus dark-field illumination is the standard case. Use
`IgnoreLocal` sparingly: it scores a contour highly even when every second edge
is inverted, which no real object does, so it is the most prone to false
positives on cluttered scenes.

**Models built from geometry need a polarity-insensitive mode.** A contour or a
CAD outline records geometry, not photometry: nothing in a polyline says whether
the part is darker or brighter than its background, so `ShapeModel::from_polylines`
has to guess the normal's sign. Guessing wrong under `Polarity::Match` yields a
score near zero — a failure that looks like a bug. Build contour models with
`IgnoreLocal` or `IgnoreGlobal`; when a reference image exists, use
`ShapeModel::from_edgels` and keep `Match`.

## Getting a clean model

The single most effective knob is `ShapeModelConfig::min_contrast`, the gradient
floor a reference-image edge must clear to enter the model. It is a
`Contrast`, not a bare `f32`: `Contrast::Raw(v)` is `v` Scharr response units
on the input pixel scale (the default), while `Contrast::FractionOfRange(f)` resolves to `f · 16 · (max − min)` of the
image being processed, so the same number transfers between `u8`, `u16` and `f32` input, and
`Contrast::GrayLevels { levels, full_scale }` to `16 · levels · full_scale / 255`, for the full scale that you state. `ShapeSearchConfig::min_contrast`, which gates the *scene*
instead of the model, is the same type but needs no such tuning: keep it low. Its
default, `Raw(10.0)`, found the part at the right pose on 96% of the 342 images of a
[study](evidence/contrast.md), with models taught at a suitable floor. Use a fraction of
0.0025 to 0.04 for `u16` and `f32`.

On a low-relief part — a stamped metal surface, say — the edge detector's
automatic threshold also admits faint shading gradients. Those do not repeat
frame to frame, so they contribute nothing but noise and *dilute* the score,
because the sum is divided by the full point count. Raising `min_contrast` drops
them. Measured on 1280×1024 can-end frames, with everything else at its default:

| `min_contrast` | frames found | median score | lowest score |
|---|---|---|---|
| `Contrast::Raw(0.0)` (default) | 50 / 50 | 0.983 | 0.841 |
| `Contrast::Raw(200.0)` | 50 / 50 | 0.989 | 0.832 |
| `Contrast::Raw(400.0)` | 50 / 50 | 0.998 | **0.988** |

No value suits every part and light: in the same study no single value, in any of five units,
worked for teaching on 90% of the images. So choose it for each setup:

1. Teach a model and look at the points it keeps.
2. Raise the floor until the faint shading edges are gone and the outline is still whole.
   Keep the features that fix the rotation, but only those of [one rigid body](#parts-that-are-not-rigid).
3. Search other images of the same part and check the poses, the angle above all.

**A high score does not prove the pose.** On one nearly round part a floor of 300 left too
little to fix the rotation: 6 of 7 poses were wrong, at scores of 0.98 to 0.99. So ask the model
how well its edges fix the pose:

```rust
use vision_metrology::matching::ShapeModel;

fn check(model: &ShapeModel) {
    let held = model.constraint();
    if held.position < 4.0 {
        let along = held.weakest_direction.to_degrees();
        eprintln!("the position is loose along {along:.0}°: {:.1} points hold it", held.position);
    }
    if held.angle < 4.0 {
        eprintln!("the rotation means nothing: {:.1} points hold it", held.angle);
    }
}
```

An edge shows a motion across it and none along it. Each figure counts how many points, with their
edges square to the motion, would hold it as well, with the rotation and the scale free within the ranges
that are searched. A corner of one size is held. With a `scale_range` it is loose: larger and shifted, it lies
on the same two edges. On [photographs](evidence/matching.md#how-well-the-points-fix-the-pose),
59% of the matches of models whose position is held by less than 0.5 were in a wrong place, 6% from 1 to 4, and
under 1% above. The rotation of a disc is held by nothing, and that is right for a disc. A low figure is a
warning and not a proof: edges in one direction only count 0, and where they end can still place the part to
a pixel.

`ShapeMatch::constraint` gives the same figures for the edges found in the scene. When a cover
hides the end of a bar, the score only falls by the share of the outline that is hidden, while
`constraint.position` falls by half, and to nearly nothing when the scale is searched too.

Use `FractionOfRange` when the pixel type may change, and `Raw` otherwise.

Three further model knobs:

- **`tuning.max_points`** (default 512 per level) caps the model size. It sits in
  `ShapeModelTuning` with the other extraction-effort fields (`edge`, `pre_smooth`,
  `max_levels`, `min_points_per_level`). Decimation is always spatially uniform, and each point that is
  kept has the position and the direction of one edge point; keeping the strongest `n` points instead would
  concentrate the model on the highest-contrast part of the contour and break
  the `score ≈ 1 − occluded_fraction` reading.
- **`origin`** sets the reference point. The default — the level-0 centroid —
  minimises the model radius, hence the number of angle steps the search needs.
- **`reference_angle`** rotates the model frame onto the part's natural 0°, so a
  found `angle()` reads as that axis's orientation in the scene rather than as
  rotation away from however the part happened to sit at teach time — and a
  `model_frame_map` crop comes out canonically oriented. Nothing about which
  points enter the model changes. A match has two poses then: `pose` places the model frame,
  and `reference_pose` what you drew in the reference image, such as the objects of a
  [`MetrologyModel`](measure.md).

**A rectangle is the wrong shape for most parts.** On a round or L-shaped one the
ROI's corners sit on background, and the edges found there enter the model as
points no scene instance can ever match — every one of them diluting the score,
whose denominator is the model's own point count. `ShapeModelBuilder::build_with_mask`
takes an inclusion mask in level-0 coordinates and keeps only the points inside
it, at every pyramid level (each level's point is tested at the level-0 position
it was aggregated from, so a coarse level keeps the region you drew rather than
one blurred by successive decimations of the mask).

The effect is not only on the point count. On a synthetic disc with a bright
square parked in one ROI corner, masking the square out moves the default origin
from 14 px off the disc's centre to under 1 px — so `ShapeMatch::position` starts
reporting the feature rather than the feature plus its background.

## When instances are missing

The default reports one match. To request all instances, set `max_matches: None` in
Rust or use `ShapeSearchConfig(max_matches=None)` in Python.
Check `ShapeMatcher::truncated()` in Rust to see whether the candidate cap was hit.

**One part, one match.** A second pose on the edges of a better match is the same part, and is dropped.
`max_overlap`, 0.5 by default, is the share of its points that a match may have in common with a better one.
A match is also dropped when more than that share, and more than half, of the scene edges under it belong to
a better one. The facing edges of two packed parts have opposite gradients and are not taken for one edge.
Raise `max_overlap` when parts lie across each other and one is missing.

**Hidden parts and `min_score`.** A correct pose scores close to the visible share of the
outline: a part with 30% of it covered scores about 0.7. On synthetic shapes with 15% and 30%
covered, no correct pose scored more than 0.04 below that share. Set `min_score` a little below
the smallest visible share you want to find. The default, 0.5, admits a part that is almost
half hidden, and `None` sets no floor. An empty list means that nothing reached the floor: a
config that no search can use, such as a NaN, a range that ends before it starts or a `roi` of
negative size, is an error. NaN and infinite pixels hold no edge, so an image without a finite
pixel gives an empty list too.

**A model with few points on its coarsest level**, fewer than 24, can still miss a part
([evidence](evidence/matching.md#few-points-on-the-coarsest-level)). The search tries more positions
for it, unless you ask for one match and one scores 0.95 or more. With `max_matches: None` it always does,
which takes up to 1.8 times the work. A part can still be missing when several lie in one image, on fine lines
in 1 of 400 images, and a wrong pose of 0.95 or more is still returned in place of the part.

`ShapeModel::level_info` reports the number of points. A high `min_contrast` on fine lines is the usual cause,
so try a lower one first. Else build the model with a `tuning.max_levels` of one less than
`num_levels()`. That found both parts in all of 100 images where the default missed one in 12, at 10 to 25 times the
work.

The search tests the score before and after refinement. A marginal grid pose
may never reach refinement, and a refined pose can score lower. Compare
`Refinement::None` with the refined output and check distractors before lowering
the threshold.

To admit more grid poses while keeping the final cutoff, set
`cfg.tuning.proposal_min_score = Some(0.65)` and `cfg.min_score = Some(0.70)` in Rust.
In Python, pass `ShapeSearchConfig(min_score=0.70,
tuning=ShapeSearchTuning(proposal_min_score=0.65))`. The proposal value also
sets the base for `coarse_score_factor`. The final score is checked before
overlap suppression. Omitting the proposal value uses the final cutoff at
both stages. A proposal outside [0, min_score] is an error.

A lower threshold can increase work or crowd the candidate list. Check
truncation, missed targets and false positives on separate scenes. See the
[PCB comparison](evidence/pcb.md#pcb-examples).

Rotation and scale ranges set the initial search grid.
Local pyramid steps and refinement can move outside it. Check the returned
pose separately if you require strict limits. See the [pose comparison](evidence/pcb.md#pose-limits).

## Speed

`ShapeSearchTuning::greediness` controls early termination. At `0.0` the abort bound is provably
safe: it never rejects a pose that would have scored at least `min_score`, which
makes it the reference for tests. The default `0.9` is much faster and *can*
miss a match whose first-evaluated points are the occluded ones — which is why
model points are stored in a spatially stratified order, so that any prefix
samples the whole contour rather than one arc.

### Where the time goes

A full 360° `find` on a 1280×1024 scene takes a few milliseconds; tracked mode
(a small ROI plus an angle prior from the previous frame) is faster still. The
measured numbers are in [performance and accuracy](evidence/speed.md#speed).

Below the top pyramid level the gradient field is built **lazily, tile by
tile**, only where surviving candidates actually look — a full-frame fine-level
field, the most expensive single step, is never computed during a find. Tile
contents are bit-identical to a full build, so results do not depend on which
tiles happen to be materialised.

On heavily textured scenes the remaining cost is split between the exhaustive
coarse sweep and refining candidates that score well enough to escape the
greedy abort — that part is proportional to genuine structure in the scene.

`ShapeSearchTuning::max_candidates` (default 128) bounds how many coarse-level
candidates descend the pyramid. On a textured scene the cap can bite;
`ShapeMatcher::truncated()` reports when it did, which distinguishes "not
present" from "gave up". When these candidates lead to no match, the search tries a quarter
as many others, at most 32, which `truncated()` does not count. **An image without the part therefore takes a little longer**: 10% on average for
models with few points on the coarsest level and 2% for others with the default cap, and
[at most 63%](evidence/matching.md#few-points-on-the-coarsest-level).

### Several threads

A search runs on the thread that calls it. With the Cargo feature `rayon`, off by default,
`ShapeMatcher::with_threads(n)` makes a matcher with `n` threads of its own; in Python it is
`ShapeMatcher(config, threads=n)`, and the wheel has the feature. The npm package has no threads.
**The result is the same to the last bit for any number of threads.**

- **The slower the search, the more it helps.** On a circuit board with 43 pads four threads took
  64% off the time, on a cluttered scene 39%, on a clean one 30%, and a search around a known
  pose got 3% slower ([all scenes](evidence/speed.md#shape-matching-on-several-threads)). Beyond four
  threads, searches of a few milliseconds gain nothing more.
- **For many images, run one matcher without threads on each of your own threads.** Every core then
  works on an image of its own, and nothing waits.
- The threads belong to the matcher and sleep between searches. The matcher starts exactly as many as
  you ask for, so several such matchers, or one in each worker of a pool, add up to more threads than cores.

## Persisting a model

With the `serde` feature, a model built offline ships to the machine as an
opaque, version-gated document:

```rust
use vision_metrology::Error;
use vision_metrology::matching::ShapeModel;

fn round_trip(model: &ShapeModel) -> Result<ShapeModel, Error> {
    model.save("bracket.model")?;
    let loaded = ShapeModel::load("bracket.model")?; // refuses foreign documents

    let bytes = loaded.to_bytes()?;                  // for your own transport
    ShapeModel::from_bytes(&bytes)
}
```

The encoding is deliberately **not** documented: it is a private channel
between this crate's writer and its reader, and the only promise it makes is
that a document it cannot read is an error rather than a mis-read model.
Models saved by older releases still load (format 3 and later; the current
format is 6). A format-3 model stores no teach points, so it reports
`model.teach_point_count() == 0`, and `resample_at`/`estimate_scale_logpolar`
return an error rather than resampling from already-decimated points.

Python mirrors this as `model.save(path)` / `ShapeModel.load(path)`.

## Scale invariance: estimate, resample, verify

> **Experimental:** `vision_metrology::scale` may change in any minor release
> ([what that means](../crates/vision-metrology/README.md#experimental)).

`ShapeSearchConfig::scale_range` searches scale by discrete scan, and that
scan's cost is linear in how wide the range is — fine for a narrow band, the
wrong shape of cost when the true scale is only *approximately* known (a
segmentable part's own silhouette, or a coarse correlation) rather than
genuinely unknown. `vision_metrology::scale` (the `scale` feature) is the
other strategy: estimate the scale once, cheaply, then search a narrow band
around that estimate instead of a wide one.

```rust
use vision_metrology::matching::{ShapeMatch, ShapeModel};
use vision_metrology::scale::{ScaleHint, ScaleInvariantConfig, find_scale_invariant};
use vision_metrology::{Error, Image, Rect2f};

// `model` was taught at its own natural scale, default `scale_range = (1, 1)`.
fn locate_at_any_scale(
    model: &ShapeModel,
    scene: &Image<u8>,
    part_roi: Rect2f,
) -> Result<Vec<ShapeMatch>, Error> {
    find_scale_invariant(
        &scene.as_view(),
        model,
        ScaleHint::Roi(part_roi),           // or ScaleHint::Center(approx_center)
        &ScaleInvariantConfig::default(),
    )
}
```

`ScaleHint::Roi` estimates via `scale::estimate_scale_moments`
(segments the ROI, compares the blob's own outer radius to the model's — works on any
model). `ScaleHint::Center` estimates via
`scale::estimate_scale_logpolar` (log-polar ZNCC
correlation around an approximate centre; needs a model with stored teach points,
i.e. one built or saved by a release using format 4 or later). It ignores the inner quarter
of the part's radius, so a part whose strong edges all lie there, such as a hub with a faint
rim, needs `ScaleHint::Roi` or a `scale_range` instead. Either estimate
feeds `ShapeModel::resample_at`, which rebuilds
the model at that scale and pins its own `scale_range` to a narrow `(0.95, 1.05)` band — the
search that follows costs the same regardless of how far the true scale turned out to be
from 1.0. On a synthetic scene this is about 2.2–2.4× faster than a wide scan,
with identical found-rate and accuracy
([performance and accuracy](evidence/speed.md#speed)).

An estimator that finds nothing to measure returns `None`, and `find_scale_invariant` then an
empty list.

Call `estimate_scale_moments`/`estimate_scale_logpolar` and
`ShapeModel::resample_at`/`ShapeMatcher::find` directly instead of `find_scale_invariant`
for a `u16`/`f32` scene: the convenience wrapper is `u8`-only.

## Pose and coordinates

`ShapeMatch::reference_pose` is a `Similarity2f` that maps **reference-image coordinates
to scene coordinates**, with the model origin already baked in:

```text
reference_pose = Translation(position) ∘ sR ∘ Translation(−model.origin())
```

`ShapeMatch::pose` maps the model frame, that of `ShapeModel::model_geometry`. The two are the same
unless the model has a `reference_angle` or comes from `resample_at`.

So a fiducial or a measurement-ROI corner measured on the reference image maps
into the scene with `reference_pose * p`, no offset arithmetic. `position` is separately
available as the place the model's own reference point landed.

**Do not take `pose.isometry` alone**, without the scale. The refinement measures the scale even
where the search range is fixed at 1, and the scale acts about the image origin. Leaving it out
moves the part by `(1 − s)` times its distance from the origin of the reference image, about
0.25 px for a scale of 0.9997 at 800 px. For a rigid transform, build it from `position` and
`angle()`, less the `reference_angle`, about the model's origin:

```text
rigid = Translation(position) ∘ Rotation(angle() − reference_angle) ∘ Translation(−model.origin())
```

Positions are level-0 pixel centres, as everywhere in this library.

## Angle ranges are not wrapped

Give a range that crosses 180° without wrapping it: 170° to 190° is `(2.967, 3.316)` in radians.
A model of a full turn, which is the default, can be searched over any range of angles. A range
of a turn or more is every angle.

Otherwise the ranges of the model and of the search must overlap, in angle and in scale. A
single shared endpoint gives one grid value, and ranges that do not meet return no matches. For
example, a model taught at scale `(1, 1)` cannot search `(0.8, 0.9)`. Teach the wider range or
resample the model first. The angles of a narrower model must be written as in the model: one
taught over −30° to 30° is not found over 330° to 390°.

The final `ShapeMatch` angle wraps into `(−π, π]`.

## Refinement

| Mode | Cost | Accuracy |
|------|------|----------|
| `None` | free | ±0.5 px, ±½ angle step |
| `SingleFit` (default) | two to six passes over at most 256 model points | 0.01–0.05 px; up to 0.3 px in clutter |
| `LeastSquares` | seven or eight passes over the model | 0.02–0.05 px |

Both fit the pose to the scene's edges. The fit is correspondence-free: it samples the gradient magnitude at
`p − n`, `p` and `p + n` for each model point and fits a parabola to get the
signed distance to the true edge. There is no nearest-neighbour search and no
per-iteration allocation.

**A covered part, or one that leaves the frame.** The score reads only gradient directions,
so it hardly changes while the pose moves over the slope of an edge, 3 px or more to each
side. When a part of the model is hidden, the best-scoring grid pose can lie several pixels
from the edges. Both modes therefore first let each model point climb the gradient along its
normal, up to 8 px, to the nearest edge, and fit the pose to those edges. `LeastSquares`
continues from that pose with a reach of 1 px, so points on hidden edges drop out.
`SingleFit` returns the pose it reached there, so clutter that touches the outline can pull it
by up to 0.3 px. Where a brightness step runs 2 to 6 px outside the outline, or the image is
blurred by σ 3 px, its median error is about 0.035 px. Use `LeastSquares` where that matters. When too few edges are visible to fit a pose, it interpolates the peak of the
score instead, to 0.1–0.3 px. The pose on the edges can score lower than the one the search found, by up to 0.3 with 30%
of the outline hidden: see [`min_score`](#when-instances-are-missing).

A long thin bar with one end covered stays ambiguous. Its sides do not show where it is along
its length, and the end of the cover can pass for the end of a shorter bar. The position can
then be off by several pixels along the bar and the scale by up to 10%, at a score above 0.95.
Refinement does not start from a scale further than 10% outside the search range. Teach such a
part with a feature near its middle, or check its length after the match.

Edges closer than about 3 px to the frame are not used to fit the pose, because the gradient there
is computed partly from pixels outside the image. If two similar edges run a few pixels apart, the
search may settle on either one, and refinement keeps the one it is closer to.

Rank deficiency is expected, not exceptional. A circular part has radial
normals, so `cross(vᵢ, nᵢ) = 0` everywhere and its rotation is genuinely
unobservable — a circle has no orientation. The solver leaves out every motion
that would move the edges by less than 1% of its own size, and solves for the
rest: a disc keeps the grid's angle and still gets its position and scale.

Both modes measure the scale, also with a fixed scale range such as `(1, 1)`: a part that is
1% larger than the model reads 1.01.

## Parts that are not rigid

A pose describes one rigid body. If the model holds two that turn against each other, such as a
tab on a panel, the pose follows one of them or lies between them, and does not say which. **Teach
one body alone**, with a mask that leaves the other out, and give each body its own model. On
[can ends](evidence/matching.md#real-data-how-accurate-the-poses-are) in the dark field, models that
held both gave a pose over 1° off the panel in 157 of 855 searches. With the tab masked out none
did, and the angle was right to about 0.1°. Without a mask it depends on the part you teach:
- The body you want must hold the rotation: long edges, far from the point the other turns about.
- Few signs show a wrong pose. `SingleFit` and `LeastSquares` differed by over 0.5° on 44 of the
  157, and the score was over 0.05 below the usual on 22.

## Checking poses on your own data

`examples/pose_audit` runs a model over a directory of frames and checks every recovered
pose against an independent algorithm: corrmatch's masked ZNCC of the pose-warped
reference against the scene. A wrong angle or a small offset lowers it clearly. Results on
an industrial dataset, inverted illumination included, are in
[matching on can ends](evidence/matching.md).

## Next: measuring the located part

A `ShapeMatch::reference_pose` is a fixture. [`measure`](measure.md) applies calipers at
that pose and fits the result — `find → pose → apply → Fit + residuals`.

## Reference

Steger, *Similarity Measures for Occlusion, Clutter, and Illumination Invariant
Object Recognition*, DAGM 2001.
