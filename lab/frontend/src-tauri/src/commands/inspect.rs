//! `recipes_run` and `image_check`: mirrors `lab/backend/src/vm_lab/inspection.py`.
//!
//! One frame inspected with a recipe: find the parts, measure the objects of each, compute the
//! dimensions, and compare them with their limits. Every number and every verdict of a
//! dimension comes from the library; what is decided here is what a part's verdict is made of.

use std::collections::HashMap;
use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};
use vision_metrology::fit::{Fit, FitStatus};
use vision_metrology::matching::ShapeMatch;
use vision_metrology::measure::MetrologyFit;
use vision_metrology::measure::diagnostics::{ObjectTrace, explain_model};
use vision_metrology::relate::{
    self, GapReference, Measured, circle_circle_distance, concentricity, diameter,
    line_circle_distance, line_line_angle, point_line_distance, point_point_distance,
};
use vm_primitives::{Circle2f, Image, Line2f};

use super::find::{find_in, to_match_out};
use super::measure::{
    Metric, fit_from, fit_on_plane, measured_overlay, metrology_model, pose_from, resolve_metric,
};
use crate::error::{AppError, AppResult, not_found};
use crate::recipe::{
    DimensionIn, DimensionKind, GapReferenceIn, GapWidthIn, ImageLimitsIn, RecipeIn, Unit,
};
use crate::state::AppState;
use crate::types::{FindRequest, MatchOut, MeasureObjectIn, OverlayPrimitiveOut};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeRunRequest {
    pub image_ids: Vec<String>,
    /// Refuse to run any other version of the recipe, for a run in several requests.
    #[serde(default)]
    pub version: Option<u32>,
    /// Also return what to draw over the image.
    #[serde(default)]
    pub overlay: bool,
}

/// `check_image` over the frame, for 8-bit levels.
#[derive(Debug, Clone, Serialize)]
pub struct ImageCheckOut {
    pub clipped_dark: f32,
    pub clipped_bright: f32,
    pub mean: f32,
    pub percentile_1: f32,
    pub median: f32,
    pub percentile_99: f32,
    pub sharpness: Option<f32>,
}

/// How well the fit of one object of a dimension is supported.
#[derive(Debug, Clone, Serialize)]
pub struct OperandFitOut {
    pub object: String,
    /// Calipers whose edge the fit used.
    pub n_used: usize,
    pub n_calipers: usize,
    /// Of the distances of these edges from the fit, in the unit of the recipe.
    pub rms: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DimensionResultOut {
    pub name: String,
    pub kind: DimensionKind,
    pub unit: &'static str,
    pub nominal: f64,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub k: f64,
    pub allowance: f64,
    pub value: Option<f64>,
    /// From the scatter of the edges, without the allowance.
    pub sigma: Option<f64>,
    /// Of its one or two objects; empty where it was not measured.
    pub fits: Vec<OperandFitOut>,
    /// `pass`, `fail`, `uncertain` or `not_measured`.
    pub verdict: &'static str,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectedPartOut {
    /// From 0, left to right.
    pub index: usize,
    /// `pass`, `fail`, `uncertain`, `not_found` or `error`.
    pub verdict: &'static str,
    /// Why the part is uncertain, whatever its dimensions say.
    pub reason: Option<String>,
    pub pose: Option<MatchOut>,
    pub dimensions: Vec<DimensionResultOut>,
    /// Ids are `part-<index>-object-<index>`.
    pub overlay: Vec<OverlayPrimitiveOut>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectedFrameOut {
    pub image_id: String,
    pub filename: String,
    /// Why the frame could not be inspected at all.
    pub error: Option<String>,
    pub warnings: Vec<&'static str>,
    pub check: Option<ImageCheckOut>,
    /// At least `parts_per_frame`.
    pub parts: Vec<InspectedPartOut>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeRunResponse {
    pub recipe_id: String,
    pub name: String,
    pub version: u32,
    pub unit: Unit,
    pub frames: Vec<InspectedFrameOut>,
}

fn check(image: &Image<u8>) -> AppResult<ImageCheckOut> {
    let c = vm_primitives::check_image(image, [0.0, 255.0], None)?;
    Ok(ImageCheckOut {
        clipped_dark: c.clipped_dark,
        clipped_bright: c.clipped_bright,
        mean: c.mean,
        percentile_1: c.percentile_1,
        median: c.median,
        percentile_99: c.percentile_99,
        sharpness: c.sharpness,
    })
}

/// Exposure and sharpness, to set a recipe's image limits from a good frame.
pub fn image_check(state: &AppState, image_id: &str) -> AppResult<ImageCheckOut> {
    check(&*state.decoded(image_id)?)
}

fn image_warnings(check: &ImageCheckOut, limits: &ImageLimitsIn) -> Vec<&'static str> {
    let above = |value: f32, limit: Option<f32>| limit.is_some_and(|limit| value > limit);
    let below = |value: f32, limit: Option<f32>| limit.is_some_and(|limit| value < limit);
    [
        (
            "clipped_dark",
            above(check.clipped_dark, limits.max_clipped),
        ),
        (
            "clipped_bright",
            above(check.clipped_bright, limits.max_clipped),
        ),
        ("too_dark", below(check.percentile_99, limits.min_level)),
        // An image of one value has no sharpness, and nothing in it is sharp.
        (
            "blurred",
            below(check.sharpness.unwrap_or(0.0), limits.min_sharpness),
        ),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect()
}

/// The fit a dimension is computed from, in the unit of the recipe.
enum Feature {
    Circle(Fit<Circle2f>),
    Line(Fit<Line2f>),
}

/// The feature, or why it was not measured.
type Features = HashMap<String, Result<Feature, String>>;

fn feature(
    obj: &MeasureObjectIn,
    trace: &ObjectTrace,
    metric: Option<&Metric>,
    min_used: f64,
) -> Result<Feature, String> {
    let label = obj.label.as_deref().unwrap_or_default();
    let raw = trace.result.as_ref().map_err(|e| format!("{label}: {e}"))?;
    let fit = match metric {
        None => raw.fit.clone(),
        Some(metric) => {
            let hits: Vec<_> = raw.hits.iter().map(|e| e.p).collect();
            fit_on_plane(metric, &raw.fit, &hits, fit_from(obj.fit.as_ref()))
                .ok_or_else(|| format!("{label}: its edges do not reach the measuring plane"))?
        }
    };
    let (n_used, status, feature) = match fit {
        MetrologyFit::Circle(f) => (f.n_used, f.status, Feature::Circle(f)),
        MetrologyFit::Line(f) => (f.n_used, f.status, Feature::Line(f)),
        _ => unreachable!("a recipe holds circles and lines"),
    };
    // The quotient, as in the browser server: 11 of 20 is 0.55, where a product may round
    // above 11.
    if (n_used as f64) / (obj.n_calipers as f64) < min_used {
        return Err(format!(
            "{label}: the fit used {n_used} of {} calipers",
            obj.n_calipers
        ));
    }
    if status != FitStatus::Converged {
        return Err(format!("{label}: the fit did not converge"));
    }
    Ok(feature)
}

fn operand_fit(recipe: &RecipeIn, label: &str, feature: &Feature) -> OperandFitOut {
    let (n_used, rms) = match feature {
        Feature::Circle(f) => (f.n_used, f.rms),
        Feature::Line(f) => (f.n_used, f.rms),
    };
    let named = |o: &&MeasureObjectIn| o.label.as_deref() == Some(label);
    OperandFitOut {
        object: label.to_string(),
        n_used,
        n_calipers: recipe
            .objects
            .iter()
            .find(named)
            .map_or(0, |o| o.n_calipers),
        rms,
    }
}

fn degrees(m: Measured) -> Measured {
    Measured {
        value: m.value.to_degrees(),
        sigma: m.sigma.map(f64::to_degrees),
    }
}

/// The dimension between the features it names. The recipe was checked, so their kinds fit.
fn measured(d: &DimensionIn, a: &Feature, b: Option<&Feature>) -> Result<Measured, String> {
    use DimensionKind as Kind;
    use Feature::{Circle, Line};
    let text = |e: vm_primitives::Error| e.to_string();
    let length = d.length.unwrap_or_default();
    Ok(match (d.kind, a, b) {
        (Kind::Diameter, Circle(a), None) => diameter(a),
        (Kind::PointPointDistance, Circle(a), Some(Circle(b))) => point_point_distance(a, b),
        (Kind::CircleCircleDistance, Circle(a), Some(Circle(b))) => circle_circle_distance(a, b),
        (Kind::Concentricity, Circle(a), Some(Circle(b))) => concentricity(a, b).zone_diameter,
        (Kind::PointLineDistance, Circle(a), Some(Line(b))) => point_line_distance(a, b),
        (Kind::LineCircleDistance, Line(a), Some(Circle(b))) => line_circle_distance(a, b),
        (Kind::LineLineAngle, Line(a), Some(Line(b))) => degrees(line_line_angle(a, b)),
        (Kind::Parallelism, Line(a), Some(Line(b))) => {
            relate::parallelism(a, b, length).map_err(text)?.zone
        }
        (Kind::Perpendicularity, Line(a), Some(Line(b))) => {
            relate::perpendicularity(a, b, length).map_err(text)?.zone
        }
        (Kind::Gap, Line(a), Some(Line(b))) => {
            let reference = match d.reference {
                Some(GapReferenceIn::First) => GapReference::First,
                Some(GapReferenceIn::Second) => GapReference::Second,
                Some(GapReferenceIn::Mean) | None => GapReference::Mean,
            };
            let max_angle = d.max_angle_deg.unwrap_or_default().to_radians();
            let width = relate::gap(a, b, reference, max_angle)
                .map_err(text)?
                .width
                .map_err(|reject| reject.as_str().replace('_', " "))?;
            match d.width {
                Some(GapWidthIn::Smallest) => width.smallest,
                Some(GapWidthIn::Largest) => width.largest,
                Some(GapWidthIn::Middle) | None => width.middle,
            }
        }
        _ => return Err("its objects are of another kind".into()),
    })
}

/// `Tolerance::check` with the allowance added to the standard deviation, in quadrature.
fn verdict(d: &DimensionIn, measured: Measured) -> Result<&'static str, String> {
    let widened = Measured {
        sigma: measured.sigma.map(|sigma| sigma.hypot(d.allowance)),
        ..measured
    };
    let verdict = d.limits().check(widened, d.k).map_err(|e| e.to_string())?;
    Ok(verdict.as_str())
}

fn dimension(
    recipe: &RecipeIn,
    d: &DimensionIn,
    features: Result<&Features, &str>,
) -> DimensionResultOut {
    let mut out = DimensionResultOut {
        name: d.name.clone(),
        kind: d.kind,
        unit: match (d.kind, recipe.unit) {
            (DimensionKind::LineLineAngle, _) => "deg",
            (_, Unit::Px) => "px",
            (_, Unit::Mm) => "mm",
        },
        nominal: d.nominal,
        lower: d.lower,
        upper: d.upper,
        k: d.k,
        allowance: d.allowance,
        value: None,
        sigma: None,
        fits: Vec::new(),
        verdict: "not_measured",
        reason: None,
    };
    let checked = features.map_err(str::to_string).and_then(|features| {
        let get = |label: &String| features[label].as_ref().map_err(String::clone);
        let (a, b) = (get(&d.a)?, d.b.as_ref().map(get).transpose()?);
        let measured = measured(d, a, b)?;
        let fits = [Some((&d.a, a)), d.b.as_ref().zip(b)]
            .into_iter()
            .flatten()
            .map(|(label, feature)| operand_fit(recipe, label, feature))
            .collect();
        Ok((measured, verdict(d, measured)?, fits))
    });
    match checked {
        Ok((measured, verdict, fits)) => {
            (out.value, out.sigma) = (Some(measured.value), measured.sigma);
            (out.verdict, out.fits) = (verdict, fits);
        }
        Err(why) => out.reason = Some(why),
    }
    out
}

/// The worst of its dimensions; one that was not measured leaves the part uncertain.
fn part_verdict(dimensions: &[DimensionResultOut]) -> &'static str {
    if dimensions.iter().any(|d| d.verdict == "fail") {
        "fail"
    } else if dimensions.iter().all(|d| d.verdict == "pass") {
        "pass"
    } else {
        "uncertain"
    }
}

fn no_part(recipe: &RecipeIn, index: usize, verdict: &'static str, why: &str) -> InspectedPartOut {
    let none = |d| dimension(recipe, d, Err(why));
    InspectedPartOut {
        index,
        verdict,
        reason: None,
        pose: None,
        dimensions: recipe.dimensions.iter().map(none).collect(),
        overlay: Vec::new(),
    }
}

struct Inspection<'a> {
    state: &'a AppState,
    recipe: &'a RecipeIn,
    overlay: bool,
}

impl Inspection<'_> {
    fn part(
        &self,
        index: usize,
        image: &Image<u8>,
        found: &ShapeMatch,
        metric: Option<&Metric>,
    ) -> AppResult<InspectedPartOut> {
        let recipe = self.recipe;
        let origin = {
            let models = self.state.models.lock().expect("models mutex poisoned");
            models
                .get(&recipe.model.id)
                .ok_or_else(|| not_found("model", &recipe.model.id))?
                .model
                .origin()
        };
        let pose = pose_from(found.position, found.angle(), found.scale(), origin)?;
        let traces = explain_model(&metrology_model(&recipe.objects)?, image.as_view(), &pose);
        let features = recipe
            .objects
            .iter()
            .zip(&traces)
            .map(|(obj, trace)| {
                let label = obj.label.clone().unwrap_or_default();
                (label, feature(obj, trace, metric, recipe.min_used))
            })
            .collect();
        let dimensions: Vec<_> = recipe
            .dimensions
            .iter()
            .map(|d| dimension(recipe, d, Ok(&features)))
            .collect();
        let mut overlay = Vec::new();
        if self.overlay {
            for (i, (obj, trace)) in recipe.objects.iter().zip(&traces).enumerate() {
                overlay.extend(measured_overlay(obj, trace, i).into_iter().map(|p| {
                    OverlayPrimitiveOut {
                        id: Some(format!("part-{index}-object-{i}")),
                        ..p
                    }
                }));
            }
        }
        Ok(InspectedPartOut {
            index,
            verdict: part_verdict(&dimensions),
            reason: None,
            pose: Some(to_match_out(found)),
            dimensions,
            overlay,
        })
    }

    fn inspect(
        &self,
        image_id: &str,
    ) -> AppResult<(ImageCheckOut, Vec<&'static str>, Vec<InspectedPartOut>)> {
        let recipe = self.recipe;
        let wanted = recipe.parts_per_frame;
        let image = self.state.decoded_now(image_id)?;
        let check = check(&image)?;
        let metric = match &recipe.calibration {
            None => None,
            Some(c) => resolve_metric(self.state, Some(&c.id), c.camera_index, &c.plane)?,
        };
        let s = recipe.search.clone();
        let mut found = find_in(
            self.state,
            &image,
            &FindRequest {
                image_id: image_id.to_string(),
                model_id: recipe.model.id.clone(),
                // One more than wanted, to see that there are more.
                max_matches: NonZeroUsize::new(wanted + 1),
                min_score: s.min_score,
                roi: s.roi,
                angle_range: s.angle_range,
                // The lab teaches every model at one scale, so there is no range to search.
                scale_range: None,
                refinement: s.refinement,
                min_contrast: s.min_contrast,
                tuning: s.tuning,
            },
        )?;
        let mut warnings = image_warnings(&check, &recipe.image_limits);
        let too_many = found.len() > wanted;
        if too_many {
            warnings.push("more_parts");
        }
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        found.truncate(wanted);
        found.sort_by(|a, b| {
            let (a, b) = (a.position, b.position);
            a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y))
        });
        let mut parts = Vec::with_capacity(wanted);
        for (i, m) in found.iter().enumerate() {
            let mut part = self.part(i, &image, m, metric.as_ref())?;
            // One part was not measured, and which one is only a matter of the scores.
            if too_many && part.verdict != "fail" {
                part.verdict = "uncertain";
                part.reason = Some("the frame holds more parts than the recipe expects".into());
            }
            parts.push(part);
        }
        for i in parts.len()..wanted {
            parts.push(no_part(recipe, i, "not_found", "the part was not found"));
        }
        Ok((check, warnings, parts))
    }

    /// A fault of this frame is its own result: a run goes on with the next one.
    fn frame(&self, image_id: &str) -> InspectedFrameOut {
        let filename = {
            let images = self.state.images.lock().expect("images mutex poisoned");
            images.get(image_id).map(|e| e.filename.clone())
        };
        let mut out = InspectedFrameOut {
            image_id: image_id.to_string(),
            filename: filename.unwrap_or_else(|| image_id.to_string()),
            error: None,
            warnings: Vec::new(),
            check: None,
            parts: Vec::new(),
        };
        match self.inspect(image_id) {
            Ok((check, warnings, parts)) => {
                (out.check, out.warnings, out.parts) = (Some(check), warnings, parts);
            }
            Err(AppError(why)) => {
                out.parts = (0..self.recipe.parts_per_frame)
                    .map(|i| no_part(self.recipe, i, "error", &why))
                    .collect();
                out.error = Some(why);
            }
        }
        out
    }
}

pub fn recipes_run(
    state: &AppState,
    recipe_id: &str,
    req: &RecipeRunRequest,
) -> AppResult<RecipeRunResponse> {
    let recipe = state.recipe(recipe_id)?;
    if req.image_ids.is_empty() {
        return Err("image_ids: at least one frame is needed".into());
    }
    if let Some(version) = req.version.filter(|&v| v != recipe.version) {
        return Err(AppError(format!(
            "the recipe is now version {}, not {version}: start the run again",
            recipe.version
        )));
    }
    let problems = state.recipe_problems(&recipe.content);
    if !problems.is_empty() {
        return Err(AppError(format!(
            "the recipe cannot be run: {}",
            problems.join("; ")
        )));
    }
    let inspection = Inspection {
        state,
        recipe: &recipe.content,
        overlay: req.overlay,
    };
    Ok(RecipeRunResponse {
        recipe_id: recipe_id.to_string(),
        version: recipe.version,
        unit: recipe.content.unit,
        frames: req
            .image_ids
            .iter()
            .map(|id| inspection.frame(id))
            .collect(),
        name: recipe.content.name.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_primitives::Similarity2f;

    #[test]
    fn a_fit_that_did_not_converge_is_not_measured() {
        let obj: MeasureObjectIn = serde_json::from_value(serde_json::json!({
            "kind": "circle", "label": "bore", "cx": 32.0, "cy": 32.0, "r": 12.0, "n_calipers": 12,
            "caliper_half_len": 5.0, "caliper_half_width": 1.0,
        }))
        .expect("an object");
        let disc = Image::from_fn(64, 64, |x, y| {
            let r = (x as f32 - 32.0).hypot(y as f32 - 32.0);
            (200.0 * (12.5 - r).clamp(0.0, 1.0)) as u8
        });
        let model = metrology_model(std::slice::from_ref(&obj)).expect("a model");
        let mut traces = explain_model(&model, &disc, &Similarity2f::default());
        assert!(feature(&obj, &traces[0], None, 0.5).is_ok());
        let Ok(MetrologyFit::Circle(fit)) = traces[0].result.as_mut().map(|r| &mut r.fit) else {
            panic!("a circle");
        };
        fit.status = FitStatus::NotConverged;
        let why = feature(&obj, &traces[0], None, 0.5).err();
        assert_eq!(why.as_deref(), Some("bore: the fit did not converge"));
    }
}
