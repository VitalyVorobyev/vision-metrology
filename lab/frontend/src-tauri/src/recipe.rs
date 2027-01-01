//! The inspection recipe: its file format and its rules, the desktop's copy of
//! `lab/backend/src/vm_lab/recipe_schemas.py`. `lab/contract/fixtures/recipe_rules.json` holds
//! what both must refuse.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vision_metrology::fit::FitStatus;
use vision_metrology::relate::{Measured, Tolerance};

use crate::error::{AppError, AppResult};
use crate::types::{MeasureObjectIn, MeasureShapeKind, PlaneIn, SearchTuningIn};

pub const FORMAT: &str = "vm-lab-recipe";
pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Px,
    Mm,
}

/// The names are those of the library's `relate` functions; where one takes a point, it gets
/// the centre of a circle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DimensionKind {
    Diameter,
    PointPointDistance,
    PointLineDistance,
    LineCircleDistance,
    CircleCircleDistance,
    Concentricity,
    LineLineAngle,
    Gap,
    Parallelism,
    Perpendicularity,
}

impl DimensionKind {
    /// Which objects the dimension is between, in order.
    pub fn operands(self) -> &'static [MeasureShapeKind] {
        use MeasureShapeKind::{Circle, Line};
        match self {
            Self::Diameter => &[Circle],
            Self::PointPointDistance | Self::CircleCircleDistance | Self::Concentricity => {
                &[Circle, Circle]
            }
            Self::PointLineDistance => &[Circle, Line],
            Self::LineCircleDistance => &[Line, Circle],
            Self::LineLineAngle | Self::Gap | Self::Parallelism | Self::Perpendicularity => {
                &[Line, Line]
            }
        }
    }
}

/// The name a unit variant has in the file.
fn word(value: impl Serialize) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapWidthIn {
    Middle,
    Smallest,
    Largest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapReferenceIn {
    Mean,
    First,
    Second,
}

/// The model by its id and the SHA-256 of its file: an id alone may name another model in
/// another copy of the lab. The lab sets the hash when it stores the recipe.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeModelIn {
    pub id: String,
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeCalibrationIn {
    pub id: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub camera_index: usize,
    #[serde(default)]
    pub plane: PlaneIn,
}

/// How the part is found: the settings of `FindRequest`, with the same meaning.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct RecipeSearchIn {
    pub min_score: f32,
    pub roi: Option<[f32; 4]>,
    pub angle_range: Option<(f32, f32)>,
    pub refinement: Option<String>,
    pub min_contrast: Option<f32>,
    pub tuning: Option<SearchTuningIn>,
}

impl Default for RecipeSearchIn {
    fn default() -> Self {
        Self {
            min_score: 0.7,
            roi: None,
            angle_range: None,
            refinement: None,
            min_contrast: None,
            tuning: None,
        }
    }
}

/// A dimension and its limits. The limits are values, not deviations; those of an angle are
/// in degrees.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DimensionIn {
    pub name: String,
    pub kind: DimensionKind,
    /// Labels of the measured object and of the second one, the reference where there is one.
    pub a: String,
    #[serde(default)]
    pub b: Option<String>,
    #[serde(default)]
    pub width: Option<GapWidthIn>,
    #[serde(default)]
    pub reference: Option<GapReferenceIn>,
    #[serde(default)]
    pub max_angle_deg: Option<f64>,
    #[serde(default)]
    pub length: Option<f64>,
    pub nominal: f64,
    #[serde(default)]
    pub lower: Option<f64>,
    #[serde(default)]
    pub upper: Option<f64>,
    #[serde(default = "default_k")]
    pub k: f64,
    /// Standard deviation of what the edges do not show, such as light, focus and calibration,
    /// in the unit of the limits.
    #[serde(default)]
    pub allowance: f64,
}

fn default_k() -> f64 {
    2.0
}

/// When a frame gets a warning. `None` switches a check off.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct ImageLimitsIn {
    pub max_clipped: Option<f32>,
    pub min_level: Option<f32>,
    pub min_sharpness: Option<f32>,
}

/// What a recipe says. The objects are in the frame of the model.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeIn {
    pub name: String,
    pub model: RecipeModelIn,
    #[serde(default)]
    pub calibration: Option<RecipeCalibrationIn>,
    pub unit: Unit,
    #[serde(default)]
    pub search: RecipeSearchIn,
    #[serde(default = "default_parts")]
    pub parts_per_frame: usize,
    pub objects: Vec<MeasureObjectIn>,
    pub dimensions: Vec<DimensionIn>,
    /// Share of an object's calipers its fit must use, or it is not measured.
    #[serde(default = "default_min_used")]
    pub min_used: f64,
    #[serde(default)]
    pub image_limits: ImageLimitsIn,
}

fn default_parts() -> usize {
    1
}

fn default_min_used() -> f64 {
    0.75
}

/// A recipe as it is stored and exported.
#[derive(Debug, Clone, Serialize)]
pub struct Recipe {
    pub format: &'static str,
    pub format_version: u32,
    /// 1 when created, and one more with every change.
    pub version: u32,
    #[serde(flatten)]
    pub content: RecipeIn,
}

impl Recipe {
    pub fn new(content: RecipeIn, version: u32) -> Self {
        Self {
            format: FORMAT,
            format_version: FORMAT_VERSION,
            version,
            content,
        }
    }

    /// A recipe document, or what is wrong with it. The version is looked at first: the
    /// fields of another version say nothing.
    pub fn parse(text: &[u8]) -> AppResult<Self> {
        let mut doc: Value =
            serde_json::from_slice(text).map_err(|e| AppError(format!("not valid JSON: {e}")))?;
        let fields = doc
            .as_object_mut()
            .filter(|fields| fields.get("format").and_then(Value::as_str) == Some(FORMAT))
            .ok_or_else(|| AppError(format!("not a recipe: its format is not \"{FORMAT}\"")))?;
        fields.remove("format");
        let format_version = fields.remove("format_version").unwrap_or(Value::Null);
        if format_version.as_u64() != Some(FORMAT_VERSION.into()) {
            return Err(AppError(format!(
                "recipe format {format_version} is not known; this lab reads format \
                 {FORMAT_VERSION}"
            )));
        }
        let version = fields
            .remove("version")
            .and_then(|v| u32::try_from(v.as_u64()?).ok())
            .filter(|&v| v >= 1)
            .ok_or("version: a whole number from 1 is needed")?;
        Ok(Self::new(draft(doc)?, version))
    }
}

/// What a recipe says, checked and completed.
pub fn draft(doc: Value) -> AppResult<RecipeIn> {
    refuse_infinite(&doc, "")?;
    let mut recipe: RecipeIn = serde_json::from_value(doc)?;
    recipe.name = name(&recipe.name)?;
    check_search(&recipe)?;
    for obj in &mut recipe.objects {
        check_object(obj)?;
    }
    unique(
        "object",
        recipe.objects.iter().filter_map(|o| o.label.as_deref()),
    )?;
    if recipe.objects.is_empty() {
        return Err("objects: at least one object is needed".into());
    }
    if recipe.dimensions.is_empty() {
        return Err("dimensions: at least one dimension is needed".into());
    }
    if (recipe.unit == Unit::Mm) != recipe.calibration.is_some() {
        return Err("the unit is mm with a calibration and px without".into());
    }
    for d in &mut recipe.dimensions {
        check_dimension(d, &recipe.objects)?;
    }
    unique(
        "dimension",
        recipe.dimensions.iter().map(|d| d.name.as_str()),
    )?;
    Ok(recipe)
}

/// Pixels are computed in `f32`, so a number beyond it is none either.
fn refuse_infinite(value: &Value, at: &str) -> AppResult<()> {
    let below = |key: &str| {
        if at.is_empty() {
            key.to_string()
        } else {
            format!("{at}.{key}")
        }
    };
    match value {
        Value::Object(map) => map
            .iter()
            .try_for_each(|(key, v)| refuse_infinite(v, &below(key))),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(i, v)| refuse_infinite(v, &below(&i.to_string()))),
        Value::Number(n) if n.as_f64().is_none_or(|v| v.abs() > f64::from(f32::MAX)) => {
            Err(AppError(format!("{at}: not a finite number")))
        }
        _ => Ok(()),
    }
}

/// A name of a recipe, an object or a dimension, without the space around it.
pub fn name(text: &str) -> AppResult<String> {
    let text = text.trim();
    if text.is_empty() || text.chars().count() > 100 || text.chars().any(char::is_control) {
        return Err("a name has 1 to 100 characters, without line breaks or tabs".into());
    }
    Ok(text.to_string())
}

fn unique<'a>(what: &str, names: impl Iterator<Item = &'a str>) -> AppResult<()> {
    let mut seen = std::collections::HashSet::new();
    for name in names {
        if !seen.insert(name) {
            return Err(AppError(format!("two {what}s are called {name}")));
        }
    }
    Ok(())
}

/// `value`, if there is one, is one of `allowed`.
fn one_of(what: &str, value: Option<&str>, allowed: &[&str]) -> AppResult<()> {
    match value {
        Some(v) if !allowed.contains(&v) => Err(AppError(format!(
            "{what}: \"{v}\" is not one of {}",
            allowed.join(", ")
        ))),
        _ => Ok(()),
    }
}

fn within<T: PartialOrd + Copy + std::fmt::Display>(
    what: &str,
    value: Option<T>,
    low: T,
    high: T,
) -> AppResult<()> {
    match value {
        Some(v) if !(low..=high).contains(&v) => {
            Err(AppError(format!("{what} is from {low} to {high}")))
        }
        _ => Ok(()),
    }
}

fn check_search(recipe: &RecipeIn) -> AppResult<()> {
    let (search, limits) = (&recipe.search, &recipe.image_limits);
    within("min_score", Some(search.min_score), 0.0, 1.0)?;
    within("min_contrast", search.min_contrast, f32::MIN_POSITIVE, 1.0)?;
    one_of(
        "refinement",
        search.refinement.as_deref(),
        &["none", "single_fit", "least_squares"],
    )?;
    if !(1..=1000).contains(&recipe.parts_per_frame) {
        return Err("parts_per_frame is from 1 to 1000".into());
    }
    within("min_used", Some(recipe.min_used), 0.0, 1.0)?;
    within("max_clipped", limits.max_clipped, 0.0, 1.0)?;
    within("min_level", limits.min_level, 0.0, 255.0)?;
    within("min_sharpness", limits.min_sharpness, 0.0, f32::MAX)
}

fn check_object(obj: &mut MeasureObjectIn) -> AppResult<()> {
    let label = name(obj.label.as_deref().unwrap_or_default())?;
    let refused = |why: String| Err(AppError(format!("{label}: {why}")));
    // One caliper more than the shape has parameters: without it a fit has no standard
    // deviation.
    let (kind, least) = match obj.kind {
        MeasureShapeKind::Circle => {
            if [obj.cx, obj.cy, obj.r].contains(&None) {
                return refused("a circle needs cx, cy, r".into());
            }
            if obj.r.is_some_and(|r| r <= 0.0) {
                return refused("the radius must be above 0".into());
            }
            ("circle", 4)
        }
        MeasureShapeKind::Line => {
            if [obj.ax, obj.ay, obj.bx, obj.by].contains(&None) {
                return refused("a line needs ax, ay, bx, by".into());
            }
            if (obj.ax, obj.ay) == (obj.bx, obj.by) {
                return refused("the line needs a length".into());
            }
            ("line", 3)
        }
    };
    let fit = obj.fit.get_or_insert_default();
    let measure = obj.measure.get_or_insert_default();
    one_of("loss", fit.loss.as_deref(), &["l2", "huber", "tukey"])?;
    one_of(
        "polarity",
        measure.polarity.as_deref(),
        &["bright_to_dark", "dark_to_bright", "either"],
    )?;
    if fit.inlier_tol.is_some_and(|tol| tol <= 0.0) {
        return refused("inlier_tol must be above 0".into());
    }
    if !(least..=1000).contains(&obj.n_calipers) {
        return refused(format!("a {kind} needs {least} to 1000 calipers"));
    }
    let (len, width) = (obj.caliper_half_len, obj.caliper_half_width);
    if !(len > 0.0 && len <= 1000.0 && (0.0..=1000.0).contains(&width)) {
        return refused("a caliper reaches at most 1000 px, and more than 0 along its axis".into());
    }
    obj.label = Some(label);
    Ok(())
}

fn check_dimension(d: &mut DimensionIn, objects: &[MeasureObjectIn]) -> AppResult<()> {
    d.name = name(&d.name)?;
    let kind = word(d.kind);
    let label = d.name.clone();
    let refused = |why: String| Err(AppError(format!("{label}: {why}")));
    let operands = d.kind.operands();
    match (operands.len(), &d.b) {
        (2, None) => return refused(format!("{kind} is between two objects")),
        (1, Some(_)) => return refused(format!("{kind} has one object")),
        _ => {}
    }
    if d.b.as_ref() == Some(&d.a) {
        return refused("the two objects must differ".into());
    }
    let is_gap = d.kind == DimensionKind::Gap;
    let has_length = matches!(
        d.kind,
        DimensionKind::Parallelism | DimensionKind::Perpendicularity
    );
    for (setting, given, own) in [
        ("width", d.width.is_some(), is_gap),
        ("reference", d.reference.is_some(), is_gap),
        ("max_angle_deg", d.max_angle_deg.is_some(), is_gap),
        ("length", d.length.is_some(), has_length),
    ] {
        if given && !own {
            return refused(format!("{kind} has no {setting}"));
        }
    }
    if is_gap {
        d.width.get_or_insert(GapWidthIn::Middle);
        d.reference.get_or_insert(GapReferenceIn::Mean);
        if !(0.0..90.0).contains(d.max_angle_deg.get_or_insert(5.0)) {
            return refused("max_angle_deg is from 0 to below 90".into());
        }
    }
    if has_length && d.length.is_none_or(|length| length <= 0.0) {
        return refused(format!("{kind} needs a length above 0"));
    }
    if d.allowance < 0.0 {
        return refused("the allowance is 0 or more".into());
    }
    let bounds = [Some(d.nominal), d.lower, d.upper];
    if d.kind == DimensionKind::LineLineAngle && bounds.iter().flatten().any(|&v| v > 90.0) {
        return refused(
            "the smaller angle between two lines is never above 90 degrees, so no limit is; \
             for a right angle use perpendicularity, or a lower limit alone"
                .into(),
        );
    }
    let nominal = Measured {
        value: d.nominal,
        sigma: Some(0.0),
        status: FitStatus::Converged,
    };
    if let Err(e) = d.limits().check(nominal, d.k) {
        return refused(e.to_string());
    }
    for (wanted, given) in operands.iter().zip([Some(&d.a), d.b.as_ref()]) {
        let given = given.expect("the count was checked");
        let Some(obj) = objects.iter().find(|o| o.label.as_ref() == Some(given)) else {
            return refused(format!("no object is called {given}"));
        };
        if obj.kind != *wanted {
            return refused(format!(
                "{kind} needs a {}, and {given} is a {}",
                word(wanted),
                word(obj.kind)
            ));
        }
    }
    Ok(())
}

impl DimensionIn {
    pub fn limits(&self) -> Tolerance {
        Tolerance {
            lower: self.lower,
            upper: self.upper,
        }
    }
}
