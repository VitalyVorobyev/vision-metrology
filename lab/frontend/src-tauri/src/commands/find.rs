//! `find` — mirrors `lab/backend/src/vm_lab/routers/find.py`'s `run_find`.

use vision_metrology::matching::{
    Refinement, ShapeMatch, ShapeMatcher, ShapeSearchConfig, ShapeSearchTuning,
};
use vision_metrology::Contrast;
use vm_primitives::{Image, Rect2f};

use crate::error::{AppError, AppResult, not_found};
use crate::state::AppState;
use crate::types::{FindRequest, FindResponse, MatchOut, SearchTuningIn};

/// Translate the wire request into the library's own search config.
///
/// Every knob the library documents as a speed/recall trade is reachable from
/// here: without a way to narrow the angle sweep, cap the match count, or stop
/// the descent early, the only search anyone could run would be the most
/// expensive one, and a slow search would look like a slow *library*.
pub fn search_config(req: &FindRequest) -> AppResult<ShapeSearchConfig> {
    let d = ShapeSearchConfig::default();
    let tuning = req.tuning.as_ref().map_or_else(
        || d.tuning.clone(),
        |t: &SearchTuningIn| ShapeSearchTuning {
            greediness: t.greediness.unwrap_or(d.tuning.greediness),
            angle_step: t.angle_step,
            scale_step: t.scale_step,
            last_level: t.last_level.unwrap_or(d.tuning.last_level),
            max_candidates: t.max_candidates.unwrap_or(d.tuning.max_candidates),
            proposal_min_score: t.proposal_min_score,
            coarse_score_factor: t
                .coarse_score_factor
                .unwrap_or(d.tuning.coarse_score_factor),
        },
    );

    Ok(ShapeSearchConfig {
        min_score: Some(req.min_score),
        max_matches: req.max_matches,
        roi: req.roi.map(|r| Rect2f {
            x: r[0],
            y: r[1],
            width: r[2],
            height: r[3],
        }),
        angle_range: req.angle_range,
        scale_range: req.scale_range,
        refinement: match req.refinement.as_deref() {
            Some("none") => Refinement::None,
            Some("least_squares") => Refinement::LeastSquares,
            Some("single_fit") | None => Refinement::SingleFit,
            Some(other) => {
                return Err(AppError(format!(
                    "refinement is \"none\", \"single_fit\" or \"least_squares\", not \"{other}\""
                )));
            }
        },
        min_contrast: req
            .min_contrast
            .map_or(d.min_contrast, Contrast::FractionOfRange),
        tuning,
        ..ShapeSearchConfig::default()
    })
}

/// Returns the native `ShapeMatch`es — shared by the `find` and
/// `measure`/`rectify` commands, same reasoning as the Python backend's own
/// `run_find`.
pub fn run_find(state: &AppState, req: &FindRequest) -> AppResult<Vec<ShapeMatch>> {
    find_in(state, &*state.decoded(&req.image_id)?, req)
}

/// [`run_find`] in pixels that the caller has.
pub fn find_in(
    state: &AppState,
    image: &Image<u8>,
    req: &FindRequest,
) -> AppResult<Vec<ShapeMatch>> {
    let model = {
        let models = state.models.lock().expect("models mutex poisoned");
        models
            .get(&req.model_id)
            .ok_or_else(|| not_found("model", &req.model_id))?
            .model
            .clone()
    };
    let config = search_config(req)?;
    let mut matcher = ShapeMatcher::new();
    matcher
        .find(image.as_view(), &model, &config)
        .map_err(|e| AppError(e.to_string()))
}

pub fn find(state: &AppState, req: FindRequest) -> AppResult<FindResponse> {
    let matches = run_find(state, &req)?;
    Ok(FindResponse {
        matches: matches.iter().map(to_match_out).collect(),
    })
}

pub fn to_match_out(m: &ShapeMatch) -> MatchOut {
    MatchOut {
        x: m.position.x,
        y: m.position.y,
        angle: m.angle(),
        scale: m.scale(),
        score: m.score,
        support: m.support,
        level: m.level,
    }
}
