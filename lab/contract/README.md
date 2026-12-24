# `lab/contract/`

The contract between the lab's two transports
([ADR-0015](../../docs/dev/adr/0015-the-lab.md)). The schema and golden responses are generated and committed. The match-limit fixture
records the expected behavior over a generated scene.

- `openapi.json`: the FastAPI backend's OpenAPI schema, the source of the frontend's typed
  HTTP client (`lab/frontend/src/api/generated.ts`).
- `fixtures/`: golden request/response pairs for the core operations, over small
  deterministic synthetic images. The browser transport (FastAPI) and the desktop transport
  (native Rust commands over `vision-metrology`) must agree on what teach, find, measure,
  rectify, displacement, mosaic and a recipe's run report for the same input, although neither talks to the other
  and the desktop never goes over HTTP.

## Regenerating

After a route or schema change, regenerate the schema and the typed client:

```bash
uv run --directory lab/backend python scripts/export_openapi.py
cd lab/frontend && bun run generate:api
```

After a change to the synthetic inputs, the operation sequence or what an operation
reports, regenerate the fixtures with
[`lab/backend/scripts/export_contract_fixtures.py`](../backend/scripts/export_contract_fixtures.py):

```bash
uv run --directory lab/backend python scripts/export_contract_fixtures.py
```

Commit the regenerated files with the change that caused them.

## What's in `fixtures/`

| File | What it is |
|---|---|
| `disc.png` | 128x128, anti-aliased bright disc (centre `(64, 64)`, radius `24`) — the teach/find/measure/rectify target. |
| `multi_disc.png` | Three copies of the disc at known centers, used to distinguish unlimited search from a finite cap. |
| `match_limits.json` | Shared requests and expected counts for omitted, null, one, several, and zero limits. |
| `frame_a.png`, `frame_b.png` | 112x112 deterministic value-noise textures; `frame_b`'s content is `frame_a`'s shifted by exactly `(4.0, 3.0)` px — the displacement pair. |
| `calibration.json` | A copy of `crates/vision-metrology/tests/fixtures/table_calibration.json` (2 real cameras) — the mm-path calibration upload. |
| `tilted_circle.png`, `tilted_calibration.json` | A circle of radius 40 mm centred at `(20, 10)` mm on `z = 0`, seen by one camera tilted 40 degrees. Ground truth for the millimetre values. |
| `rectify_crop.png` | The rectified crop PNG from the `rectify` fixture's first match, for a pixel-tolerance image comparison (not just the JSON metadata). |
| `teach.json`, `find.json`, `measure.json`, `measure_mm.json`, `measure_tilted.json`, `rectify.json`, `displacement.json` | `{operation, description, request, response}` — one per operation. `measure.json` has no calibration (pixel units only); `measure_mm.json` sets `calibration_id`/`camera_index`/`plane` and asserts the mm fields populate; `measure_tilted.json` measures the tilted circle, and both transports also check it against the true circle. |
| `mosaic_0.png`, `mosaic_1.png`, `mosaic_calibration.json` | A pattern on a plane tilted in the frame of camera 0, seen by two cameras. |
| `mosaic.json`, `mosaic.png` | The mosaic on that plane, with the ZNCC of the overlap, and its image. |
| `plate.png`, `plate_good.png`, `plate_bad.png`, `plate_empty.png`, `plate_crowd.png` | A plate with two holes: taught, moved, with a bore too large, a frame without one, and a frame with two. |
| `plate_mm.png`, `plate_mm_moved.png`, `plate_calibration.json` | The plate in millimetres, under a camera tilted 12 degrees. |
| `recipe_px.json`, `recipe_mm.json`, `recipe_missing.json`, `recipe_crowd.json`, `recipe_crowd_close.json`, `recipe_allowance.json` | `{description, request: {recipe, run}, response}`: a recipe and its run in pixels, in millimetres, with parts missing, with a part too many, and with an allowance. |
| `recipe_rules.json` | Written by hand: a recipe, changes to it that both transports must refuse, and a part of the message. `"$remove"` deletes the value. |
| `recipe_document.json` | That recipe as a stored and exported file. |

## Normalization

Everything in a fixture's `request`/`response` is captured verbatim from the live API
**except** the ids the store assigns at runtime (`img-N`, `model-N`, `cal-N` on the
FastAPI side; the Tauri store has its own, unrelated counters). Reproducing those
exactly across two independent backends is neither possible nor meaningful, so every
id-shaped string is replaced, everywhere it appears — including embedded in a URL like
`crop_url` — by a fixed placeholder:

| Real id (FastAPI's own counters) | Placeholder |
|---|---|
| the disc image's id | `$IMAGE_ID` |
| `frame_a.png`'s id | `$FRAME_A_ID` |
| `frame_b.png`'s id | `$FRAME_B_ID` |
| the taught model's id | `$MODEL_ID` |
| the calibration's id | `$CALIBRATION_ID` |
| `tilted_circle.png`'s id | `$TILTED_IMAGE_ID` |
| `tilted_calibration.json`'s id | `$TILTED_CALIBRATION_ID` |
| those of the mosaic's images and calibration | `$MOSAIC_0_ID`, `$MOSAIC_1_ID`, `$MOSAIC_CALIBRATION_ID` |
| those of the plate's images, models and calibration | `$PLATE_…_ID` |
| a recipe's id | `$RECIPE_ID` |

Nothing else is normalized: this API has no timestamps, and every other field
(geometry, scores, pixel values, mm conversions) is deterministic given the same
synthetic input and the same library version. Invariant 12 (no RNG in library code) is
what makes that reproducible.

A replay test performs the identical substitution on its own run's freshly-assigned ids
before comparing against the committed golden, so the assertion is
`normalize(actual) == golden` up to a float tolerance: `1e-3` relative or absolute in the
Python replay, `1e-2` in the Rust replay. Both compare millimetre values (`*_mm`) to
`1e-3` relative, or `1e-5` mm.

## Match limits

Omitting `max_matches` searches without a cap for find, batch find, and rectify.
Scale find defaults to one. Explicit `null` searches without a cap on all four
operations. Positive integers cap the results for each image, and both transports
reject zero at request validation. The match-limit replay checks counts and distinct
centers, so it remains stable when equally good instances change order.

## Replays

- **Browser path:** `lab/backend/tests/test_contract_fixtures.py`, run with
  `cd lab/backend && uv run pytest`. It runs
  `export_contract_fixtures.Run`, the *same* operation-sequence code the generator uses,
  not a hand-maintained parallel copy, against a fresh FastAPI backend and asserts
  agreement with the committed JSON. It also checks that the committed PNGs are
  byte-identical to what the generator renders, and that `rectify_crop.png`'s *decoded
  pixels* (not its compressed bytes, which are not stable across PIL/zlib versions) are
  within tolerance of a freshly rectified crop.
- **Desktop path:** `lab/frontend/src-tauri/tests/contract_parity.rs`, `mosaic.rs` and
  `recipes.rs`, run with
  `cd lab/frontend/src-tauri && cargo test`. CI's Lab job runs it. It runs the same
  synthetic images and request parameters through the Tauri command handlers (factored
  as plain functions over a `State`, no GUI needed) and asserts the same numeric
  agreement, using `serde_json::Value` field lookups rather than a full response-schema
  match. The two backends' JSON *shapes* differ in places (this is a numeric-agreement
  contract, not a wire format between them), but the fields both report must agree: pose,
  score, measured radius and rms, each caliper's verdict, edge and residual, the measure
  overlay, mm values, and displacement dx/dy/score.
