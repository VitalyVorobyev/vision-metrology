# Visual Metrology Lab

An interactive workbench over `vision-metrology`. Open captures, teach a shape model, find
it across a set, rectify, measure with calipers in pixels or millimetres, and see the
evidence behind every number: per-caliper hits and rejection reasons, intensity profiles,
residuals.

It runs two ways with the same interface and full algorithm parity:
- **Desktop app (Tauri).** Calls the Rust library directly, plus opens local folders lazily by path.
- **Browser.** Talks to a local FastAPI server over the Python bindings (`uv run uvicorn vm_lab.app:app --reload`).

Both transports support PNG, JPEG, BMP, TIFF, WebP, PGM, and PPM images, global drag-and-drop and clipboard paste, built-in synthetic sample frames, resource deletion, curated contour teaching, batch find, and calibrated bird's-eye mosaics. Webcam capture (single frame or burst) is built in via `getUserMedia`.

Every image is converted to 8-bit grayscale when it is loaded. A 16-bit grayscale file is
scaled by its full range, so 65535 becomes 255. A 12-bit capture stored without a shift
therefore comes out nearly black: scale or convert such files first. The browser version of
0.4.2 and earlier clipped 16-bit files instead: images uploaded to it then stay clipped until
you upload them again.

## Run it

Desktop, with no server needed:

```bash
cd lab/frontend
bun install
bun run tauri dev       # development window with hot reload
bun run tauri build     # release .app / .dmg under src-tauri/target/release/bundle/
```

Browser, in two terminals:

```bash
cd lab/backend && uv sync && uv run uvicorn vm_lab.app:app --reload   # API on :8000
cd lab/frontend && bun install && bun run dev                         # UI on :5174
```

Then open http://localhost:5174. Browser data (images, saved models, calibrations) is kept
under `lab/backend/data/`; delete it to reset. The desktop app keeps its data in the
platform's app-data directory.

## Workspaces

| Workspace | Screen | What you do |
|---|---|---|
| Library | — | Open or drop images (or load the built-in sample suite / capture from webcam), manage models and calibrations, run a model across every frame |
| Filter | — | Smooth, apply grayscale or binary morphology, thin a mask or compute a distance map, and save the result to the Library |
| Features | Edges | Extract subpixel edges and contours, and split them into lines and arcs |
| | Lines | Detect line segments |
| | Blobs | Threshold or grow regions and list each blob's area, centroid and shape |
| | Laser | Extract a laser stripe column by column or row by row |
| | Bead | Track a bead along a path and report its width and position |
| Recognize | Teach | Draw a region, inspect the extracted contours, keep or drop them, set the datum (origin and 0° direction), build a shape model |
| | Find | Search the current frame (or every frame) for the model, and work through the matches: score, position, angle, scale and support, sortable and linked to the canvas |
| | Verify | Compare the model with a found instance, both rectified into the same frame (checker, wipe, difference) |
| Gauge | Measure | Calipers and fits at the found pose, in pixels or, with a calibration loaded, millimetres; a caliper list linked to the canvas (hit or rejection reason, edge position, residual against the fit, amplitude) and the selected caliper's profile |
| | Align | Rectify each found part into a fixed-size, canonically oriented crop |
| Camera | Motion | Track a window between consecutive frames (subpixel displacement) |
| | Mosaic | Composite calibrated cameras onto their shared `z = 0` plane |

The header shows the frames as a strip of thumbnails on every screen: click one, or step
with `[` / `]`. The menu beside it lists every frame by name. After a search across every
frame, both mark the frames where the model was not found, and stepping to a frame shows
its own matches.

**Opening files and capturing.** Drop images anywhere in the app, paste screenshots/images with `⌘/Ctrl+V`, open files/folders in Library, load the synthetic sample suite with one click, or acquire frames directly from a connected webcam.

## On the canvas

- **Zoom and pan.** The wheel zooms about the cursor and dragging pans. Double-click
  toggles between fit and the previous view.
- **Keys.** `+` / `-` zoom, `0` fits, `1` is 100%. Space or middle-drag pans from any
  tool.
- **The region (Teach).** Drag a box on the image, or press Redraw for a new one. Its eight
  handles resize it and its inside moves it. Focused, it moves with the arrow keys (Shift
  ×10) and resizes with Alt + arrows.
- **Selecting contours.** Click selects a contour; ⌘/Ctrl-click adds or removes one;
  shift-drag, or any drag with the sweep tool, selects every contour it touches (⌘/Ctrl
  adds them). Hovering a contour highlights its row in the inventory, and the other way
  round. Kept contours are drawn solid and dropped ones dashed; from 3× zoom the hovered
  and selected ones show their points.
- **Inventory keys (Teach).** `↑` / `↓` step through the inventory, `Space` toggles keep,
  `Delete` drops, `Enter` keeps only the selection, `F` frames it, `Esc` clears it.
- **Matches (Find).** Hovering a match on the image highlights its row in the list, and the
  other way round. A click selects one, on the image or in the list; a click on bare image
  clears it. `↑` / `↓` step through the list in its current order, `F` frames the selected
  match and `Esc` clears it. Click a column header to sort by it. The selected match is the
  instance Verify compares.
- **Calipers (Measure).** The same links for every caliper of every measured object: hover
  either the row or the caliper's box, click to select, `↑` / `↓` to step, `F` to frame
  the caliper, `Esc` to clear. Show all calipers, the hits or the rejected ones; the others
  fade on the image. The selected caliper's intensity profile is drawn below the list,
  along the caliper in its scan direction, with the nominal edge at 0 and the found edge
  marked.
- **Coordinates.** Image coordinates name pixel centres, as everywhere in the library.

**Contour picks belong to one extraction.** Contours are numbered by their position in an
extraction. If you move the region or change the contrast after curating, the panel marks
the preview stale and asks you to re-extract before building.

## Calibration and millimetres

Load a calibration-rs rig export or a `table_calibration` JSON file. Measure then adds
millimetre values alongside the pixel values:

- **Circles:** radius and `rms` in the results table; the API also returns the centre. They
  come from a second fit on the measurement plane, over the caliper edges the pixel fit
  used, each converted to millimetres, with the same loss. A circle seen at an angle is an
  ellipse in the image, so the pixel `rms` then includes that shape difference and the
  millimetre `rms` does not. Under a strong tilt the `tukey` loss (an API setting) takes
  the difference for outliers and rejects good edges: at 40 degrees it can keep 4 of 24.
  The millimetre values describe only the edges kept, so check `n_used`.
- **Lines:** `rms` only; the line's position and direction are reported in pixels.
- **Caliper edges:** their positions.

`max_dev` and the per-caliper residuals stay in pixels.

## Limits

- **Single user.** It is a local workbench with no accounts and no database.
- **Desktop filesystem shortcuts.** Opening a whole folder lazily from local disk paths is desktop-only; a browser page uploads files instead.
- **Mosaic plane.** Composites on the calibration's reference plane (`z = 0`), which is meaningful only when that plane lies near the target.
