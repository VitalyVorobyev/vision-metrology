# Visual Metrology Lab

An interactive workbench over `vision-metrology`. Open captures, teach a shape model, find
it across a set, rectify, measure with calipers in pixels or millimetres, and see the
evidence behind every number: per-caliper hits and rejection reasons, intensity profiles,
residuals. Teach a part once, give its dimensions limits, and inspect a set of frames with a
verdict for each part ([below](#inspect-parts)).

![The Inspect page: a plate whose corner is 2° off, its calipers and fits, and the table of verdicts](../docs/assets/lab-inspect.png)

Eight drawn plates after a run. The selected one fails: its corner is 92°, and the smaller angle there
is 88°. The frame with two parts is uncertain, because the recipe expects one.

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

Then open http://localhost:5174. Browser data (images, saved models, calibrations, recipes) is kept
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
| | Ribbon | Track a ribbon along a path and report its width and position |
| Recognize | Teach | Draw a region, inspect the extracted contours, keep or drop them, set the datum (origin and 0° direction), build a shape model |
| | Find | Search the current frame (or every frame) for the model, and work through the matches: score, position, angle, scale and support, sortable and linked to the canvas |
| | Verify | Compare the model with a found instance, both rectified into the same frame (checker, wipe, difference) |
| Gauge | Measure | Calipers and fits at the found pose, in pixels or, with a calibration loaded, millimetres; a caliper list linked to the canvas (hit or rejection reason, edge position, residual against the fit, amplitude) and the selected caliper's profile |
| | Align | Rectify each found part into a fixed-size, canonically oriented crop |
| Inspect | Recipe | Write what is measured on a part and the limits: a model, objects, dimensions, optionally a calibration |
| | Run | Run a recipe over the frames, and work through the verdicts: a table linked to the canvas, a summary of each dimension, a CSV file |
| Camera | Motion | Track a window between consecutive frames (subpixel displacement) |
| | Mosaic | Composite calibrated cameras onto one plane, and see how well they agree on it |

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

## Inspect parts

A recipe holds all that an inspection needs. This one uses the built-in sample frames.

1. **Teach the part.** In Library, press **Samples** and select `sample_flange_ref.png`. In
   Recognize, drag a box around the whole flange and press **Build model**.
2. **Start a recipe.** In Inspect, press **New**. The recipe takes the model you taught.
3. **Place the objects.** Drag a box closely around the large hole and press **Add circle from the
   box**. Name it `bore`. Do the same for the holes to its left and right, `left hole` and
   `right hole`. Calipers that reach a neighbouring edge measure that one instead: shorten
   `caliper_half_len` then.
4. **Add the dimensions.** Press **Add dimension** for each:

   | Name | Kind | Between | Nominal | Lower | Upper |
   |---|---|---|---|---|---|
   | bore diameter | Diameter | bore | 52 | 51.8 | 52.2 |
   | hole distance | Distance, centre to centre | left hole, right hole | 100 | 99.8 | 100.2 |

5. **Save** it under the name `Flange`.
6. **Run it.** In the Run step, press **Run all 8 frames**. The flanges in
   `sample_flange_ref.png` and `sample_flange_scene.png` pass. The part is not found in the other
   six frames: `sample_flange_scaled.png` shows it 1.25 times as large, and the lab teaches a model
   at one scale.
7. **See a part fail.** Back in Recipe, set the upper limit of the bore to 51.9 and save it as
   version 2. Run it again: both flanges fail. Click a row to see its frame, with the calipers of
   that dimension. `↑` / `↓` step through the rows, `F` frames the object and `Esc` clears.
8. Press **CSV** to save the results.

### Verdicts

| Verdict | Of a dimension | Of a part |
|---|---|---|
| Pass | inside the limits, by more than `k` standard deviations | every dimension passed |
| Fail | outside by more than that | at least one dimension failed |
| Uncertain | too close to a limit to say | none failed, and one is uncertain or was not measured |
| Not measured | with the reason, such as a fit that used too few calipers | |
| Not found | | the search did not find it. A recipe states how many parts a frame holds, and each missing one is listed |
| Error | | the frame could not be read or searched |

The standard deviation covers the scatter of the edges, not the bias of the light, the focus or
the calibration, and it is too small when calipers overlap. Give each dimension an **allowance** for
the rest: a standard deviation in the unit of its limits, which the verdict adds in quadrature. The guide says
[how much to allow for one edge](../docs/dimensions.md#what-the-standard-deviation-covers); a diameter takes
twice that, and a gap √2 times. Without an allowance, the results say that the verdict counts the random
error only. Changing between pixels and millimetres sets it back to 0.

**Smaller angle, 0–90°** is what two lines enclose, whichever way they run: a corner of 92° reads 88°.
So neither the nominal nor a limit is above 90°. For a right angle use Perpendicularity, or a lower limit alone.

An object that no dimension uses is measured but decides nothing. The recipe marks it.

A frame that is clipped, too dark or blurred gets a **warning**, by limits that the recipe sets
under Image checks. Such a warning does not change a verdict. A frame with **more parts than expected**
gets one too, and there it does: one part was not measured, so none of them passes. A part that
does not fail is uncertain.

### Recipes

- Saving a changed recipe makes its next version. A name can change without one.
- Export writes the recipe as a JSON file, and Import reads it in either app. The file names its
  model and calibration but does not hold them. Where they are missing, or are not the ones it was
  made with, the recipe says so and does not run. To use the ones that are there now, choose them
  again and save.
- With a calibration, the limits are in millimetres on the measuring plane. Angles are in degrees.
- The measuring plane is `nx·x + ny·y + nz·z + d = 0` in the world frame of the calibration, as in
  the library: with the normal 0, 0, 1, the plane z = 5 has `d` = −5.
- A recipe holds circles and lines.
- The desktop app can also run a folder: its images are opened in the Library as they are
  inspected. A file that cannot be opened is listed as an error. A run reads each file again, so
  one that was overwritten is inspected as it is now.

### The CSV file

One line per part and dimension, for every row whatever the table shows. UTF-8, comma-separated,
with a dot as the decimal mark. A field without a value is empty. The file of a run that did not
finish says so in its name and in every line.

| Column | Content |
|---|---|
| `recipe`, `recipe_version` | name and version |
| `run` | `complete`, or how far it came, such as `12 of 40 frames` |
| `frame`, `frame_id` | file name, and the lab's id of the image |
| `part`, `part_verdict` | from 1, left to right; `pass`, `fail`, `uncertain`, `not_found` or `error` |
| `x_px`, `y_px`, `angle_deg`, `scale`, `score` | where the part was found |
| `dimension`, `kind`, `unit` | name; kind, such as `diameter`; `px`, `mm` or `deg` |
| `nominal`, `lower`, `upper`, `k`, `allowance` | from the recipe |
| `value`, `sigma`, `deviation` | measured value, its standard deviation without the allowance, and value less nominal |
| `a_used`, `a_calipers`, `a_rms` | of the first object: calipers that the fit used, calipers placed, and the RMS distance of the edges from the fit, in the unit of the recipe |
| `b_used`, `b_calipers`, `b_rms` | the same of the second object, where there is one |
| `verdict`, `reason` | `pass`, `fail`, `uncertain` or `not_measured`, and why it was not measured or why its part does not pass |
| `warnings` | of the frame, separated by spaces: `clipped_dark`, `clipped_bright`, `too_dark`, `blurred`, `more_parts` |

A text with `=`, `+`, `-` or `@` at its start, or after a comma, a semicolon, a tab or a line break
in it, gets an apostrophe before that sign, so that a spreadsheet does not read a formula there.

## Calibration and millimetres

Load a calibration-rs rig export or a `table_calibration` JSON file. Measure then adds
millimetre values alongside the pixel values:

- **Circles:** radius and `rms` in the results table; the API also returns the centre. They
  come from a second fit on the measurement plane, over the caliper edges the pixel fit
  used, each converted to millimetres, with the same loss. A circle seen at an angle is an
  ellipse in the image, so the pixel `rms` then includes that shape difference and the
  millimetre `rms` does not. Under a strong tilt the `tukey` loss (an API setting) takes
  the difference for outliers and rejects good edges: at 40 degrees it can keep 4 of 24.
  The millimetre values describe only the edges kept, so check the column `used`. A pixel fit on
  less than half of its calipers has the status `low coverage`.
- **Lines:** `rms` only; the line's position and direction are reported in pixels.
- **Caliper edges:** their positions.

`max_dev` and the per-caliper residuals stay in pixels.

## Limits

- **Single user.** It is a local workbench with no accounts and no database.
- **Desktop filesystem shortcuts.** Opening a whole folder lazily from local disk paths is desktop-only; a browser page uploads files instead.
- **Mosaic plane.** A mosaic is right only for what lies on its plane, which is `z = 0` of the calibration unless you give another, as `nx·x + ny·y + nz·z + d = 0`. Where two cameras overlap, their ZNCC shows it: near 1 on the right plane, lower off it.
