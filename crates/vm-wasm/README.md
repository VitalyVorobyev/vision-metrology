# @vitavision/vision-metrology

WebAssembly build of four tools of
[vision-metrology](https://github.com/VitalyVorobyev/vision-metrology): shape matching,
a caliper, laser stripe extraction and contour primitives. It runs in the browser on 8-bit
grayscale images; nothing leaves the machine.

```bash
npm install @vitavision/vision-metrology
```

```js
import init, { caliper, caliper_default_config_json } from "@vitavision/vision-metrology";

await init();
const config = { ...JSON.parse(caliper_default_config_json()), half_width: 4 };
const result = JSON.parse(caliper(pixels, width, height, 20, 50, 100, 50, JSON.stringify(config)));
for (const pair of result.pairs) console.log(pair.width);
```

## Functions

`pixels` is a `Uint8Array` of `width × height` grey values, row by row. Every run function
returns a JSON string and throws an `Error` with a message on invalid input.

| Function | Result |
|---|---|
| `shape_match(pixels, width, height, x, y, w, h, config_json)` | `{model: {points, origin}, matches: [{x, y, angle, scale?, score, support, contour}]}` |
| `caliper(pixels, width, height, x0, y0, x1, y1, config_json)` | `{corners, edges: [{x, y, distance, amplitude, polarity}], pairs: [{first, second, center, width}], rejected, profile, response, profile_spacing}` |
| `laser_stripe(pixels, width, height, config_json)` | `{axis, scan_count, valid_count, mean_width, samples: [{scan, center, left, right, width, score, valid}]}` |
| `contour_primitives(pixels, width, height, config_json)` | `{edgel_count, polylines, junctions, primitives: [{kind: "line" \| "arc", ...}], unexplained: [{polyline, reason, points}]}` |

- **`shape_match`** teaches a model from the region `(x, y, w, h)` and searches the same
  image. `contour` is the model's edge points moved to the match, an unordered point set.
- **`caliper`** scans from `(x0, y0)` to `(x1, y1)`, averaging `half_width` to each side.
  Finding nothing is a result: `edges` is empty and `rejected` says why. `pairs` uses edges
  of both polarities, whatever `polarity` and `select` say.
- **`laser_stripe`** finds a bright stripe on a darker background.
- **`contour_primitives`** fits lines and arcs to linked edges; `primitives[i].polyline`
  indexes `polylines`. Neighbours share their end point. `unexplained` holds the stretches that
  no line and no arc describes, with the reason.

## Configuration

`<tool>_default_config_json()` returns the defaults. A document may give any subset of the
fields; unknown fields are errors. A `threshold` of the caliper names its unit, such as
`{ "gray_levels": 5 }`. The JSON Schemas, with units and ranges, ship as
`@vitavision/vision-metrology/schemas/<tool>_config.json`.

## Coordinates

All positions are in **pixel-centre** coordinates: `(0, 0)` is the centre of the top-left
pixel, `x` runs right and `y` down, so the image covers `[-0.5, width - 0.5]`. A canvas or
SVG puts `(0, 0)` at the corner of that pixel: add 0.5 to both coordinates when drawing.
Angles are in radians, from `+x` towards `+y`, clockwise on screen.
