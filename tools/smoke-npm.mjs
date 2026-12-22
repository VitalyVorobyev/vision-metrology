// Run every tool of the built npm package on synthetic scenes and check the
// results against truth.
//
//   node tools/smoke-npm.mjs [package-dir]    (default: crates/vm-wasm/pkg)

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const dir = resolve(process.argv[2] ?? new URL("../crates/vm-wasm/pkg", import.meta.url).pathname);
const api = await import(pathToFileURL(resolve(dir, "vm_wasm.js")));
await api.default({ module_or_path: await readFile(resolve(dir, "vm_wasm_bg.wasm")) });

/** Area-sample the region where `inside` is true: pixel (i, j) covers i±½, j±½. */
function render(width, height, inside) {
  const n = 8;
  const pixels = new Uint8Array(width * height);
  for (let j = 0; j < height; j++) {
    for (let i = 0; i < width; i++) {
      let hits = 0;
      for (let sj = 0; sj < n; sj++) {
        for (let si = 0; si < n; si++) {
          hits += inside(i - 0.5 + (si + 0.5) / n, j - 0.5 + (sj + 0.5) / n) ? 1 : 0;
        }
      }
      pixels[j * width + i] = Math.round(40 + (160 * hits) / (n * n));
    }
  }
  return pixels;
}

const near = (actual, expected, tolerance, what) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${what}: ${actual}, expected ${expected}`);

const defaults = (tool) => JSON.parse(api[`${tool}_default_config_json`]());

for (const tool of ["shape_match", "caliper", "laser_stripe", "contour_primitives"]) {
  const schema = JSON.parse(await readFile(resolve(dir, "schemas", `${tool}_config.json`), "utf8"));
  assert.deepEqual(Object.keys(schema.properties), Object.keys(defaults(tool)), tool);
}

{
  // An L-shaped part, taught at (80, 80) and repeated 140 px right, 60 px down.
  const box = (x, y, cx, cy, hx, hy) => Math.abs(x - cx) < hx && Math.abs(y - cy) < hy;
  const part = (x, y) =>
    (box(x, y, 0, 12, 34, 12) || box(x, y, -22, -10, 12, 14)) && Math.hypot(x - 16, y - 12) > 6;
  const pixels = render(320, 240, (x, y) => part(x - 80, y - 80) || part(x - 220.3, y - 140.6));
  const config = { ...defaults("shape_match"), max_matches: null, min_score: 0.7, refinement: "least_squares" };
  const out = JSON.parse(api.shape_match(pixels, 320, 240, 38, 48, 84, 64, JSON.stringify(config)));
  assert.equal(out.matches.length, 2);
  const [a, b] = out.matches.sort((p, q) => p.x - q.x);
  near(a.x, out.model.origin[0], 0.05, "taught x");
  near(a.y, out.model.origin[1], 0.05, "taught y");
  near(b.x - a.x, 140.3, 0.08, "shift x");
  near(b.y - a.y, 60.6, 0.08, "shift y");
  near(b.angle_deg, 0, 0.2, "angle");
  assert.equal(a.contour.length, out.model.points);
}

{
  const pixels = render(128, 96, (x) => x >= 40.3 && x < 71.8);
  const out = JSON.parse(api.caliper(pixels, 128, 96, 20, 50, 100, 50, "{}"));
  assert.equal(out.rejected, null);
  assert.equal(out.edges.length, 2);
  near(out.edges[0].x, 40.3, 0.05, "left edge");
  near(out.edges[1].x, 71.8, 0.05, "right edge");
  near(out.pairs[0].width, 31.5, 0.05, "width");
}

{
  const centre = (y) => 40.3 + 0.1 * y;
  const pixels = render(96, 96, (x, y) => Math.abs(x - centre(y)) < 3);
  const out = JSON.parse(api.laser_stripe(pixels, 96, 96, "{}"));
  assert.equal(out.valid_count, 96);
  for (const s of out.samples) near(s.center, centre(s.scan), 0.1, `row ${s.scan}`);
  near(out.mean_width, 6, 0.1, "stripe width");
}

{
  const pixels = render(160, 160, (x, y) => Math.hypot(x - 70.3, y - 80.7) < 40.25);
  const out = JSON.parse(api.contour_primitives(pixels, 160, 160, "{}"));
  assert.ok(out.primitives.length > 0);
  for (const p of out.primitives) {
    assert.equal(p.kind, "arc");
    near(p.cx, 70.3, 0.1, "centre x");
    near(p.cy, 80.7, 0.1, "centre y");
    near(p.radius, 40.25, 0.15, "radius");
  }
}

assert.throws(() => api.caliper(new Uint8Array(10), 4, 4, 0, 0, 3, 3, "{}"), /expected 16 bytes/);
assert.throws(() => api.laser_stripe(new Uint8Array(16), 4, 4, '{"nope":1}'), /nope/);
console.log("npm smoke test passed");
