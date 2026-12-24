/**
 * The results of an inspection: the rows of the table, the summary of each dimension and the
 * CSV file. The verdicts come from the backend; nothing here judges a value.
 */

import {
  nearestMeasurePrimitive,
  type MeasurePrimitive,
  type OverlayState,
  type Point,
  type Rect,
} from "@vitavision/stage2d";
import type { Tone } from "@vitavision/ui";

import type {
  DimensionResultOut,
  InspectedFrameOut,
  InspectedPartOut,
  LabBackend,
  Recipe,
  RecipeOut,
} from "../api/backend";
import { toMeasurePrimitives } from "../overlay/toMeasurePrimitive";
import { boxBounds } from "./rotatedBox";

/** One recipe run over some frames, as far as it has come. */
export interface InspectionRun {
  /** The recipe as it was when the run started. */
  recipe: Recipe;
  frames: InspectedFrameOut[];
  total: number;
  state: "running" | "done" | "stopped";
  /** Why it stopped, when the user did not stop it. */
  error: string | null;
}

/** A frame that is open in the lab, or an image file to open first (desktop). */
export type FrameSource = { filename: string } & ({ imageId: string } | { path: string });

/** One dimension of one part. */
export interface ResultRow {
  key: string;
  frame: InspectedFrameOut;
  part: InspectedPartOut;
  dimension: DimensionResultOut;
}

type PartVerdict = InspectedPartOut["verdict"];
type Verdict = PartVerdict | DimensionResultOut["verdict"];

export const VERDICT: Record<Verdict, { label: string; tone: Tone }> = {
  pass: { label: "Pass", tone: "normal" },
  fail: { label: "Fail", tone: "defect" },
  uncertain: { label: "Uncertain", tone: "warning" },
  not_measured: { label: "Not measured", tone: "warning" },
  not_found: { label: "Not found", tone: "defect" },
  error: { label: "Error", tone: "defect" },
};

export const WARNING: Record<InspectedFrameOut["warnings"][number], string> = {
  clipped_dark: "dark areas clipped to black",
  clipped_bright: "bright areas clipped to white",
  too_dark: "too dark",
  blurred: "blurred",
  more_parts: "more parts than the recipe expects",
};

export function resultRows(frames: readonly InspectedFrameOut[]): ResultRow[] {
  return frames.flatMap((frame, f) =>
    frame.parts.flatMap((part) =>
      part.dimensions.map((dimension, d) => ({ key: `${f}:${part.index}:${d}`, frame, part, dimension })),
    ),
  );
}

/** What a row says: the state of its part where that does not come from the dimensions. */
export function verdictOf({ part, dimension }: ResultRow): Verdict {
  const own = part.verdict === "not_found" || part.verdict === "error";
  return own || (part.reason != null && dimension.verdict === "pass") ? part.verdict : dimension.verdict;
}

/** How much of a run its results hold. */
export function completeness({ frames, total }: Pick<InspectionRun, "frames" | "total">): string {
  return frames.length === total ? "complete" : `${frames.length} of ${total} frames`;
}

/** The dimensions whose verdicts count the scatter of the edges, and no allowance beside it. */
export function randomErrorOnly({ dimensions }: Pick<Recipe, "dimensions">): string[] {
  return dimensions.filter((d) => d.k > 0 && d.allowance === 0).map((d) => d.name);
}

export function countParts(frames: readonly InspectedFrameOut[]): Record<PartVerdict, number> {
  const counts = { pass: 0, fail: 0, uncertain: 0, not_found: 0, error: 0 };
  for (const frame of frames) for (const part of frame.parts) counts[part.verdict] += 1;
  return counts;
}

export interface DimensionSummary {
  name: string;
  unit: string;
  /** Parts, and how many of them it was measured on. */
  parts: number;
  n: number;
  mean: number | null;
  /** Sample standard deviation of the values: null below two. */
  spread: number | null;
  /** Share of the measured values beyond a limit, whatever their standard deviation. */
  outside: number | null;
}

/** One line per dimension, in the recipe's order. */
export function summarize(rows: readonly ResultRow[]): DimensionSummary[] {
  const byName = new Map<string, DimensionResultOut[]>();
  for (const { dimension } of rows) {
    const known = byName.get(dimension.name);
    if (known) known.push(dimension);
    else byName.set(dimension.name, [dimension]);
  }
  return [...byName].map(([name, all]) => {
    const values = all.flatMap((d) => d.value ?? []);
    const n = values.length;
    const mean = n === 0 ? null : values.reduce((sum, v) => sum + v, 0) / n;
    const squares = values.reduce((sum, v) => sum + (v - (mean ?? 0)) ** 2, 0);
    const { lower, upper, unit } = all[0]!;
    const outside = values.filter((v) => v < (lower ?? -Infinity) || v > (upper ?? Infinity)).length;
    return {
      ...{ name, unit, parts: all.length, n, mean },
      spread: n < 2 ? null : Math.sqrt(squares / (n - 1)),
      outside: n === 0 ? null : outside / n,
    };
  });
}

/** The columns of the exported table. Documented in `lab/README.md`; tools read them by name. */
export const CSV_HEADER = [
  "recipe",
  "recipe_version",
  "run",
  "frame",
  "frame_id",
  "part",
  "part_verdict",
  "x_px",
  "y_px",
  "angle_deg",
  "scale",
  "score",
  "dimension",
  "kind",
  "unit",
  "nominal",
  "lower",
  "upper",
  "k",
  "allowance",
  "value",
  "sigma",
  "deviation",
  "a_used",
  "a_calipers",
  "a_rms",
  "b_used",
  "b_calipers",
  "b_rms",
  "verdict",
  "reason",
  "warnings",
] as const;

type CsvValue = string | number | null | undefined;

/**
 * One field. A number is written as it is, with a dot. A text gets an apostrophe wherever a
 * spreadsheet could begin a cell with a formula: at its start, and after what a reader with
 * other settings takes for the end of a cell or a line.
 */
function csvField(value: CsvValue): string {
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
  const text = (value ?? "")
    .replace(/(^|[,;\t\r\n])(?=[\s"]*[=+\-@＝＋－＠])/g, "$1'")
    .replace(/^(?=[\t\r\n])/, "'");
  return /[",;\t\r\n]|^\s|\s$/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

/** The results as CSV (RFC 4180): a header, then one line per part and dimension. */
export function resultsCsv(run: Pick<InspectionRun, "recipe" | "frames" | "total">): string {
  const { recipe, frames } = run;
  const lines = resultRows(frames).map((row) => {
    const { frame, part, dimension: d } = row;
    const { pose } = part;
    const [a, b] = d.fits;
    const fields: Record<(typeof CSV_HEADER)[number], CsvValue> = {
      recipe: recipe.name,
      recipe_version: recipe.version,
      run: completeness(run),
      frame: frame.filename,
      frame_id: frame.image_id,
      part: part.index + 1,
      part_verdict: part.verdict,
      x_px: pose?.x,
      y_px: pose?.y,
      angle_deg: pose == null ? null : (pose.angle * 180) / Math.PI,
      scale: pose?.scale,
      score: pose?.score,
      dimension: d.name,
      kind: d.kind,
      unit: d.unit,
      nominal: d.nominal,
      lower: d.lower,
      upper: d.upper,
      k: d.k,
      allowance: d.allowance,
      value: d.value,
      sigma: d.sigma,
      deviation: d.value == null ? null : d.value - d.nominal,
      a_used: a?.n_used,
      a_calipers: a?.n_calipers,
      a_rms: a?.rms,
      b_used: b?.n_used,
      b_calipers: b?.n_calipers,
      b_rms: b?.rms,
      verdict: d.verdict === "pass" ? verdictOf(row) : d.verdict,
      reason: d.reason ?? part.reason,
      warnings: frame.warnings.join(" "),
    };
    return CSV_HEADER.map((column) => csvField(fields[column])).join(",");
  });
  return [CSV_HEADER.join(","), ...lines, ""].join("\r\n");
}

/** A file name from a recipe's name, which may hold any character. */
export function fileName(recipe: Recipe, suffix: string): string {
  const name = recipe.name.replace(/[^\p{L}\p{N}_-]+/gu, "-").replace(/^-+|-+$/g, "") || "recipe";
  return `${name}-v${recipe.version}${suffix}`;
}

/** The result of an image file that could not be opened: every part of it is an error. */
function unopened(recipe: Recipe, filename: string, reason: string): InspectedFrameOut {
  const dimensions = recipe.dimensions.map(({ name, kind, nominal, lower, upper, k, allowance }) => ({
    ...{ name, kind, nominal, lower: lower ?? null, upper: upper ?? null, k, allowance, fits: [] },
    unit: kind === "line_line_angle" ? ("deg" as const) : recipe.unit,
    verdict: "not_measured" as const,
    reason,
  }));
  const parts = Array.from({ length: recipe.parts_per_frame }, (_, index) => ({
    ...{ index, dimensions },
    verdict: "error" as const,
  }));
  return { image_id: "", filename, error: reason, warnings: [], parts };
}

const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

/**
 * Run a recipe over `sources`, one request per frame, so that a run shows its progress and
 * can be stopped. A file that cannot be opened is a result; a run that cannot go on throws.
 */
export async function runInspection(
  backend: LabBackend,
  { id, recipe }: RecipeOut,
  sources: readonly FrameSource[],
  onFrame: (frame: InspectedFrameOut) => void,
  signal: AbortSignal,
): Promise<void> {
  for (const source of sources) {
    if (signal.aborted) return;
    let imageId: string;
    if ("imageId" in source) {
      imageId = source.imageId;
    } else {
      try {
        const [image] = await backend.openImagePaths([source.path]);
        if (image === undefined) throw new Error("the file could not be opened");
        imageId = image.id;
      } catch (error) {
        onFrame(unopened(recipe, source.filename, messageOf(error)));
        continue;
      }
    }
    const request = { image_ids: [imageId], version: recipe.version, overlay: true };
    const { frames } = await backend.runRecipe(id, request);
    if (signal.aborted) return;
    for (const frame of frames) onFrame(frame);
  }
}

/** The overlay ids of the objects a row's dimension is between. */
export function objectIds(recipe: Recipe, row: ResultRow | null): ReadonlySet<string> {
  const dimension = recipe.dimensions.find((d) => d.name === row?.dimension.name);
  if (row === null || dimension === undefined) return new Set();
  const ids = recipe.objects.flatMap((object, i) =>
    object.label === dimension.a || object.label === dimension.b ? [`part-${row.part.index}-object-${i}`] : [],
  );
  return new Set(ids);
}

type MarkTone = "normal" | "defect" | "warn";

function markTone(verdict: Verdict): MarkTone {
  const { tone } = VERDICT[verdict];
  return tone === "normal" || tone === "defect" ? tone : "warn";
}

/** The parts of one frame: each fit in the colour of its worst dimension, or neutral where no
 * dimension uses it, and each part named. */
export function frameOverlay(
  recipe: Recipe,
  frame: InspectedFrameOut,
  selected: ReadonlySet<string>,
  hovered: ReadonlySet<string>,
): MeasurePrimitive[] {
  return frame.parts.flatMap((part) => {
    const worst = (id: string): MarkTone | undefined => {
      const tones = part.dimensions.flatMap((dimension) => {
        const row = { key: "", frame, part, dimension };
        return objectIds(recipe, row).has(id) ? [markTone(verdictOf(row))] : [];
      });
      return tones.includes("defect") ? "defect" : tones.includes("warn") ? "warn" : tones[0];
    };
    const all = toMeasurePrimitives(part.overlay ?? []);
    const isFit = (p: MeasurePrimitive) => p.kind === "circle" || p.kind === "segment";
    const fitted = new Set(all.filter(isFit).map((p) => p.id));
    const marks = all.flatMap((p): MeasurePrimitive[] => {
      const id = p.id ?? "";
      const state: OverlayState = selected.has(id) ? "selected" : hovered.has(id) ? "hover" : "default";
      if (isFit(p)) {
        const { tone: _fitted, ...mark } = p;
        const tone = worst(id);
        return [{ ...mark, state, ...(tone && { tone }) }];
      }
      // The calipers of every object would hide the part. One without a fit has nothing else.
      return state === "default" && fitted.has(p.id) ? [] : [{ ...p, ...(state === "hover" && { state }) }];
    });
    if (part.pose == null) return marks;
    const label = `${part.index + 1}: ${VERDICT[part.verdict].label}`;
    const { x, y } = part.pose;
    return [...marks, { kind: "point", x, y, cross: true, tone: markTone(part.verdict), label }];
  });
}

/** The row a point of the canvas means: the first that uses the object nearest to it. */
export function pickRow(
  recipe: Recipe,
  rows: readonly ResultRow[],
  overlay: readonly MeasurePrimitive[],
  point: Point,
  tolerance: number,
): string | null {
  const id = nearestMeasurePrimitive(overlay, point, tolerance, 1)?.id;
  if (id === undefined) return null;
  return rows.find((row) => objectIds(recipe, row).has(id))?.key ?? null;
}

/** The box around the marks with these ids, or null when nothing of them is drawn. */
export function overlayBounds(overlay: readonly MeasurePrimitive[], ids: ReadonlySet<string>): Rect | null {
  const boxes = overlay.flatMap((p): Rect[] => {
    if (!ids.has(p.id ?? "")) return [];
    if (p.kind === "caliper") return [boxBounds(p)];
    if (p.kind === "circle") return [{ x: p.cx - p.r, y: p.cy - p.r, width: 2 * p.r, height: 2 * p.r }];
    return [];
  });
  if (boxes.length === 0) return null;
  const x = Math.min(...boxes.map((b) => b.x));
  const y = Math.min(...boxes.map((b) => b.y));
  const right = Math.max(...boxes.map((b) => b.x + b.width));
  const bottom = Math.max(...boxes.map((b) => b.y + b.height));
  return { x, y, width: right - x, height: bottom - y };
}
