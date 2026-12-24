/**
 * A recipe being written: its objects and dimensions as the editor changes them.
 *
 * What a recipe may say is decided by the backends when it is saved (`recipe_schemas.py`,
 * `recipe.rs`). Here is only what keeps a draft consistent while it is edited, and the
 * geometry of a box drawn on the model's own image.
 */

import type { MeasurePrimitive } from "@vitavision/stage2d";

import type {
  DimensionIn,
  DimensionKind,
  ImageCheckOut,
  ImageLimitsIn,
  MeasureObjectIn,
  ModelOut,
  RecipeIn,
  RecipeOut,
  Roi,
} from "../api/backend";

export type ObjectKind = MeasureObjectIn["kind"];

/** Each dimension by its name, with the objects it is between. */
export const DIMENSION_KINDS: Record<DimensionKind, { label: string; operands: ObjectKind[] }> = {
  diameter: { label: "Diameter", operands: ["circle"] },
  point_point_distance: { label: "Distance, centre to centre", operands: ["circle", "circle"] },
  circle_circle_distance: { label: "Distance, circle to circle", operands: ["circle", "circle"] },
  point_line_distance: { label: "Distance, centre to line", operands: ["circle", "line"] },
  line_circle_distance: { label: "Distance, line to circle", operands: ["line", "circle"] },
  gap: { label: "Gap between two lines", operands: ["line", "line"] },
  line_line_angle: { label: "Smaller angle, 0–90°", operands: ["line", "line"] },
  parallelism: { label: "Parallelism", operands: ["line", "line"] },
  perpendicularity: { label: "Perpendicularity", operands: ["line", "line"] },
  concentricity: { label: "Concentricity", operands: ["circle", "circle"] },
};

export function emptyObject(kind: ObjectKind): MeasureObjectIn {
  const base = { n_calipers: 16, caliper_half_len: 15, caliper_half_width: 6, label: kind };
  return kind === "circle" ? { kind, ...base, cx: 0, cy: 0, r: 30 } : { kind, ...base, ax: 0, ay: 0, bx: 50, by: 0 };
}

/** `wanted`, or that with the first free number after it. */
export function freeName(wanted: string, taken: Iterable<string | null | undefined>): string {
  const used = new Set(taken);
  if (!used.has(wanted)) return wanted;
  let n = 2;
  while (used.has(`${wanted} ${n}`)) n += 1;
  return `${wanted} ${n}`;
}

export function emptyDraft(model: ModelOut, names: Iterable<string>): RecipeIn {
  return {
    name: freeName("recipe", names),
    model: { id: model.id },
    calibration: null,
    unit: "px",
    search: { min_score: 0.7 },
    parts_per_frame: 1,
    objects: [],
    dimensions: [],
    min_used: 0.75,
    image_limits: {},
  };
}

/** What a stored recipe says, without what the lab adds to it. */
export function draftOf(stored: RecipeOut): RecipeIn {
  const { format: _format, format_version: _formatVersion, version: _version, ...draft } = stored.recipe;
  return draft;
}

/** The value of the option that stands for a replaced one, which is not the present one. */
export const REPLACED = "replaced";

/** Whether the lab holds another model or calibration under the id than the recipe was made
 * with. It is used only after the user has chosen it again, which takes the hash away. */
export function isReplaced(kind: "model" | "calibration", draft: RecipeIn, stored: RecipeOut | null): boolean {
  const ref = draft[kind];
  return ref?.sha256 != null && !!stored?.problems.includes(`${kind} ${ref.id} is not the one the recipe was made with`);
}

/** A model point or, with `sign` -1, an image point, across the pose the model was taught at. */
function turned(model: ModelOut, x: number, y: number, sign: 1 | -1): [number, number] {
  const [ox, oy] = model.origin;
  const c = Math.cos(model.reference_angle);
  const s = sign * Math.sin(model.reference_angle);
  return [ox + c * (x - ox) - s * (y - oy), oy + s * (x - ox) + c * (y - oy)];
}

/**
 * The object a box on the model's own image is drawn around: a circle that fills it, or the
 * line along its longer side, with calipers that reach across it.
 */
export function objectFromBox(kind: ObjectKind, box: Roi, model: ModelOut, label: string): MeasureObjectIn {
  const [x, y, w, h] = box;
  const round = (v: number) => Math.round(v * 100) / 100;
  const at = (px: number, py: number) => turned(model, px, py, -1).map(round) as [number, number];
  if (kind === "circle") {
    const [cx, cy] = at(x + w / 2, y + h / 2);
    const r = (w + h) / 4;
    return withoutOverlap({
      ...{ kind, label, cx, cy, r: round(r), n_calipers: 16 },
      ...{ caliper_half_len: round(Math.min(15, r / 3)), caliper_half_width: 6 },
    });
  }
  const along = w >= h;
  const [ax, ay] = along ? at(x, y + h / 2) : at(x + w / 2, y);
  const [bx, by] = along ? at(x + w, y + h / 2) : at(x + w / 2, y + h);
  return withoutOverlap({
    ...{ kind, label, ax, ay, bx, by, n_calipers: 16 },
    ...{ caliper_half_len: round(Math.max(1, Math.min(w, h) / 2)), caliper_half_width: 6 },
  });
}

/** Pixels from one caliper to the next. */
function spacing(obj: MeasureObjectIn): number {
  const length =
    obj.kind === "circle"
      ? (Math.abs((obj.arc?.[1] ?? 360) * (Math.PI / 180)) * (obj.r ?? 0))
      : Math.hypot((obj.bx ?? 0) - (obj.ax ?? 0), (obj.by ?? 0) - (obj.ay ?? 0));
  return length / Math.max(obj.n_calipers, 1);
}

/** Whether neighbouring calipers read the same pixels: their errors are then not independent. */
export function calipersOverlap(obj: MeasureObjectIn): boolean {
  return 2 * obj.caliper_half_width > spacing(obj);
}

function withoutOverlap(obj: MeasureObjectIn): MeasureObjectIn {
  const widest = Math.floor(spacing(obj) * 5) / 10;
  return { ...obj, caliper_half_width: Math.min(obj.caliper_half_width, widest) };
}

/** Rename an object, and the dimensions' references to it. */
export function renameObject(draft: RecipeIn, index: number, label: string): RecipeIn {
  const old = draft.objects[index]?.label;
  const shared = draft.objects.some((o, i) => i !== index && (o.label === old || o.label === label));
  const renamed = (ref: string) => (!shared && ref === old ? label : ref);
  return {
    ...draft,
    objects: draft.objects.map((o, i) => (i === index ? { ...o, label } : o)),
    dimensions: draft.dimensions.map((d) => ({ ...d, a: renamed(d.a), b: d.b == null ? null : renamed(d.b) })),
  };
}

/** `dimension` as another kind: only the settings that kind has, between objects that fit. */
export function withKind(dimension: DimensionIn, kind: DimensionKind, objects: MeasureObjectIn[]): DimensionIn {
  const [first, second] = DIMENSION_KINDS[kind].operands;
  const labels = (of: ObjectKind | undefined) => objects.filter((o) => o.kind === of).map((o) => o.label ?? "");
  const a = labels(first).includes(dimension.a) ? dimension.a : (labels(first)[0] ?? "");
  const others = labels(second).filter((label) => label !== a);
  const b = dimension.b != null && others.includes(dimension.b) ? dimension.b : (others[0] ?? "");
  const { name, nominal, lower, upper, k } = dimension;
  // An allowance is in the unit of the limits, and degrees say nothing about a length.
  const sameUnit = (kind === "line_line_angle") === (dimension.kind === "line_line_angle");
  return {
    ...{ name, kind, a, b: second === undefined ? null : b, nominal, lower: lower ?? null, upper: upper ?? null, k },
    allowance: sameUnit ? dimension.allowance : 0,
    ...(kind === "gap" ? { width: "middle", reference: "mean", max_angle_deg: 5 } : {}),
    ...(kind === "parallelism" || kind === "perpendicularity" ? { length: dimension.length ?? null } : {}),
  };
}

/** A first dimension: a diameter where there is a circle, else between two lines. */
export function newDimension(draft: RecipeIn): DimensionIn {
  const kind = draft.objects.some((o) => o.kind === "circle") ? "diameter" : "gap";
  const name = freeName("dimension", draft.dimensions.map((d) => d.name));
  return withKind({ name, kind, a: "", nominal: 0, lower: null, upper: null, k: 2, allowance: 0 }, kind, draft.objects);
}

/** `draft` in millimetres with a calibration, or in pixels without one. An allowance in the other
 * unit would look like one and mean nothing, so it is taken out. */
export function withCalibration(draft: RecipeIn, calibration: RecipeIn["calibration"] | null): RecipeIn {
  const unit = calibration == null ? "px" : "mm";
  const dimensions =
    unit === draft.unit
      ? draft.dimensions
      : draft.dimensions.map((d) => (dimensionUnit(d.kind, unit) === "deg" ? d : { ...d, allowance: 0 }));
  return { ...draft, calibration: calibration ?? null, unit, dimensions };
}

/** The labels of the objects that no dimension is between: whatever they show, the part passes. */
export function unusedObjects({ objects, dimensions }: Pick<RecipeIn, "objects" | "dimensions">): ReadonlySet<string> {
  const used = new Set(dimensions.flatMap((d) => [d.a, d.b]));
  const labels = dimensions.length === 0 ? [] : objects.map((o) => o.label ?? "");
  return new Set(labels.filter((label) => !used.has(label)));
}

/** The unit a dimension's limits are in. */
export function dimensionUnit(kind: DimensionKind, unit: RecipeIn["unit"]): "px" | "mm" | "deg" {
  return kind === "line_line_angle" ? "deg" : unit;
}

/** The objects over the image the model was taught on. */
export function nominalOverlay(objects: MeasureObjectIn[], model: ModelOut): MeasurePrimitive[] {
  return objects.map((obj, i) => {
    const common = { id: `object-${i}`, role: "model" as const, label: obj.label ?? "" };
    if (obj.kind === "circle") {
      const [cx, cy] = turned(model, obj.cx ?? 0, obj.cy ?? 0, 1);
      return { kind: "circle", ...common, cx, cy, r: obj.r ?? 0 };
    }
    const [x1, y1] = turned(model, obj.ax ?? 0, obj.ay ?? 0, 1);
    const [x2, y2] = turned(model, obj.bx ?? 0, obj.by ?? 0, 1);
    return { kind: "segment", ...common, x1, y1, x2, y2 };
  });
}

/** Limits a little looser than a good frame needs: a later frame is never quite the same. */
export function limitsFrom(check: ImageCheckOut): ImageLimitsIn {
  const round = (v: number) => Number(v.toPrecision(3));
  const share = Math.max(check.clipped_dark, check.clipped_bright);
  return {
    max_clipped: round(Math.min(1, share + 0.01)),
    min_level: round(0.5 * check.percentile_99),
    min_sharpness: check.sharpness === null ? null : round(0.7 * check.sharpness),
  };
}
