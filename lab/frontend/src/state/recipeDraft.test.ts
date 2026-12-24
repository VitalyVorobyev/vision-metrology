import { describe, expect, it } from "vitest";

import type { ModelOut, RecipeIn } from "../api/backend";
import {
  calipersOverlap,
  emptyDraft,
  emptyObject,
  limitsFrom,
  newDimension,
  nominalOverlay,
  objectFromBox,
  renameObject,
  unusedObjects,
  withCalibration,
  withKind,
} from "./recipeDraft";

const MODEL = { id: "model-1", origin: [100, 50], reference_angle: 0 } as unknown as ModelOut;
const TURNED = { ...MODEL, reference_angle: Math.PI / 2 };

const circle = (label: string) => ({ ...emptyObject("circle"), label });
const line = (label: string) => ({ ...emptyObject("line"), label });

function draft(change: Partial<RecipeIn>): RecipeIn {
  return { ...emptyDraft(MODEL, []), ...change };
}

describe("an object from a box", () => {
  it("is the circle that fills it", () => {
    const made = objectFromBox("circle", [110, 40, 20, 20], MODEL, "bore");
    expect(made).toMatchObject({ kind: "circle", label: "bore", cx: 120, cy: 50, r: 10 });
  });

  it("is the line along its longer side, with calipers across it", () => {
    const flat = objectFromBox("line", [10, 20, 80, 12], MODEL, "top");
    expect(flat).toMatchObject({ ax: 10, ay: 26, bx: 90, by: 26, caliper_half_len: 6 });
    const upright = objectFromBox("line", [10, 20, 12, 80], MODEL, "left");
    expect(upright).toMatchObject({ ax: 16, ay: 20, bx: 16, by: 100, caliper_half_len: 6 });
  });

  it("never has calipers that share pixels", () => {
    for (const size of [8, 20, 60, 400]) {
      expect(calipersOverlap(objectFromBox("circle", [0, 0, size, size], MODEL, "c"))).toBe(false);
      expect(calipersOverlap(objectFromBox("line", [0, 0, size, 6], MODEL, "l"))).toBe(false);
    }
    expect(calipersOverlap({ ...emptyObject("circle"), r: 10 })).toBe(true);
  });

  it("is drawn where the box was, also for a model with a reference angle", () => {
    const made = objectFromBox("circle", [110, 40, 20, 20], TURNED, "bore");
    // The model's frame is turned back about its origin.
    expect(made.cx).toBeCloseTo(100);
    expect(made.cy).toBeCloseTo(30);
    const [mark] = nominalOverlay([made], TURNED);
    if (mark?.kind !== "circle") throw new Error("a circle is drawn as one");
    expect(mark.cx).toBeCloseTo(120);
    expect(mark.cy).toBeCloseTo(50);
  });
});

describe("a dimension", () => {
  const objects = [circle("a"), line("l"), circle("b"), line("m")];

  it("starts between objects that fit", () => {
    expect(newDimension(draft({ objects }))).toMatchObject({ kind: "diameter", a: "a", b: null });
    expect(newDimension(draft({ objects: [line("l"), line("m")] }))).toMatchObject({ kind: "gap", a: "l", b: "m" });
  });

  it("keeps the objects that still fit another kind, and only the settings it has", () => {
    const gap = withKind(newDimension(draft({ objects })), "gap", objects);
    expect(gap).toMatchObject({ a: "l", b: "m", width: "middle", reference: "mean", max_angle_deg: 5 });
    const distance = withKind({ ...gap, nominal: 7, upper: 8 }, "point_line_distance", objects);
    expect(distance).toMatchObject({ a: "a", b: "m", nominal: 7, upper: 8 });
    expect(distance).not.toHaveProperty("width");
    expect(withKind(distance, "point_point_distance", objects)).toMatchObject({ a: "a", b: "b" });
    expect(withKind(distance, "parallelism", objects)).toHaveProperty("length", null);
  });

  it("keeps its allowance as another kind", () => {
    const made = newDimension(draft({ objects }));
    expect(made.allowance).toBe(0);
    expect(withKind({ ...made, allowance: 0.2 }, "gap", objects).allowance).toBe(0.2);
    // Degrees and pixels: an allowance in one says nothing in the other.
    expect(withKind({ ...made, allowance: 0.2 }, "line_line_angle", objects).allowance).toBe(0);
  });

  it("loses its allowance with the unit it was in, unless that is degrees", () => {
    const made = { ...newDimension(draft({ objects })), allowance: 0.2 };
    const angle = { ...withKind(made, "line_line_angle", objects), allowance: 0.3 };
    const before = draft({ objects, dimensions: [made, angle] });
    const inMm = withCalibration(before, { id: "cal-1", camera_index: 0 });
    expect(inMm).toMatchObject({ unit: "mm", dimensions: [{ allowance: 0 }, { allowance: 0.3 }] });
    const set = { ...inMm, dimensions: [{ ...made, allowance: 0.01 }] };
    expect(withCalibration(set, { id: "cal-1", camera_index: 1 }).dimensions[0]!.allowance).toBe(0.01);
    expect(withCalibration(set, null)).toMatchObject({ unit: "px", dimensions: [{ allowance: 0 }] });
  });

  it("leaves the objects that decide nothing", () => {
    const dimensions = [withKind(newDimension(draft({ objects })), "point_line_distance", objects)];
    expect([...unusedObjects(draft({ objects, dimensions }))]).toEqual(["b", "m"]);
    expect(unusedObjects(draft({ objects })).size).toBe(0);
  });

  it("follows an object that is renamed", () => {
    const before = draft({ objects, dimensions: [withKind(newDimension(draft({ objects })), "concentricity", objects)] });
    const after = renameObject(before, 2, "bore");
    expect(after.objects[2]!.label).toBe("bore");
    expect(after.dimensions[0]).toMatchObject({ a: "a", b: "bore" });
  });

  it("does not follow a name while two objects have it", () => {
    const before = draft({ objects, dimensions: [newDimension(draft({ objects }))] });
    // "b" becomes "a" on the way to "ab": the diameter stays that of the first.
    const after = renameObject(renameObject(before, 2, "a"), 2, "ab");
    expect(after.dimensions[0]).toMatchObject({ a: "a" });
  });
});

it("sets the image limits looser than the frame they come from", () => {
  const check = {
    ...{ clipped_dark: 0.002, clipped_bright: 0.05, mean: 120, percentile_1: 4, median: 118 },
    ...{ percentile_99: 230, sharpness: 0.4 },
  };
  expect(limitsFrom(check)).toEqual({ max_clipped: 0.06, min_level: 115, min_sharpness: 0.28 });
  expect(limitsFrom({ ...check, clipped_bright: 1, sharpness: null })).toMatchObject({
    max_clipped: 1,
    min_sharpness: null,
  });
});
