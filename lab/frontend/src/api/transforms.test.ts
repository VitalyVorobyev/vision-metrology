import { expect, it } from "vitest";

import { formatMeasurement, parseMatchLimit, rectToRoi } from "./transforms";

it("makes the same region of a rectangle dragged in any direction", () => {
  for (const [x0, y0, x1, y1] of [[10, 20, 50, 80], [50, 80, 10, 20], [50, 20, 10, 80]] as const) {
    expect(rectToRoi(x0, y0, x1, y1)).toEqual([10, 20, 40, 60]);
  }
  expect(rectToRoi(5, 5, 5, 5)).toEqual([5, 5, 0, 0]);
});

it("formats the value of the unit asked for, or a dash", () => {
  expect(formatMeasurement("px", 39.988, 40.512, 2)).toBe("39.99 px");
  expect(formatMeasurement("mm", 39.988, 40.512, 2)).toBe("40.51 mm");
  expect(formatMeasurement("mm", 39.988, null)).toBe("—");
  expect(formatMeasurement("mm", 39.988, undefined)).toBe("—");
  expect(formatMeasurement("px", null, 40.5)).toBe("—");
});

it("tells no limit from a limit and from what is neither", () => {
  expect(parseMatchLimit("")).toEqual({ matchLimit: null, validMatchLimit: true });
  expect(parseMatchLimit("3")).toEqual({ matchLimit: 3, validMatchLimit: true });
  for (const input of ["0", "-1", "1.5", "NaN", "9007199254740992"]) {
    expect(parseMatchLimit(input).validMatchLimit, input).toBe(false);
  }
});
