import { expect, it } from "vitest";

import { cropOutputSize, validityTone } from "./AlignTab";

it("warns of a crop at 90 % valid and marks it at half", () => {
  const tones = [1, 0.91, 0.9, 0.51, 0.5, 0].map(validityTone);
  expect(tones).toEqual(["normal", "normal", "warning", "warning", "defect", "defect"]);
});

it("sizes a crop by its rectangle and scale, at least one pixel", () => {
  expect(cropOutputSize([10, -20, 30, 15], 2)).toEqual([60, 30]);
  expect(cropOutputSize([0, 0, 0.1, 0.1], 0.1)).toEqual([1, 1]);
});
