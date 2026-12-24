import { expect, it } from "vitest";

import { toggleSequence, trajectorySeries } from "./MotionTab";

it("adds a frame at the end of the sequence, and takes it out again", () => {
  expect(toggleSequence(["img-1"], "img-2")).toEqual(["img-1", "img-2"]);
  expect(toggleSequence(["img-1", "img-2", "img-3"], "img-2")).toEqual(["img-1", "img-3"]);
});

it("draws the cumulative motion by frame", () => {
  expect(trajectorySeries({ cumulative_x: [0, 2, 5], cumulative_y: [0, -1, -1.5] })).toEqual([
    { name: "cumulative dx", points: [{ x: 0, y: 0 }, { x: 1, y: 2 }, { x: 2, y: 5 }] },
    { name: "cumulative dy", points: [{ x: 0, y: 0 }, { x: 1, y: -1 }, { x: 2, y: -1.5 }] },
  ]);
});
