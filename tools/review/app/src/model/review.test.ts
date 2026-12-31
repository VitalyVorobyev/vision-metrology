import { expect, it } from "vitest";

import type { ResultLayer, ReviewCase, Run } from "./api";
import { changedSettings, factsOf, nearest, nextUnreviewed, pickRun } from "./review";

const run = (name: string, ...cases: string[]): Run => ({ name, cases, date: "", library: { version: "1", commit: null } });
const layer = (id: string, items: number[][], rest: Partial<ResultLayer> = {}): ResultLayer => ({
  id,
  label: id,
  shape: "lines",
  items,
  colour: "feature",
  dashed: false,
  visible: true,
  facts: {},
  ...rest,
});

it("shows the wanted run, else the newest that holds the case and was not a try", () => {
  const runs = [run("try-1", "a"), run("new", "a", "b"), run("old", "a", "b")];
  expect(pickRun(runs, "a", null)).toBe("new");
  expect(pickRun(runs, "a", "try-1")).toBe("try-1");
  expect(pickRun(runs, "b", "try-1")).toBe("new");
  expect(pickRun(runs, "a", null, "new")).toBe("old");
  expect(pickRun(runs, "c", null)).toBeNull();
});

it("goes on to the next case without a verdict, round the end, and stops when there is none", () => {
  const cases = ["a", "b", "c"].map((id) => ({ id }) as ReviewCase);
  const done = { verdict: "good", verdict_run: "r", comment: "", remarks: [] } as const;
  const said = { b: { ...done, remarks: [] } };
  expect(nextUnreviewed(cases, said, "a")).toBe("c");
  expect(nextUnreviewed(cases, said, "c")).toBe("a");
  expect(nextUnreviewed(cases, { ...said, a: said.b }, "c")).toBeNull();
});

it("finds the nearest result along a line, not only at its points, and not what the operator was given", () => {
  const layers = [
    layer("given", [[5, 1, 6, 1]], { colour: "structure" }),
    layer(
      "line",
      [
        [0, 0, 0, 9],
        [0, 3, 10, 3],
      ],
      { facts: { length: [9, 10] } },
    ),
    layer("point", [[5, 8]], { shape: "points" }),
  ];
  expect(nearest(layers, 5, 1)).toEqual({ id: "line:1", distance: 2 });
  expect(nearest(layers, 5, 7)).toEqual({ id: "point:0", distance: 1 });
  expect(nearest([], 0, 0)).toBeNull();
  expect(factsOf(layers, "line:1")).toEqual({ label: "line", facts: [["length", "10"]] });
});

it("reads typed settings by the type of their default", () => {
  const defaults = { level: 128, limit: null, holes: false, method: "otsu" };
  const read = (typed: Record<string, string>) => changedSettings({ ...defaults, level: 70 }, defaults, typed);
  expect(read({ level: "90", limit: "5.5", holes: "true", method: "fixed" })).toEqual({
    changed: { level: 90, limit: 5.5, holes: true, method: "fixed" },
    errors: {},
  });
  expect(read({ level: "70", limit: "", holes: "false" }).changed).toEqual({});
  expect(Object.keys(read({ level: "", limit: "x", holes: "maybe" }).errors)).toEqual(["level", "limit", "holes"]);
});
