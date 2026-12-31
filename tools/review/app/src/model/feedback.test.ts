import { expect, it } from "vitest";

import type { Feedback } from "./api";
import { feedbackReducer, newRemark, record, type FeedbackAction } from "./feedback";

const rest = { id: "r1", run: "a", at: "2026-01-01T00:00:00Z", nearest: null };
const apply = (...actions: FeedbackAction[]) => actions.reduce(feedbackReducer, {} as Feedback);

it("keeps a verdict with the run it was given for, and takes both back", () => {
  const given = apply({ case: "c", type: "verdict", verdict: "wrong", run: "a" });
  expect(record(given, "c")).toMatchObject({ verdict: "wrong", verdict_run: "a" });
  expect(record(feedbackReducer(given, { case: "c", type: "verdict", verdict: null, run: "a" }), "c").verdict_run).toBeNull();
});

it("adds, edits and deletes a remark of one case only", () => {
  const remark = newRemark({ x: 1.234, y: 5 }, null, rest);
  let all = apply({ case: "other", type: "comment", text: "x" }, { case: "c", type: "add", remark });
  all = feedbackReducer(all, { case: "c", type: "edit", id: "r1", patch: { category: "missing" } });
  expect(record(all, "c").remarks).toEqual([{ kind: "pin", x: 1.23, y: 5, category: "missing", comment: "", ...rest }]);
  all = feedbackReducer(all, { case: "c", type: "delete", id: "r1" });
  expect(record(all, "c").remarks).toEqual([]);
  expect(record(all, "other").comment).toBe("x");
});

it("makes the same box whichever corner the drag starts from", () => {
  const box = newRemark({ x: 10, y: 20 }, { x: 4, y: 28 }, rest);
  expect(box).toMatchObject({ kind: "box", x: 4, y: 20, width: 6, height: 8 });
  expect(newRemark({ x: 4, y: 28 }, { x: 10, y: 20 }, rest)).toEqual(box);
});

it("sends only the fields that the server takes", () => {
  const stored = { c: { verdict: "good", verdict_run: "a", comment: "", remarks: [], schema: "s", saved: "t" } } as unknown as Feedback;
  expect(Object.keys(record(stored, "c")).sort()).toEqual(["comment", "remarks", "verdict", "verdict_run"]);
});
