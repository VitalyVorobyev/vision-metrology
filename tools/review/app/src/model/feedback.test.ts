import { expect, it } from "vitest";

import type { Feedback } from "./api";
import { EMPTY, feedbackReducer, merge, newRemark, record, type FeedbackAction } from "./feedback";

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

it("puts this window's unsaved edits on top of what another window saved", () => {
  const remark = (id: string, comment = "") => ({ ...newRemark({ x: 1, y: 2 }, null, { ...rest, id }), comment });
  const base = { ...EMPTY, comment: "old", remarks: [remark("both"), remark("mine-gone"), remark("theirs-gone"), remark("edited")] };
  const mine = {
    ...base,
    comment: "old, mine",
    remarks: [remark("both"), remark("theirs-gone"), remark("edited", "a"), remark("new-here")],
  };
  const theirs = {
    verdict: "wrong" as const,
    verdict_run: "a",
    comment: "theirs",
    remarks: [remark("both", "b"), remark("mine-gone"), remark("new-there")],
  };
  expect(merge(base, mine, theirs)).toEqual({
    verdict: "wrong",
    verdict_run: "a",
    comment: "theirs\nold, mine",
    remarks: [remark("both", "b"), remark("new-there"), remark("edited", "a"), remark("new-here")],
  });
  // A save that arrived but whose answer was lost comes back as the other window's.
  expect(merge(EMPTY, mine, mine)).toEqual(mine);
  // Nothing edited here: the other window's state, also when it took everything back.
  expect(merge(base, base, EMPTY)).toEqual(EMPTY);
});

it("keeps a comment shortened or cleared here while another window only added a remark", () => {
  const remark = (id: string, comment: string) => ({ ...newRemark({ x: 1, y: 2 }, null, { ...rest, id }), comment });
  const base = { ...EMPTY, comment: "whole case", remarks: [remark("a", "missing corner"), remark("b", "gone")] };
  const mine = { ...base, comment: "case", remarks: [remark("a", "corner"), remark("b", "")] };
  const theirs = { ...base, remarks: [...base.remarks, remark("new", "")] };
  expect(merge(base, mine, theirs)).toEqual({ ...mine, remarks: [...mine.remarks, remark("new", "")] });
});
