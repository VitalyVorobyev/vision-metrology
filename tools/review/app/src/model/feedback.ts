/** What the reviewer says about each case, and every edit of it, as a pure reducer. */

import type { CaseFeedback, Feedback, Remark, Verdict } from "./api";

export type FeedbackAction = { case: string } & (
  | { type: "verdict"; verdict: Verdict | null; run: string }
  | { type: "comment"; text: string }
  | { type: "add"; remark: Remark }
  | { type: "edit"; id: string; patch: Partial<Pick<Remark, "category" | "comment">> }
  | { type: "delete"; id: string }
);

export const EMPTY: CaseFeedback = { verdict: null, verdict_run: null, comment: "", remarks: [] };

/** One case's feedback with only the fields that the server takes back. */
export function record(feedback: Feedback, id: string): CaseFeedback {
  const { verdict, verdict_run, comment, remarks } = feedback[id] ?? EMPTY;
  return { verdict, verdict_run, comment, remarks };
}

function edit(was: CaseFeedback, action: FeedbackAction): CaseFeedback {
  switch (action.type) {
    case "verdict":
      return { ...was, verdict: action.verdict, verdict_run: action.verdict === null ? null : action.run };
    case "comment":
      return { ...was, comment: action.text };
    case "add":
      return { ...was, remarks: [...was.remarks, action.remark] };
    case "edit":
      return { ...was, remarks: was.remarks.map((r) => (r.id === action.id ? { ...r, ...action.patch } : r)) };
    case "delete":
      return { ...was, remarks: was.remarks.filter((r) => r.id !== action.id) };
  }
}

export function feedbackReducer(feedback: Feedback, action: FeedbackAction): Feedback {
  return { ...feedback, [action.case]: edit(record(feedback, action.case), action) };
}

function mergeText(base: string, mine: string, theirs: string): string {
  if (mine === base) return theirs;
  if (theirs === base) return mine; // First: a text that this window shortened is part of the old one.
  if (theirs.includes(mine)) return theirs;
  if (mine.includes(theirs)) return mine;
  return `${theirs}\n${mine}`;
}

/** What another window saved (`theirs`) with this window's own unsaved edits, which are the
 * differences of `mine` from `base`. No text is lost: a remark that one side deleted and the other
 * edited stays, and two different comments are joined. */
export function merge(base: CaseFeedback, mine: CaseFeedback, theirs: CaseFeedback): CaseFeedback {
  const find = (f: CaseFeedback, id: string) => f.remarks.find((r) => r.id === id);
  const edited = (r: Remark, was: Remark) => r.category !== was.category || r.comment !== was.comment;
  const remarks = theirs.remarks.flatMap((r): Remark[] => {
    const own = find(mine, r.id);
    const was = find(base, r.id);
    if (!own) return was && !edited(r, was) ? [] : [r];
    const category = own.category === (was ?? r).category ? r.category : own.category;
    return [{ ...r, category, comment: mergeText(was?.comment ?? "", own.comment, r.comment) }];
  });
  for (const own of mine.remarks) {
    const was = find(base, own.id);
    if (!find(theirs, own.id) && (!was || edited(own, was))) remarks.push(own);
  }
  const verdict = mine.verdict === base.verdict && mine.verdict_run === base.verdict_run ? theirs : mine;
  return {
    verdict: verdict.verdict,
    verdict_run: verdict.verdict_run,
    comment: mergeText(base.comment, mine.comment, theirs.comment),
    remarks,
  };
}

const round = (v: number) => Math.round(v * 100) / 100;

/** A pin at `from`, or a box when the pointer was dragged to `to`. */
export function newRemark(
  from: { x: number; y: number },
  to: { x: number; y: number } | null,
  rest: Pick<Remark, "run" | "at" | "id" | "nearest">,
): Remark {
  const start = to === null ? from : { x: Math.min(from.x, to.x), y: Math.min(from.y, to.y) };
  const size =
    to === null ? {} : { width: Math.max(0.01, round(Math.abs(to.x - from.x))), height: Math.max(0.01, round(Math.abs(to.y - from.y))) };
  return { kind: to === null ? "pin" : "box", x: round(start.x), y: round(start.y), ...size, category: null, comment: "", ...rest };
}
