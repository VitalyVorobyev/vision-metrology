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
