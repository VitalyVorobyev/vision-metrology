/**
 * The feedback in the page, saved while the reviewer works: an edit marks its case, and a short
 * time later the marked cases go to the server. A failed save keeps the edits and tries again.
 * When another window has saved the case since, its state is loaded, this window's own unsaved
 * edits are put on top, and the result is saved.
 */

import { useCallback, useEffect, useRef, useState } from "react";

import { api, ApiError, message, type Feedback, type Newer } from "./api";
import { EMPTY, feedbackReducer, merge, record, type FeedbackAction } from "./feedback";

export type SaveState = { kind: "saved"; at: Date | null } | { kind: "pending" } | { kind: "saving" } | { kind: "failed"; error: string };

const DEBOUNCE_MS = 400;
const RETRY_MS = 4000;

export function useFeedback(initial: Feedback, initialVersions: Record<string, string>, onMerged: () => void) {
  const [feedback, setFeedback] = useState(initial);
  const [save, setSave] = useState<SaveState>({ kind: "saved", at: null });
  const current = useRef(initial);
  /** What the server holds, as far as this window knows, with its version. */
  const stored = useRef(initial);
  const versions = useRef<Record<string, string | null>>(initialVersions);
  /** Case to save → version of its last edit. */
  const dirty = useRef(new Map<string, number>());
  const version = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const saving = useRef(false);
  const merges = useRef(onMerged);

  const flush = useCallback(async function run(): Promise<void> {
    if (saving.current || dirty.current.size === 0) return;
    saving.current = true;
    setSave({ kind: "saving" });
    const sent = new Map(dirty.current);
    let failed: string | null = null;
    for (const [id, v] of sent) {
      const what = record(current.current, id);
      try {
        const saved = await api.save(id, what, versions.current[id] ?? null);
        stored.current = { ...stored.current, [id]: what };
        versions.current = { ...versions.current, [id]: saved.version };
        // A case edited again while the request was on its way stays marked.
        if (dirty.current.get(id) === v) dirty.current.delete(id);
      } catch (error) {
        if (error instanceof ApiError && error.status === 409) {
          // The case stays marked, so the merged feedback is saved next.
          const newer = error.body as Newer;
          const theirs = newer.feedback ?? EMPTY;
          const merged = merge(record(stored.current, id), record(current.current, id), theirs);
          stored.current = { ...stored.current, [id]: theirs };
          versions.current = { ...versions.current, [id]: newer.version };
          current.current = { ...current.current, [id]: merged };
          setFeedback(current.current);
          merges.current();
        } else failed = message(error);
      }
    }
    saving.current = false;
    if (failed !== null) setSave({ kind: "failed", error: failed });
    else setSave(dirty.current.size > 0 ? { kind: "pending" } : { kind: "saved", at: new Date() });
    if (dirty.current.size > 0) {
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => void run(), failed !== null ? RETRY_MS : 50);
    }
  }, []);

  const dispatch = useCallback(
    (action: FeedbackAction) => {
      const next = feedbackReducer(current.current, action);
      current.current = next;
      setFeedback(next);
      dirty.current.set(action.case, ++version.current);
      setSave((s) => (s.kind === "failed" ? s : { kind: "pending" }));
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => void flush(), DEBOUNCE_MS);
    },
    [flush],
  );

  // Leaving with unsaved edits asks first.
  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => {
      if (dirty.current.size > 0) event.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => {
      window.removeEventListener("beforeunload", warn);
      if (timer.current) clearTimeout(timer.current);
    };
  }, []);

  return { feedback, dispatch, save };
}
