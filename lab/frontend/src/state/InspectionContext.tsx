/**
 * What the Inspect steps share: the recipe in hand, its unsaved draft, and the last run.
 *
 * It lives above the routes, so that a run goes on while another screen is open.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

import { getBackend } from "../api/backend";
import type { RecipeIn, RecipeListOut, RecipeOut } from "../api/backend";
import { runInspection, type FrameSource, type InspectionRun } from "./inspection";
import { draftOf } from "./recipeDraft";

interface InspectionState {
  recipes: RecipeOut[];
  unreadable: RecipeListOut["unreadable"];
  listError: string | null;
  /** The stored recipe in hand, or `null` for a new one and for none. */
  stored: RecipeOut | null;
  /** What the editor holds. */
  draft: RecipeIn | null;
  setDraft: (draft: RecipeIn) => void;
  /** Whether the draft differs from what is stored. */
  unsaved: boolean;
  /** Take a stored recipe in hand, a new draft, or nothing. */
  open: (recipe: RecipeOut | RecipeIn | null) => void;

  run: InspectionRun | null;
  start: (recipe: RecipeOut, sources: FrameSource[]) => void;
  stop: () => void;
}

const Ctx = createContext<InspectionState | null>(null);

const NONE: RecipeListOut = { recipes: [], unreadable: [] };

export function InspectionProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const query = useQuery({ queryKey: ["recipes"], queryFn: () => getBackend().listRecipes() });
  const { recipes, unreadable } = query.data ?? NONE;

  const [openId, setOpenId] = useState<string | null>(null);
  const [edited, setEdited] = useState<RecipeIn | null>(null);
  const stored = recipes.find((r) => r.id === openId) ?? null;
  const saved = useMemo(() => (stored === null ? null : draftOf(stored)), [stored]);
  const draft = edited ?? saved;
  const unsaved = edited !== null && (saved === null || JSON.stringify(edited) !== JSON.stringify(saved));

  const open = useCallback((recipe: RecipeOut | RecipeIn | null) => {
    const isStored = recipe !== null && "id" in recipe;
    setOpenId(isStored ? recipe.id : null);
    setEdited(isStored ? null : recipe);
  }, []);

  const [run, setRun] = useState<InspectionRun | null>(null);
  const runningRef = useRef<AbortController | null>(null);

  const stop = useCallback(() => {
    runningRef.current?.abort();
    setRun((current) => (current?.state === "running" ? { ...current, state: "stopped" } : current));
  }, []);

  const start = useCallback(
    (recipe: RecipeOut, sources: FrameSource[]) => {
      runningRef.current?.abort();
      const controller = new AbortController();
      runningRef.current = controller;
      const { signal } = controller;
      setRun({ recipe: recipe.recipe, frames: [], total: sources.length, state: "running", error: null });
      /** Change the run, unless another has taken its place. */
      const update = (change: (current: InspectionRun) => InspectionRun) => {
        if (!signal.aborted) setRun((current) => (current === null ? null : change(current)));
      };
      runInspection(
        getBackend(),
        recipe,
        sources,
        (frame) => update((current) => ({ ...current, frames: [...current.frames, frame] })),
        signal,
      )
        .then(() => update((current) => ({ ...current, state: "done" })))
        .catch((error: unknown) => {
          const why = error instanceof Error ? error.message : String(error);
          update((current) => ({ ...current, state: "stopped", error: why }));
          // The recipe may have changed under the run.
          void queryClient.invalidateQueries({ queryKey: ["recipes"] });
        })
        // A run over a folder opens its images.
        .finally(() => void queryClient.invalidateQueries({ queryKey: ["images"] }));
    },
    [queryClient],
  );

  const listError = query.isError ? query.error.message : null;
  const value = useMemo<InspectionState>(
    () => ({
      ...{ recipes, unreadable, listError, stored, draft, setDraft: setEdited, unsaved, open },
      ...{ run, start, stop },
    }),
    [recipes, unreadable, listError, stored, draft, unsaved, open, run, start, stop],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useInspection(): InspectionState {
  const ctx = useContext(Ctx);
  if (ctx === null) throw new Error("useInspection must be used inside <InspectionProvider>.");
  return ctx;
}
