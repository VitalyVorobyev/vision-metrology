/**
 * Writing a recipe: which model finds the part, what is measured on it, and the limits.
 *
 * On the image the model was taught from, the objects are drawn over it, and a box drawn there
 * becomes an object. The backend checks a recipe when it is saved and says what is wrong.
 */

import {
  Button,
  ConfirmDialog,
  Dialog,
  Disclosure,
  Empty,
  ErrorBox,
  Field,
  Input,
  NumberInput,
  Panel,
  Section,
  Select,
  Table,
} from "@vitavision/ui";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Copy, Download, Pencil, Plus, Trash2, Upload } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { getBackend } from "../../api/backend";
import type { ImageLimitsIn, RecipeIn, RecipeOut } from "../../api/backend";
import { fileName } from "../../state/inspection";
import { useInspection } from "../../state/InspectionContext";
import { useLab } from "../../state/LabContext";
import { emptyDraft, isReplaced, limitsFrom, nominalOverlay, REPLACED } from "../../state/recipeDraft";
import { CalibrationSection } from "./CalibrationSection";
import { DimensionsSection } from "./DimensionsSection";
import { InspectShell } from "./InspectShell";
import { ObjectsSection } from "./ObjectsSection";
import { SearchSection } from "./SearchSection";

export function RecipePage() {
  const { selectedImage, selectImage, models, images, roi, setRoi, setRoiMode, setOverlay } = useLab();
  const { stored, draft, setDraft } = useInspection();
  const modelReplaced = draft !== null && isReplaced("model", draft, stored);

  const model = models.find((m) => m.id === draft?.model.id) ?? null;
  const onTeachImage = model !== null && selectedImage?.id === model.image_id;

  // A box is an object here, or the region to search in, and not the region that was taught.
  const editing = draft !== null;
  useEffect(() => {
    setRoiMode(editing);
    if (editing) setRoi(null);
    return () => setRoiMode(false);
  }, [editing, setRoiMode, setRoi]);

  const overlay = useMemo(
    () => (draft === null || model === null || !onTeachImage ? [] : nominalOverlay(draft.objects, model)),
    [draft, model, onTeachImage],
  );
  useEffect(() => setOverlay(overlay), [overlay, setOverlay]);

  return (
    <InspectShell>
      <div className="flex flex-col gap-3">
        <RecipesPanel />
        {draft === null ? (
          <Empty>Choose a recipe, or start a new one.</Empty>
        ) : (
          <Panel title="Recipe">
            <div className="flex flex-col gap-4">
              <Section step={1} title="Part">
                <div className="flex flex-col gap-3">
                  <Field label="Model">
                    <Select
                      value={modelReplaced ? REPLACED : (model?.id ?? "")}
                      onValueChange={(id) => setDraft({ ...draft, model: { id } })}
                      options={[
                        ...models.map((m) => ({ value: m.id, label: `${m.id} (${m.image_id})` })),
                        ...(modelReplaced ? [{ value: REPLACED, label: `${draft.model.id} (replaced: choose again)` }] : []),
                      ]}
                      placeholder="Choose a model…"
                    />
                  </Field>
                  {model !== null && !onTeachImage && images.some((image) => image.id === model.image_id) && (
                    <Button size="sm" onClick={() => selectImage(model.image_id)}>
                      Show the image it was taught from
                    </Button>
                  )}
                  <SearchSection draft={draft} onChange={setDraft} box={roi} />
                </div>
              </Section>
              <CalibrationSection draft={draft} onChange={setDraft} replaced={isReplaced("calibration", draft, stored)} />
              <ObjectsSection draft={draft} onChange={setDraft} box={onTeachImage ? roi : null} onUsed={() => setRoi(null)} model={model} />
              <DimensionsSection draft={draft} onChange={setDraft} />
              <LimitsSection draft={draft} onChange={setDraft} imageId={selectedImage?.id ?? null} />
              <SaveBar />
            </div>
          </Panel>
        )}
      </div>
    </InspectShell>
  );
}

/** The recipes in the lab, and what is done with one as a whole. */
function RecipesPanel() {
  const backend = getBackend();
  const queryClient = useQueryClient();
  const { selectedModel } = useLab();
  const { recipes, unreadable, listError, stored, draft, unsaved, open } = useInspection();
  const fileInput = useRef<HTMLInputElement>(null);
  const [asking, setAsking] = useState<"rename" | "delete" | null>(null);
  const [name, setName] = useState("");
  /** What to do once the user gives up the unsaved changes. */
  const [leaving, setLeaving] = useState<(() => void) | null>(null);

  const refresh = () => queryClient.invalidateQueries({ queryKey: ["recipes"] });
  const action = useMutation({
    mutationFn: async (run: () => Promise<RecipeOut | null | undefined>) => {
      const result = await run();
      await refresh();
      return result;
    },
    onSuccess: (result) => {
      setAsking(null);
      if (result !== undefined) open(result);
    },
  });
  /** `then`, after asking when it would lose changes. */
  const leave = (then: () => void) => (unsaved ? setLeaving(() => then) : then());

  const id = stored?.id ?? "";
  return (
    <Panel
      title="Recipes"
      actions={
        <>
          <Button
            size="sm"
            variant="ghost"
            icon={<Plus />}
            disabled={selectedModel === null}
            title={selectedModel === null ? "Teach a model first" : undefined}
            onClick={() => leave(() => selectedModel && open(emptyDraft(selectedModel, recipes.map((r) => r.recipe.name))))}
          >
            New
          </Button>
          <Button size="sm" variant="ghost" icon={<Upload />} onClick={() => leave(() => fileInput.current?.click())}>
            Import…
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <input
          ref={fileInput}
          type="file"
          accept="application/json,.json"
          aria-label="Recipe file"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) action.mutate(async () => backend.importRecipe(await file.text()));
            e.target.value = "";
          }}
        />
        <Select
          aria-label="Recipe"
          value={id}
          onValueChange={(next) => leave(() => open(recipes.find((r) => r.id === next) ?? null))}
          options={recipes.map((r) => ({ value: r.id, label: `${r.recipe.name} (version ${r.recipe.version})` }))}
          placeholder={draft === null ? "Choose a recipe…" : "New recipe, not saved"}
        />
        {stored !== null && (
          <div className="flex flex-wrap gap-1">
            <Button
              size="sm"
              variant="ghost"
              icon={<Pencil />}
              disabled={unsaved}
              title={unsaved ? "Save the changes first" : undefined}
              onClick={() => {
                action.reset();
                setName(stored.recipe.name);
                setAsking("rename");
              }}
            >
              Rename
            </Button>
            <Button
              size="sm"
              variant="ghost"
              icon={<Copy />}
              onClick={() => leave(() => action.mutate(() => backend.duplicateRecipe(id)))}
            >
              Duplicate
            </Button>
            <Button
              size="sm"
              variant="ghost"
              icon={<Download />}
              disabled={unsaved}
              title={unsaved ? "Save the changes first" : undefined}
              onClick={() =>
                action.mutate(async () => {
                  const text = `${JSON.stringify(stored.recipe, null, 2)}\n`;
                  await backend.saveTextFile(fileName(stored.recipe, ".json"), text);
                  return undefined;
                })
              }
            >
              Export
            </Button>
            <Button
              size="sm"
              variant="ghost"
              icon={<Trash2 />}
              onClick={() => {
                action.reset();
                setAsking("delete");
              }}
            >
              Delete
            </Button>
          </div>
        )}
        {stored !== null && stored.problems.length > 0 && (
          <ErrorBox>This recipe cannot be run: {stored.problems.join("; ")}.</ErrorBox>
        )}
        {listError !== null && <ErrorBox>{listError}</ErrorBox>}
        {action.isError && asking !== "rename" && <ErrorBox>{action.error.message}</ErrorBox>}
        {unreadable.map((r) => (
          <ErrorBox key={r.id}>
            {r.id} cannot be read: {r.reason}
          </ErrorBox>
        ))}
      </div>

      <Dialog
        open={asking === "rename"}
        onOpenChange={(isOpen) => setAsking(isOpen ? "rename" : null)}
        title="Rename the recipe"
        footer={
          <Button
            variant="primary"
            loading={action.isPending}
            onClick={() => action.mutate(() => backend.renameRecipe(id, name))}
          >
            Rename
          </Button>
        }
      >
        <Field label="Name" error={action.isError ? action.error.message : undefined}>
          <Input value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        </Field>
      </Dialog>
      <ConfirmDialog
        open={asking === "delete"}
        onOpenChange={(isOpen) => setAsking(isOpen ? "delete" : null)}
        title={`Delete ${stored?.recipe.name ?? "the recipe"}?`}
        description="The recipe is deleted from the lab. Its model, its calibration and the frames stay."
        confirmLabel="Delete"
        destructive
        loading={action.isPending}
        onConfirm={() =>
          action.mutate(async () => {
            await backend.deleteRecipe(id);
            return null;
          })
        }
      />
      <ConfirmDialog
        open={leaving !== null}
        onOpenChange={(isOpen) => !isOpen && setLeaving(null)}
        title="Discard the changes?"
        description="The recipe in the editor has changes that are not saved."
        confirmLabel="Discard"
        destructive
        onConfirm={() => {
          leaving?.();
          setLeaving(null);
        }}
      />
    </Panel>
  );
}

/** Name and Save. Saving a changed recipe makes its next version. */
function SaveBar() {
  const queryClient = useQueryClient();
  const { stored, draft, setDraft, unsaved, open } = useInspection();
  const save = useMutation({
    mutationFn: async (recipe: RecipeIn) => {
      const backend = getBackend();
      const saved = stored === null ? await backend.createRecipe(recipe) : await backend.updateRecipe(stored.id, recipe);
      await queryClient.invalidateQueries({ queryKey: ["recipes"] });
      return saved;
    },
    onSuccess: open,
    // It may name a model or a calibration that was replaced since.
    onError: () => queryClient.invalidateQueries({ queryKey: ["recipes"] }),
  });
  if (draft === null) return null;
  return (
    <div className="flex flex-col gap-2 border-t border-line pt-3">
      <Field label="Name">
        <Input value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
      </Field>
      <Button variant="primary" disabled={!unsaved} loading={save.isPending} onClick={() => save.mutate(draft)}>
        {stored === null ? "Save" : unsaved ? `Save as version ${stored.recipe.version + 1}` : "Saved"}
      </Button>
      {save.isError && <ErrorBox>{save.error.message}</ErrorBox>}
    </div>
  );
}

function LimitsSection({
  draft,
  onChange,
  imageId,
}: {
  draft: RecipeIn;
  onChange: (draft: RecipeIn) => void;
  imageId: string | null;
}) {
  const limits = draft.image_limits ?? {};
  const set = (change: ImageLimitsIn) => onChange({ ...draft, image_limits: { ...limits, ...change } });
  const check = useMutation({ mutationFn: (id: string) => getBackend().checkImage(id) });
  const measured = check.data;
  return (
    <Disclosure summary="Image checks">
      <div className="flex flex-col gap-3">
        <p className="text-[11px] text-fg-muted">
          A frame beyond one of these limits gets a warning. It does not change a verdict.
        </p>
        <div className="grid grid-cols-3 items-end gap-2">
          <Field label="Clipped at most" annotation="0–1">
            <NumberInput
              min={0}
              max={1}
              step={0.01}
              value={limits.max_clipped ?? null}
              placeholder="off"
              onValueChange={(v) => set({ max_clipped: v })}
              onClear={() => set({ max_clipped: null })}
            />
          </Field>
          <Field label="Bright at least" annotation="0–255">
            <NumberInput
              min={0}
              max={255}
              value={limits.min_level ?? null}
              placeholder="off"
              onValueChange={(v) => set({ min_level: v })}
              onClear={() => set({ min_level: null })}
            />
          </Field>
          <Field label="Sharp at least" annotation="1/px">
            <NumberInput
              min={0}
              step={0.01}
              value={limits.min_sharpness ?? null}
              placeholder="off"
              onValueChange={(v) => set({ min_sharpness: v })}
              onClear={() => set({ min_sharpness: null })}
            />
          </Field>
        </div>
        <Button
          size="sm"
          disabled={imageId === null}
          loading={check.isPending}
          onClick={() => imageId !== null && check.mutate(imageId, { onSuccess: (c) => set(limitsFrom(c)) })}
        >
          Set from this frame
        </Button>
        {measured !== undefined && (
          <Table
            caption="This frame"
            columns={[
              { key: "what", header: "This frame", cell: (r: [string, number | null]) => r[0] },
              { key: "value", header: "", numeric: true, cell: (r) => (r[1] === null ? "—" : r[1].toPrecision(3)) },
            ]}
            rows={[
              ["clipped to black", measured.clipped_dark],
              ["clipped to white", measured.clipped_bright],
              ["99 % of the pixels are below", measured.percentile_99],
              ["sharpness", measured.sharpness],
            ]}
            rowKey={(r) => r[0]}
          />
        )}
        {check.isError && <ErrorBox>{check.error.message}</ErrorBox>}
      </div>
    </Disclosure>
  );
}
