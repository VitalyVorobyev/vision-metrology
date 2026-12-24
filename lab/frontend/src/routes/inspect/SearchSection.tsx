/** How a recipe finds its parts: the settings of Find that matter for a known part. */

import { Button, Disclosure, Field, NumberInput, Slider } from "@vitavision/ui";

import type { RecipeIn, RecipeSearchIn, Roi } from "../../api/backend";

const DEG = Math.PI / 180;

export function SearchSection({
  draft,
  onChange,
  box,
}: {
  draft: RecipeIn;
  onChange: (draft: RecipeIn) => void;
  /** The box drawn on the image. */
  box: Roi | null;
}) {
  const search: RecipeSearchIn = draft.search ?? { min_score: 0.7 };
  const set = (change: Partial<RecipeSearchIn>) => onChange({ ...draft, search: { ...search, ...change } });
  const angles = search.angle_range ?? null;
  const degrees = (rad: number) => Number((rad / DEG).toFixed(3));
  const region = search.roi ?? null;

  return (
    <>
      <div className="grid grid-cols-2 items-end gap-3">
        <Field label="Parts in a frame">
          <NumberInput
            min={1}
            max={1000}
            step={1}
            value={draft.parts_per_frame}
            onValueChange={(v) => onChange({ ...draft, parts_per_frame: Math.round(v) })}
          />
        </Field>
        <Field label="Min score" annotation="0–1">
          <Slider min={0} max={1} step={0.05} value={search.min_score} onValueChange={(v) => set({ min_score: v })} />
        </Field>
      </div>
      <Disclosure summary="Search range">
        <div className="flex flex-col gap-3">
          <AngleRange
            value={angles && [degrees(angles[0]), degrees(angles[1])]}
            onChange={(v) => set({ angle_range: v && [v[0] * DEG, v[1] * DEG] })}
          />
          <div className="flex flex-wrap items-center gap-2 text-xs text-fg-muted">
            <span className="mr-auto">
              Region: {region === null ? "the whole image" : region.map((v) => Math.round(v)).join(", ")}
            </span>
            <Button size="sm" disabled={box === null} onClick={() => box && set({ roi: box })}>
              Use the box
            </Button>
            {region !== null && (
              <Button size="sm" variant="ghost" onClick={() => set({ roi: null })}>
                Whole image
              </Button>
            )}
          </div>
        </div>
      </Disclosure>
    </>
  );
}

function AngleRange({
  value,
  onChange,
}: {
  /** Degrees, or null for every angle. */
  value: [number, number] | null;
  onChange: (value: [number, number] | null) => void;
}) {
  if (value === null) {
    return (
      <div className="flex items-center justify-between text-xs text-fg-muted">
        <span>Angle: any</span>
        <Button size="sm" onClick={() => onChange([-15, 15])}>
          Limit the angle
        </Button>
      </div>
    );
  }
  return (
    <div className="grid grid-cols-[1fr_1fr_auto] items-end gap-2">
      <Field label="Angle from">
        <NumberInput unit="°" value={value[0]} onValueChange={(v) => onChange([v, value[1]])} />
      </Field>
      <Field label="to">
        <NumberInput unit="°" value={value[1]} onValueChange={(v) => onChange([value[0], v])} />
      </Field>
      <Button size="sm" variant="ghost" onClick={() => onChange(null)}>
        Any angle
      </Button>
    </div>
  );
}
