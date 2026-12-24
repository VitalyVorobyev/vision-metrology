/** The dimensions of a recipe: a size of one object or a relation between two, and its limits. */

import { Button, Field, Input, NumberInput, Section, Select } from "@vitavision/ui";

import type { DimensionIn, DimensionKind, RecipeIn } from "../../api/backend";
import { DIMENSION_KINDS, dimensionUnit, newDimension, withKind } from "../../state/recipeDraft";

const KIND_OPTIONS = Object.entries(DIMENSION_KINDS).map(([value, { label }]) => ({ value, label }));

/** What the first and the second object are called where they are not alike. */
const HAS_REFERENCE: DimensionKind[] = ["parallelism", "perpendicularity", "concentricity"];

export function DimensionsSection({ draft, onChange }: { draft: RecipeIn; onChange: (draft: RecipeIn) => void }) {
  const set = (dimensions: DimensionIn[]) => onChange({ ...draft, dimensions });
  return (
    <Section step={4} title="Dimensions" hint="Limits are values, not deviations. Leave one empty for no limit.">
      <Button
        size="sm"
        disabled={draft.objects.length === 0}
        onClick={() => set([...draft.dimensions, newDimension(draft)])}
      >
        Add dimension
      </Button>
      <ul className="mt-3 flex flex-col gap-3">
        {draft.dimensions.map((dimension, i) => (
          <li key={i}>
            <DimensionFields
              dimension={dimension}
              draft={draft}
              onChange={(next) => set(draft.dimensions.map((d, at) => (at === i ? next : d)))}
              onRemove={() => set(draft.dimensions.filter((_, at) => at !== i))}
            />
          </li>
        ))}
      </ul>
    </Section>
  );
}

function DimensionFields({
  dimension: d,
  draft,
  onChange,
  onRemove,
}: {
  dimension: DimensionIn;
  draft: RecipeIn;
  onChange: (dimension: DimensionIn) => void;
  onRemove: () => void;
}) {
  const { operands } = DIMENSION_KINDS[d.kind];
  const unit = dimensionUnit(d.kind, draft.unit);
  const choices = (index: number) =>
    draft.objects.filter((o) => o.kind === operands[index]).map((o) => ({ value: o.label ?? "", label: o.label ?? "" }));
  const measured = HAS_REFERENCE.includes(d.kind);

  return (
    <fieldset className="flex flex-col gap-2 rounded-control border border-line p-2.5">
      <legend className="sr-only">{d.name}</legend>
      <div className="flex items-center gap-2">
        <Input
          aria-label="Name of the dimension"
          value={d.name}
          onChange={(e) => onChange({ ...d, name: e.target.value })}
          className="min-w-0 flex-1"
        />
        <Button size="sm" variant="ghost" aria-label={`Remove ${d.name}`} onClick={onRemove}>
          Remove
        </Button>
      </div>
      <Select
        aria-label="Kind of dimension"
        value={d.kind}
        onValueChange={(kind) => onChange(withKind(d, kind as DimensionKind, draft.objects))}
        options={KIND_OPTIONS}
      />
      <div className="grid grid-cols-2 gap-2">
        <Field label={measured ? "Measured" : "Object"}>
          <Select
            value={d.a}
            onValueChange={(a) => onChange({ ...d, a })}
            options={choices(0)}
            placeholder={`Choose a ${operands[0]}…`}
          />
        </Field>
        {operands.length > 1 && (
          <Field label={measured ? "Reference" : "And"}>
            <Select
              value={d.b ?? ""}
              onValueChange={(b) => onChange({ ...d, b })}
              options={choices(1)}
              placeholder={`Choose a ${operands[1]}…`}
            />
          </Field>
        )}
      </div>
      {d.kind === "line_line_angle" && (
        <p className="text-[11px] text-fg-muted">
          Never above 90°: a corner of 92° reads 88°. For a right angle, use Perpendicularity, or a lower limit alone.
        </p>
      )}
      {d.kind === "gap" && (
        <div className="grid grid-cols-3 gap-2">
          <Field label="Width">
            <Select
              value={d.width ?? "middle"}
              onValueChange={(v) => onChange({ ...d, width: v as NonNullable<DimensionIn["width"]> })}
              options={["middle", "smallest", "largest"].map((v) => ({ value: v, label: v }))}
            />
          </Field>
          <Field label="Square to">
            <Select
              value={d.reference ?? "mean"}
              onValueChange={(v) => onChange({ ...d, reference: v as NonNullable<DimensionIn["reference"]> })}
              options={[
                { value: "mean", label: "both" },
                { value: "first", label: "the first" },
                { value: "second", label: "the second" },
              ]}
            />
          </Field>
          <Field label="Max angle">
            <NumberInput
              unit="°"
              min={0}
              max={89}
              value={d.max_angle_deg ?? 5}
              onValueChange={(v) => onChange({ ...d, max_angle_deg: v })}
            />
          </Field>
        </div>
      )}
      {(d.kind === "parallelism" || d.kind === "perpendicularity") && (
        <Field label="Length of the edge" description="The whole side as on the drawing, not only the part measured.">
          <NumberInput
            unit={draft.unit}
            min={0}
            value={d.length ?? null}
            onValueChange={(v) => onChange({ ...d, length: v })}
            onClear={() => onChange({ ...d, length: null })}
          />
        </Field>
      )}
      <div className="grid grid-cols-2 gap-2">
        <Field label="Nominal">
          <NumberInput unit={unit} value={d.nominal} onValueChange={(v) => onChange({ ...d, nominal: v })} />
        </Field>
        <Field label="Uncertain within" annotation="k">
          <NumberInput unit="σ" min={0} step={0.5} value={d.k} onValueChange={(v) => onChange({ ...d, k: v })} />
        </Field>
        <Field label="Lower limit">
          <NumberInput
            unit={unit}
            value={d.lower ?? null}
            placeholder="none"
            onValueChange={(v) => onChange({ ...d, lower: v })}
            onClear={() => onChange({ ...d, lower: null })}
          />
        </Field>
        <Field label="Upper limit">
          <NumberInput
            unit={unit}
            value={d.upper ?? null}
            placeholder="none"
            onValueChange={(v) => onChange({ ...d, upper: v })}
            onClear={() => onChange({ ...d, upper: null })}
          />
        </Field>
      </div>
      <Field
        label="Allowance"
        description="σ of light, focus and calibration, for the whole dimension: a diameter has twice that of its edge. With 0, only the random error counts."
      >
        <NumberInput
          unit={unit}
          min={0}
          value={d.allowance}
          onValueChange={(v) => onChange({ ...d, allowance: v })}
          onClear={() => onChange({ ...d, allowance: 0 })}
        />
      </Field>
    </fieldset>
  );
}
