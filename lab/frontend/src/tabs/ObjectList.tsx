/**
 * The metrology objects of a measurement or a recipe, as numbers: nominal geometry in the
 * model's frame, and the calipers over it.
 */

import { Badge, Button, Field, Input, NumberInput } from "@vitavision/ui";

import type { MeasureObjectIn } from "../api/backend";
import { calipersOverlap } from "../state/recipeDraft";

type NumberKey = "cx" | "cy" | "r" | "ax" | "ay" | "bx" | "by";
const GEOMETRY: Record<MeasureObjectIn["kind"], NumberKey[]> = {
  circle: ["cx", "cy", "r"],
  line: ["ax", "ay", "bx", "by"],
};

export function ObjectList({
  objects,
  onChange,
  onRename,
  unused,
}: {
  objects: MeasureObjectIn[];
  onChange: (objects: MeasureObjectIn[]) => void;
  /** Given when the names matter: each object then has a name to edit. */
  onRename?: (index: number, label: string) => void;
  /** The labels of the objects that decide nothing. */
  unused?: ReadonlySet<string>;
}) {
  const patch = (i: number, change: Partial<MeasureObjectIn>) =>
    onChange(objects.map((o, at) => (at === i ? { ...o, ...change } : o)));

  return (
    <ul className="mt-3 flex flex-col gap-3">
      {objects.map((obj, i) => (
        <li key={i} className="rounded-control border border-line p-2.5">
          <div className="mb-2 flex items-center justify-between gap-2">
            {onRename === undefined ? (
              <Badge tone="neutral">
                {i}: {obj.kind}
              </Badge>
            ) : (
              <>
                <Badge tone="neutral">{obj.kind}</Badge>
                <Input
                  aria-label={`Name of object ${i + 1}`}
                  value={obj.label ?? ""}
                  onChange={(e) => onRename(i, e.target.value)}
                  className="min-w-0 flex-1"
                />
              </>
            )}
            <Button
              size="sm"
              variant="ghost"
              aria-label={`Remove ${obj.label ?? `object ${i + 1}`}`}
              onClick={() => onChange(objects.filter((_, at) => at !== i))}
            >
              Remove
            </Button>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {GEOMETRY[obj.kind].map((key) => (
              <NumberField key={key} label={key} value={obj[key]} onChange={(v) => patch(i, { [key]: v })} />
            ))}
            <NumberField label="n_calipers" value={obj.n_calipers} onChange={(v) => patch(i, { n_calipers: v })} />
            <NumberField
              label="caliper_half_len"
              value={obj.caliper_half_len}
              onChange={(v) => patch(i, { caliper_half_len: v })}
            />
            <NumberField
              label="caliper_half_width"
              value={obj.caliper_half_width}
              onChange={(v) => patch(i, { caliper_half_width: v })}
            />
          </div>
          {unused?.has(obj.label ?? "") && (
            <p className="mt-2 text-[11px] text-warn">No dimension uses this object, so it is not checked.</p>
          )}
          {onRename !== undefined && calipersOverlap(obj) && (
            <p className="mt-2 text-[11px] text-fg-muted">
              The calipers overlap, so they share pixels and the standard deviation comes out too small. Use fewer,
              or a smaller caliper_half_width.
            </p>
          )}
        </li>
      ))}
    </ul>
  );
}

function NumberField({
  label,
  value,
  onChange,
}: {
  label: string;
  value: number | null | undefined;
  onChange: (v: number) => void;
}) {
  return (
    <Field label={label} className="gap-1">
      <NumberInput value={value ?? 0} onValueChange={onChange} />
    </Field>
  );
}
