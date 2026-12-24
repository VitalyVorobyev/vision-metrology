/** The plane that millimetres are measured on, in the world frame of the calibration. */

import { Field, NumberInput } from "@vitavision/ui";

import type { PlaneIn } from "../api/backend";

/** The calibration's own `z = 0`. */
export const Z0: PlaneIn = { nx: 0, ny: 0, nz: 1, d: 0 };

export function PlaneFields({ plane, onChange }: { plane: PlaneIn; onChange: (plane: PlaneIn) => void }) {
  return (
    <Field
      as="group"
      label="Measuring plane"
      annotation="nx·x + ny·y + nz·z + d = 0, in mm"
      description="With the normal 0, 0, 1, the plane z = 5 has d = −5. The normal may have any length, and d scales with it."
    >
      <div className="grid grid-cols-4 gap-2">
        {(["nx", "ny", "nz", "d"] as const).map((key) => (
          <Field key={key} label={key}>
            <NumberInput value={plane[key]} step={0.1} onValueChange={(v) => onChange({ ...plane, [key]: v })} />
          </Field>
        ))}
      </div>
    </Field>
  );
}
