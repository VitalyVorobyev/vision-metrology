/** Millimetres for a recipe: a calibration, the camera that sees the part, and the plane. */

import { Field, NumberInput, Section, Select } from "@vitavision/ui";

import type { RecipeCalibrationIn, RecipeIn } from "../../api/backend";
import { PlaneFields, Z0 } from "../../components/PlaneFields";
import { useLab } from "../../state/LabContext";
import { REPLACED } from "../../state/recipeDraft";

export function CalibrationSection({
  draft,
  onChange,
  replaced,
}: {
  draft: RecipeIn;
  onChange: (draft: RecipeIn) => void;
  /** The lab holds another calibration under the id: it must be chosen again. */
  replaced: boolean;
}) {
  const { calibrations } = useLab();
  const calibration = draft.calibration ?? null;
  const set = (next: RecipeCalibrationIn | null) =>
    onChange({ ...draft, calibration: next, unit: next === null ? "px" : "mm" });
  const known = calibrations.map((c) => ({ value: c.id, label: `${c.id} (${c.format}, ${c.n_cameras} cam)` }));
  const missing = calibration !== null && !calibrations.some((c) => c.id === calibration.id);

  return (
    <Section step={2} title="Unit" hint="Pixels, or millimetres with a calibration from the Library">
      <div className="flex flex-col gap-3">
        <Field label="Calibration">
          <Select
            value={replaced ? REPLACED : (calibration?.id ?? "")}
            onValueChange={(id) =>
              set(id === "" ? null : { id, camera_index: calibration?.camera_index ?? 0, plane: calibration?.plane ?? Z0 })
            }
            options={[
              { value: "", label: "None: measure in pixels" },
              ...known,
              ...(replaced ? [{ value: REPLACED, label: `${calibration?.id} (replaced: choose again)` }] : []),
              ...(missing ? [{ value: calibration.id, label: `${calibration.id} (missing)` }] : []),
            ]}
            placeholder="None: measure in pixels"
          />
        </Field>
        {calibration !== null && (
          <>
            <Field label="Camera index">
              <NumberInput
                min={0}
                step={1}
                value={calibration.camera_index}
                onValueChange={(v) => set({ ...calibration, camera_index: Math.round(v) })}
              />
            </Field>
            <PlaneFields plane={calibration.plane ?? Z0} onChange={(plane) => set({ ...calibration, plane })} />
          </>
        )}
      </div>
    </Section>
  );
}
