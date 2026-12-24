/** What a recipe measures on the part: circles and lines, drawn as boxes or typed in. */

import { Button, Field, NumberInput, Section } from "@vitavision/ui";

import type { ModelOut, RecipeIn, Roi } from "../../api/backend";
import { emptyObject, freeName, objectFromBox, renameObject, unusedObjects, type ObjectKind } from "../../state/recipeDraft";
import { ObjectList } from "../../tabs/ObjectList";

export function ObjectsSection({
  draft,
  onChange,
  box,
  onUsed,
  model,
}: {
  draft: RecipeIn;
  onChange: (draft: RecipeIn) => void;
  /** The box drawn on the image the model was taught from, or null. */
  box: Roi | null;
  /** The box became an object: the next drag draws another. */
  onUsed: () => void;
  model: ModelOut | null;
}) {
  const add = (kind: ObjectKind) => {
    const label = freeName(kind, draft.objects.map((o) => o.label));
    const object =
      box !== null && model !== null ? objectFromBox(kind, box, model, label) : { ...emptyObject(kind), label };
    onChange({ ...draft, objects: [...draft.objects, object] });
    if (box !== null) onUsed();
  };
  return (
    <Section
      step={3}
      title="Objects"
      hint={
        box === null
          ? "In the model's frame. Draw a box on the image the model was taught from to place one."
          : "Around a hole, the box becomes a circle; along an edge, a line."
      }
    >
      <div className="flex gap-2">
        {(["circle", "line"] as const).map((kind) => (
          <Button key={kind} size="sm" onClick={() => add(kind)}>
            {box === null ? `Add ${kind}` : `Add ${kind} from the box`}
          </Button>
        ))}
      </div>
      <ObjectList
        objects={draft.objects}
        onChange={(objects) => onChange({ ...draft, objects })}
        onRename={(index, label) => onChange(renameObject(draft, index, label))}
        unused={unusedObjects(draft)}
      />
      <Field
        label="Calipers a fit must use"
        annotation="0–1"
        description="With fewer, the object counts as not measured."
        className="mt-3"
      >
        <NumberInput
          min={0}
          max={1}
          step={0.05}
          value={draft.min_used}
          onValueChange={(v) => onChange({ ...draft, min_used: v })}
        />
      </Field>
    </Section>
  );
}
