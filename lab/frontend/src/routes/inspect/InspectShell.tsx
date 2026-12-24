/** The Inspect workspace's frame: write a recipe, then run it. */

import type { ReactNode } from "react";

import { AppShell } from "../../shell/AppShell";
import { Stepper } from "../../shell/Stepper";
import { useInspection } from "../../state/InspectionContext";
import { useLab } from "../../state/LabContext";

export function InspectShell({ children }: { children: ReactNode }) {
  const { models } = useLab();
  const { recipes, unreadable, run } = useInspection();
  const none = recipes.length === 0 && unreadable.length === 0;
  const steps = [
    { to: "/inspect/recipe", label: "Recipe", blockedBy: models.length === 0 && none ? "Teach a model first." : undefined },
    { to: "/inspect/run", label: "Run", blockedBy: recipes.length === 0 && run === null ? "Save a recipe first." : undefined },
  ];
  return <AppShell steps={<Stepper steps={steps} label="Inspect steps" />} inspector={children} />;
}
