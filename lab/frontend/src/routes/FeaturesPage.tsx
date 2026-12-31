/**
 * Features workspace shell with 4-step pipeline stepper: Edges, Lines, Blobs, Laser.
 */

import { Empty } from "@vitavision/ui";
import type { ReactNode } from "react";

import { AppShell } from "../shell/AppShell";
import { Stepper } from "../shell/Stepper";
import { useLab } from "../state/LabContext";

const STEPS = [
  { to: "/features/edges", label: "Edges" },
  { to: "/features/lines", label: "Lines" },
  { to: "/features/blobs", label: "Blobs" },
  { to: "/features/laser", label: "Laser" },
  { to: "/features/ribbon", label: "Ribbon" },
];

export function FeaturesShell({ children }: { children: ReactNode }) {
  const { selectedImage } = useLab();
  return (
    <AppShell
      steps={<Stepper steps={STEPS} label="Feature extraction steps" />}
      inspector={selectedImage === null ? <Empty>Open or snap a frame in Library first.</Empty> : children}
    />
  );
}

export { EdgesPage, LinesPage } from "./features/EdgesLinesSteps";
export { BlobsPage, LaserPage } from "./features/SegmentLaserSteps";
export { RibbonPage } from "./features/RibbonStep";
