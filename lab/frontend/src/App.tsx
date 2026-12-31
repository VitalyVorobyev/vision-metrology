/**
 * Routes, and nothing else.
 *
 * This file used to be the whole application: all the shared state, the tab
 * switch, the canvas, and the panel for six unrelated jobs. The state now lives
 * in `LabProvider`, the frame in `AppShell`, and each job in its own route —
 * which is what makes it possible for a workspace to show only what its own
 * task needs.
 */

import { Navigate, Route, Routes } from "react-router";

import { AlignPage, MeasurePage } from "./routes/GaugePage";
import { RibbonPage, BlobsPage, EdgesPage, LaserPage, LinesPage } from "./routes/FeaturesPage";
import { FilterPage } from "./routes/FilterPage";
import { FindPage } from "./routes/find/FindPage";
import { RecipePage } from "./routes/inspect/RecipePage";
import { RunPage } from "./routes/inspect/RunPage";
import { LibraryPage } from "./routes/LibraryPage";
import { MosaicPage, MotionPage } from "./routes/CameraPage";
import { TeachPage } from "./routes/teach/TeachPage";
import { VerifyPage } from "./routes/VerifyPage";
import { InspectionProvider } from "./state/InspectionContext";
import { LabProvider } from "./state/LabContext";

export function App() {
  return (
    <LabProvider>
      <InspectionProvider>
        <Routes>
          <Route path="/" element={<Navigate to="/library" replace />} />
          <Route path="/library" element={<LibraryPage />} />
          <Route path="/filter" element={<FilterPage />} />

          <Route path="/features" element={<Navigate to="/features/edges" replace />} />
          <Route path="/features/edges" element={<EdgesPage />} />
          <Route path="/features/lines" element={<LinesPage />} />
          <Route path="/features/blobs" element={<BlobsPage />} />
          <Route path="/features/laser" element={<LaserPage />} />
          <Route path="/features/ribbon" element={<RibbonPage />} />

          <Route path="/recognize" element={<Navigate to="/recognize/teach" replace />} />
          <Route path="/recognize/teach" element={<TeachPage />} />
          <Route path="/recognize/find" element={<FindPage />} />
          <Route path="/recognize/verify" element={<VerifyPage />} />

          <Route path="/gauge" element={<Navigate to="/gauge/measure" replace />} />
          <Route path="/gauge/measure" element={<MeasurePage />} />
          <Route path="/gauge/align" element={<AlignPage />} />

          <Route path="/inspect" element={<Navigate to="/inspect/recipe" replace />} />
          <Route path="/inspect/recipe" element={<RecipePage />} />
          <Route path="/inspect/run" element={<RunPage />} />

          <Route path="/camera" element={<Navigate to="/camera/motion" replace />} />
          <Route path="/camera/motion" element={<MotionPage />} />
          <Route path="/camera/mosaic" element={<MosaicPage />} />

          <Route path="*" element={<Navigate to="/library" replace />} />
        </Routes>
      </InspectionProvider>
    </LabProvider>
  );
}
