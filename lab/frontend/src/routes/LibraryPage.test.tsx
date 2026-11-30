import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { TooltipProvider } from "@vitavision/ui";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { CalibrationOut, ImageOut, LabBackend } from "../api/backend";
import { LabProvider } from "../state/LabContext";
import { LibraryPage } from "./LibraryPage";

let mockImages: ImageOut[] = [];
let mockCalibrations: CalibrationOut[] = [];
const loadSamples = vi.fn<LabBackend["loadSamples"]>();
const deleteImage = vi.fn<LabBackend["deleteImage"]>();
const uploadCalibration = vi.fn<LabBackend["uploadCalibration"]>();
const deleteCalibration = vi.fn<LabBackend["deleteCalibration"]>();

vi.mock("../api/backend", async (importOriginal) => {
  const actual = await importOriginal<typeof BackendModule>();
  return {
    ...actual,
    getBackend: () =>
      ({
        canOpenFiles: () => false,
        health: async () => ({ status: "ok" }),
        imageAccept: () => ".png,.jpg,.bmp",
        imageUrl: async () => "data:image/png;base64,",
        listImages: async () => mockImages,
        listModels: async () => [],
        listCalibrations: async () => mockCalibrations,
        loadSamples,
        deleteImage,
        uploadCalibration,
        deleteCalibration,
        onProgress: () => () => {},
        onBatchProgress: () => () => {},
        onThumbReady: () => () => {},
        prewarmThumbnails: async () => {},
      }) as unknown as LabBackend,
  };
});

function renderLibrary() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <TooltipProvider>
          <LabProvider>
            <LibraryPage />
          </LabProvider>
        </TooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

describe("LibraryPage", () => {
  beforeEach(() => {
    mockImages = [];
    mockCalibrations = [];
    loadSamples.mockReset();
    deleteImage.mockReset().mockResolvedValue(undefined);
    uploadCalibration.mockReset();
    deleteCalibration.mockReset().mockResolvedValue(undefined);
  });

  it("loads the sample suite from the empty state", async () => {
    loadSamples.mockResolvedValueOnce([
      { id: "img-1", filename: "sample_flange_ref.png", width: 256, height: 256, sha256: "abc" },
    ]);
    renderLibrary();

    const btn = await screen.findByRole("button", { name: /load sample suite/i });
    fireEvent.click(btn);
    await waitFor(() => expect(loadSamples).toHaveBeenCalledTimes(1));
  });

  it("removes an image from its card action and deletes calibrations", async () => {
    mockImages = [
      { id: "img-1", filename: "flange.png", width: 128, height: 128, sha256: "a" },
    ];
    mockCalibrations = [
      { id: "cal-1", filename: "rig.json", format: "table_calibration", n_cameras: 2 },
    ];
    renderLibrary();

    const removeBtn = await screen.findByRole("button", { name: "Remove flange.png" });
    fireEvent.click(removeBtn);
    await waitFor(() => expect(deleteImage).toHaveBeenCalledWith("img-1"));

    const delCalBtn = await screen.findByRole("button", { name: "Delete calibration cal-1" });
    fireEvent.click(delCalBtn);
    await waitFor(() => expect(deleteCalibration).toHaveBeenCalledWith("cal-1"));
  });
});
