import { fireEvent, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { CalibrationOut, ImageOut, LabBackend } from "../api/backend";
import { fakeBackend, renderInLab } from "../testing";
import { LibraryPage } from "./LibraryPage";

let images: ImageOut[] = [];
let calibrations: CalibrationOut[] = [];
const loadSamples = vi.fn<LabBackend["loadSamples"]>().mockResolvedValue([]);
const deleteImage = vi.fn<LabBackend["deleteImage"]>().mockResolvedValue(undefined);
const deleteCalibration = vi.fn<LabBackend["deleteCalibration"]>().mockResolvedValue(undefined);

vi.mock("../api/backend", async (importOriginal) => ({
  ...(await importOriginal<typeof BackendModule>()),
  getBackend: () =>
    fakeBackend({
      imageAccept: () => ".png,.jpg,.bmp",
      listImages: async () => images,
      listCalibrations: async () => calibrations,
      ...{ loadSamples, deleteImage, deleteCalibration },
    }),
}));

it("offers the samples to an empty library", async () => {
  renderInLab(<LibraryPage />);
  fireEvent.click(await screen.findByRole("button", { name: /load sample suite/i }));
  await waitFor(() => expect(loadSamples).toHaveBeenCalledTimes(1));
});

it("removes an image and a calibration", async () => {
  images = [{ id: "img-1", filename: "flange.png", width: 128, height: 128, sha256: "a" }];
  calibrations = [{ id: "cal-1", filename: "rig.json", format: "table_calibration", n_cameras: 2 }];
  renderInLab(<LibraryPage />);
  fireEvent.click(await screen.findByRole("button", { name: "Remove flange.png" }));
  await waitFor(() => expect(deleteImage).toHaveBeenCalledWith("img-1"));
  fireEvent.click(await screen.findByRole("button", { name: "Delete calibration cal-1" }));
  await waitFor(() => expect(deleteCalibration).toHaveBeenCalledWith("cal-1"));
});
