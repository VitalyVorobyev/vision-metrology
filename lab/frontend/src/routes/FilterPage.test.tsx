import { fireEvent, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { ImageOut, LabBackend } from "../api/backend";
import { useLab } from "../state/LabContext";
import { fakeBackend, renderInLab } from "../testing";
import { FilterPage } from "./FilterPage";

const IMAGE: ImageOut = { id: "img-1", filename: "shapes.png", width: 256, height: 256, sha256: "abc" };
const preprocess = vi.fn<LabBackend["preprocess"]>().mockResolvedValue({
  ...{ result_id: "pre-1", op: "gaussian", width: 256, height: 256, elapsed_ms: 1.4, threshold_used: null },
  ...{ min_value: 20, max_value: 215, mean_value: 92.3, image_url: "preprocess:pre-1" },
});
const savePreprocess = vi
  .fn<LabBackend["savePreprocess"]>()
  .mockResolvedValue({ ...IMAGE, id: "img-2", filename: "shapes_gaussian.png" });

vi.mock("../api/backend", async (importOriginal) => ({
  ...(await importOriginal<typeof BackendModule>()),
  getBackend: () =>
    fakeBackend({
      listImages: async () => [IMAGE],
      resolveCropUrl: async (key) => `http://lab/${key}`,
      ...{ preprocess, savePreprocess },
    }),
}));

vi.mock("../shell/AppShell", () => ({
  AppShell: ({ inspector }: { inspector: ReactNode }) => <div>{inspector}</div>,
}));

function Canvas() {
  return <p data-testid="canvas">{useLab().previewUrl}</p>;
}

it("runs a filter, shows its result, and saves it to the Library", async () => {
  renderInLab(
    <>
      <Canvas />
      <FilterPage />
    </>,
  );
  fireEvent.click(await screen.findByRole("button", { name: /run filter/i }));
  await waitFor(() => expect(screen.getByTestId("canvas").textContent).toBe("http://lab/preprocess:pre-1"));
  expect(preprocess.mock.calls).toMatchObject([[{ image_id: "img-1" }]]);

  fireEvent.click(screen.getByRole("button", { name: /save to library/i }));
  expect(await screen.findByText(/saved to library as shapes_gaussian\.png/i)).toBeTruthy();
  expect(savePreprocess).toHaveBeenCalledWith("pre-1");
});
