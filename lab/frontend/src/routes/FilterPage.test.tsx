import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { TooltipProvider } from "@vitavision/ui";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { ImageOut, LabBackend } from "../api/backend";
import { LabProvider, useLab } from "../state/LabContext";
import { FilterPage } from "./FilterPage";

const IMAGE: ImageOut = {
  id: "img-1",
  filename: "shapes.png",
  width: 256,
  height: 256,
  sha256: "abc",
};

const preprocess = vi.fn<LabBackend["preprocess"]>();
const savePreprocess = vi.fn<LabBackend["savePreprocess"]>();
const resolveCropUrl = vi.fn<LabBackend["resolveCropUrl"]>();

vi.mock("../api/backend", async (importOriginal) => {
  const actual = await importOriginal<typeof BackendModule>();
  return {
    ...actual,
    getBackend: () =>
      ({
        canOpenFiles: () => false,
        health: async () => ({ status: "ok" }),
        listImages: async () => [IMAGE],
        listModels: async () => [],
        listCalibrations: async () => [],
        imageUrl: async () => "data:image/png;base64,",
        preprocess,
        savePreprocess,
        resolveCropUrl,
        onProgress: () => () => {},
        onBatchProgress: () => () => {},
        onThumbReady: () => () => {},
        prewarmThumbnails: async () => {},
      }) as unknown as LabBackend,
  };
});

vi.mock("../shell/AppShell", () => ({
  AppShell: ({ inspector }: { inspector: ReactNode }) => <div>{inspector}</div>,
}));

function Harness() {
  const { previewUrl } = useLab();
  return (
    <>
      <div data-testid="preview-url">{previewUrl ?? ""}</div>
      <FilterPage />
    </>
  );
}

function renderFilter() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <TooltipProvider>
          <LabProvider>
            <Harness />
          </LabProvider>
        </TooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

describe("FilterPage", () => {
  beforeEach(() => {
    preprocess.mockReset();
    savePreprocess.mockReset();
    resolveCropUrl.mockReset();
  });

  it("runs a filter, exposes its preview URL, and saves the result to the Library", async () => {
    preprocess.mockResolvedValueOnce({
      result_id: "pre-1",
      op: "gaussian",
      width: 256,
      height: 256,
      elapsed_ms: 1.4,
      threshold_used: null,
      min_value: 20,
      max_value: 215,
      mean_value: 92.3,
      image_url: "/api/preprocess/pre-1/image",
    });
    resolveCropUrl.mockResolvedValueOnce("http://127.0.0.1:8000/api/preprocess/pre-1/image");
    savePreprocess.mockResolvedValueOnce({
      id: "img-2",
      filename: "shapes_gaussian.png",
      width: 256,
      height: 256,
      sha256: "def",
    });

    renderFilter();
    await waitFor(() => expect(screen.getByRole("button", { name: /run filter/i })).toBeTruthy());

    fireEvent.click(screen.getByRole("button", { name: /run filter/i }));
    await waitFor(() => expect(preprocess).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(screen.getByTestId("preview-url").textContent).toBe(
        "http://127.0.0.1:8000/api/preprocess/pre-1/image",
      ),
    );

    fireEvent.click(screen.getByRole("button", { name: /save to library/i }));
    await waitFor(() => expect(savePreprocess).toHaveBeenCalledWith("pre-1"));
    await waitFor(() =>
      expect(screen.getByText(/saved to library as shapes_gaussian\.png/i)).toBeTruthy(),
    );
  });
});
