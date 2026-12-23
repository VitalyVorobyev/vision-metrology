import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { TooltipProvider } from "@vitavision/ui";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { ImageOut, LabBackend } from "../api/backend";
import { LabProvider, useLab } from "../state/LabContext";
import { BeadPage, BlobsPage, EdgesPage, LaserPage, LinesPage } from "./FeaturesPage";

const IMAGE: ImageOut = {
  id: "img-1",
  filename: "shapes.png",
  width: 256,
  height: 256,
  sha256: "abc",
};

const featuresEdges = vi.fn<LabBackend["featuresEdges"]>();
const featuresLsd = vi.fn<LabBackend["featuresLsd"]>();
const featuresSegment = vi.fn<LabBackend["featuresSegment"]>();
const featuresLaser = vi.fn<LabBackend["featuresLaser"]>();
const featuresBead = vi.fn<LabBackend["featuresBead"]>();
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
        featuresEdges,
        featuresLsd,
        featuresSegment,
        featuresLaser,
        featuresBead,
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

function Harness({ children }: { children: ReactNode }) {
  const { overlay, previewUrl } = useLab();
  return (
    <>
      <div data-testid="overlay-count">{overlay.length}</div>
      <div data-testid="mask-url">{previewUrl ?? ""}</div>
      {children}
    </>
  );
}

function renderStep(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <TooltipProvider>
          <LabProvider>
            <Harness>{node}</Harness>
          </LabProvider>
        </TooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

describe("FeaturesPage steps", () => {
  beforeEach(() => {
    featuresEdges.mockReset();
    featuresLsd.mockReset();
    featuresSegment.mockReset();
    featuresLaser.mockReset();
    featuresBead.mockReset();
    resolveCropUrl.mockReset();
  });

  it("extracts edges/primitives and populates canvas overlay", async () => {
    featuresEdges.mockResolvedValueOnce({
      elapsed_ms: 2.1,
      edgel_count: 240,
      contour_count: 4,
      node_count: 4,
      junction_count: 0,
      line_count: 4,
      arc_count: 1,
      contours: [{ id: 0, point_count: 50, length: 60, closed: true, mean_strength: 120 }],
      primitives: [{ kind: "line", rms: 0.05, max_dev: 0.1, n_points: 20, length: 60, radius: null }],
      overlay: [{ kind: "segment", tone: "normal", x1: 10, y1: 10, x2: 70, y2: 10 }],
    });

    renderStep(<EdgesPage />);
    await waitFor(() => expect(screen.getByRole("button", { name: /extract edges/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /extract edges/i }));

    await waitFor(() => expect(featuresEdges).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByTestId("overlay-count").textContent).toBe("1"));
  });

  it("runs LSD line detection, blob segmentation with mask preview, and laser extraction", async () => {
    featuresLsd.mockResolvedValueOnce({
      elapsed_ms: 1.5,
      segment_count: 1,
      segments: [{ x1: 10, y1: 10, x2: 80, y2: 10, width: 3.1, length: 70, angle_deg: 0, nfa: -12 }],
      overlay: [{ kind: "segment", tone: "signal", id: "lsd-0", x1: 10, y1: 10, x2: 80, y2: 10 }],
    });

    const { unmount } = renderStep(<LinesPage />);
    await waitFor(() => expect(screen.getByRole("button", { name: /detect segments/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /detect segments/i }));
    await waitFor(() => expect(featuresLsd).toHaveBeenCalledTimes(1));
    unmount();

    featuresSegment.mockResolvedValueOnce({
      elapsed_ms: 1.8,
      threshold_used: 120,
      blob_count: 1,
      result_id: "mask-1",
      mask_url: "/api/features/mask/mask-1/image",
      blobs: [
        {
          label: 1,
          pixel_count: 400,
          cx: 50,
          cy: 50,
          bbox: [40, 40, 20, 20],
          orientation_deg: 0,
          semi_major: 10,
          semi_minor: 10,
          elongation: 1,
          perimeter: 80,
          circularity: 0.78,
          solidity: 1,
          rectangularity: 1,
        },
      ],
      overlay: [{ kind: "point", tone: "signal", id: "blob-1", x: 50, y: 50, cross: true }],
    });
    resolveCropUrl.mockResolvedValueOnce("http://127.0.0.1:8000/api/features/mask/mask-1/image");

    const blobsRender = renderStep(<BlobsPage />);
    await waitFor(() => expect(screen.getByRole("button", { name: /segment blobs/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /segment blobs/i }));
    await waitFor(() => expect(featuresSegment).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(screen.getByTestId("mask-url").textContent).toBe(
        "http://127.0.0.1:8000/api/features/mask/mask-1/image",
      ),
    );
    blobsRender.unmount();

    featuresLaser.mockResolvedValueOnce({
      elapsed_ms: 0.9,
      sample_count: 120,
      coverage: 0.75,
      mean_width: 4.2,
      mean_score: 48.0,
      samples: [{ x: 10, y: 96, width: 4.2, score: 48 }],
      overlay: [{ kind: "point", tone: "signal", x: 10, y: 96 }],
    });

    const laserRender = renderStep(<LaserPage />);
    await waitFor(() => expect(screen.getByRole("button", { name: /extract stripe/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /extract stripe/i }));
    await waitFor(() => expect(featuresLaser).toHaveBeenCalledTimes(1));
    laserRender.unmount();

    featuresBead.mockResolvedValueOnce({
      elapsed_ms: 3.4,
      stop: "converged",
      station_count: 10,
      n_used: 10,
      support: 1.0,
      path_evidence: 0.62,
      longest_gap: 0.0,
      width_mean: 18.0,
      width_std: 0.2,
      width_min: 17.6,
      width_max: 18.4,
      center_rms: 0.04,
      center_max_dev: 0.08,
      stations: [{ x: 16, y: 96, width: 18.0, offset: 0.0, confidence: 0.9, reject: null }],
      overlay: [{ kind: "segment", tone: "signal", x1: 16, y1: 87, x2: 20, y2: 87 }],
    });

    renderStep(<BeadPage />);
    await waitFor(() => expect(screen.getByRole("button", { name: /track bead/i })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /track bead/i }));
    await waitFor(() => expect(featuresBead).toHaveBeenCalledTimes(1));
    expect(await screen.findByText("Path evidence")).toBeTruthy();
    expect(screen.getByText("0.62")).toBeTruthy();
  });
});
