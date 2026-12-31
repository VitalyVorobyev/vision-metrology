import { fireEvent, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { ImageOut, LabBackend } from "../api/backend";
import { useLab } from "../state/LabContext";
import { fakeBackend, renderInLab } from "../testing";
import { RibbonPage, BlobsPage, EdgesPage, LaserPage, LinesPage } from "./FeaturesPage";

const IMAGE: ImageOut = { id: "img-1", filename: "shapes.png", width: 256, height: 256, sha256: "abc" };
const MASK = "http://127.0.0.1:8000/api/features/mask/mask-1/image";
const mark = { kind: "point" as const, tone: "signal" as const, x: 50, y: 50 };

const operators = {
  featuresEdges: vi.fn(async () => ({
    ...{ elapsed_ms: 2.1, edgel_count: 240, contour_count: 4, node_count: 5, junction_count: 0 },
    ...{ line_count: 4, arc_count: 1, overlay: [mark] },
    contours: [{ id: 0, point_count: 50, length: 60, closed: true, mean_strength: 120 }],
    primitives: [{ kind: "line", rms: 0.05, max_dev: 0.1, n_points: 20, length: 60, radius: null }],
  })),
  featuresLsd: vi.fn(async () => ({
    ...{ elapsed_ms: 1.5, segment_count: 1, overlay: [mark] },
    segments: [{ x1: 10, y1: 10, x2: 80, y2: 10, width: 3.1, length: 70, angle_deg: 0, nfa: -12 }],
  })),
  featuresSegment: vi.fn(async () => ({
    ...{ elapsed_ms: 1.8, threshold_used: 120, blob_count: 1, result_id: "mask-1", mask_url: "mask:mask-1" },
    ...{ overlay: [mark] },
    blobs: [
      {
        ...{ label: 1, pixel_count: 400, cx: 50, cy: 50, bbox: [40, 40, 20, 20], orientation_deg: 0 },
        ...{ semi_major: 10, semi_minor: 10, elongation: 1, perimeter: 80, circularity: 0.78 },
        ...{ solidity: 1, rectangularity: 1 },
      },
    ],
  })),
  featuresLaser: vi.fn(async () => ({
    ...{ elapsed_ms: 0.9, sample_count: 120, coverage: 0.75, mean_width: 4.2, mean_score: 48 },
    ...{ samples: [{ x: 10, y: 96, width: 4.2, score: 48 }], overlay: [mark] },
  })),
  featuresRibbon: vi.fn(async () => ({
    ...{ elapsed_ms: 3.4, stop: "converged", station_count: 10, n_used: 10, support: 1, path_evidence: 0.62 },
    ...{ longest_gap: 0, width_mean: 18, width_std: 0.2, width_min: 17.6, width_max: 18.4 },
    ...{ center_rms: 0.04, center_max_dev: 0.08, overlay: [mark] },
    stations: [{ x: 16, y: 96, width: 18, offset: 0, confidence: 0.9, reject: null }],
  })),
};

vi.mock("../api/backend", async (importOriginal) => ({
  ...(await importOriginal<typeof BackendModule>()),
  getBackend: () =>
    fakeBackend({
      listImages: async () => [IMAGE],
      resolveCropUrl: async (key) => (key === "mask:mask-1" ? MASK : key),
      ...(operators as unknown as Partial<LabBackend>),
    }),
}));

vi.mock("../shell/AppShell", () => ({
  AppShell: ({ inspector }: { inspector: ReactNode }) => <div>{inspector}</div>,
}));

function Canvas() {
  const { overlay, previewUrl } = useLab();
  return <p data-testid="canvas">{`${overlay.length} ${previewUrl}`}</p>;
}

beforeEach(() => Object.values(operators).forEach((mock) => mock.mockClear()));

it.each([
  ["Edges", EdgesPage, /extract edges/i, "featuresEdges", "240", null],
  ["Lines", LinesPage, /detect segments/i, "featuresLsd", null, null],
  ["Blobs", BlobsPage, /segment blobs/i, "featuresSegment", null, MASK],
  ["Laser", LaserPage, /extract stripe/i, "featuresLaser", null, null],
  ["Ribbon", RibbonPage, /track ribbon/i, "featuresRibbon", "0.62", null],
] as const)("the %s step runs its operator on the frame and draws what it found", async (_name, Page, run, method, says, url) => {
  renderInLab(
    <>
      <Canvas />
      <Page />
    </>,
  );
  fireEvent.click(await screen.findByRole("button", { name: run }));
  await waitFor(() => expect(screen.getByTestId("canvas").textContent).toBe(`1 ${url}`));
  expect(operators[method].mock.calls).toMatchObject([[{ image_id: "img-1" }]]);
  if (says !== null) expect(screen.getAllByText(says).length).toBeGreaterThan(0);
});
