import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { LabBackend, OpProgress } from "../api/backend";
import { LabProvider } from "../state/LabContext";
import { StatusBar } from "./StatusBar";

const health = vi.fn<LabBackend["health"]>();
let progressListener: ((p: OpProgress) => void) | null = null;

vi.mock("../api/backend", async (importOriginal) => {
  const actual = await importOriginal<typeof BackendModule>();
  return {
    ...actual,
    getBackend: () =>
      ({
        canOpenFiles: () => false,
        health,
        listImages: async () => [],
        listModels: async () => [],
        listCalibrations: async () => [],
        onProgress: (cb: (p: OpProgress) => void) => {
          progressListener = cb;
          return () => {
            progressListener = null;
          };
        },
        onBatchProgress: () => () => {},
        onThumbReady: () => () => {},
      }) as unknown as LabBackend,
  };
});

function renderStatusBar() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <LabProvider>
        <StatusBar />
      </LabProvider>
    </QueryClientProvider>,
  );
}

describe("StatusBar", () => {
  beforeEach(() => {
    health.mockReset();
    progressListener = null;
  });

  it("shows HTTP connected and operation timings", async () => {
    health.mockResolvedValue({ status: "ok" });
    renderStatusBar();

    expect(await screen.findByText("HTTP connected")).toBeTruthy();
    expect(screen.getByText("Ready")).toBeTruthy();

    act(() => {
      progressListener?.({ op: "find", stage: "finished", elapsed_ms: 4.2 });
    });
    expect(screen.getByText("find 4.2 ms")).toBeTruthy();
  });

  it("shows Backend offline with Retry button when health fails", async () => {
    health.mockRejectedValueOnce(new Error("ECONNREFUSED"));
    renderStatusBar();

    expect(await screen.findByText("Backend offline")).toBeTruthy();
    health.mockResolvedValueOnce({ status: "ok" });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(screen.getByText("HTTP connected")).toBeTruthy());
  });
});
