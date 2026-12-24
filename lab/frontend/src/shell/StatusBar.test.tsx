import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type * as BackendModule from "../api/backend";
import type { LabBackend, OpProgress } from "../api/backend";
import { fakeBackend, renderInLab } from "../testing";
import { StatusBar } from "./StatusBar";

const health = vi.fn<LabBackend["health"]>();
let progressListener: ((p: OpProgress) => void) | null = null;

vi.mock("../api/backend", async (importOriginal) => ({
  ...(await importOriginal<typeof BackendModule>()),
  getBackend: () =>
    fakeBackend({
      health,
      onProgress: (listener) => {
        progressListener = listener;
        return () => {};
      },
    }),
}));

describe("StatusBar", () => {
  beforeEach(() => void health.mockReset());

  it("shows HTTP connected and operation timings", async () => {
    health.mockResolvedValue({ status: "ok" });
    renderInLab(<StatusBar />);

    expect(await screen.findByText("HTTP connected")).toBeTruthy();
    expect(screen.getByText("Ready")).toBeTruthy();

    act(() => {
      progressListener?.({ op: "find", stage: "finished", elapsed_ms: 4.2 });
    });
    expect(screen.getByText("find 4.2 ms")).toBeTruthy();
  });

  it("shows Backend offline with Retry button when health fails", async () => {
    health.mockRejectedValueOnce(new Error("ECONNREFUSED"));
    renderInLab(<StatusBar />);

    expect(await screen.findByText("Backend offline")).toBeTruthy();
    health.mockResolvedValueOnce({ status: "ok" });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(screen.getByText("HTTP connected")).toBeTruthy());
  });
});
