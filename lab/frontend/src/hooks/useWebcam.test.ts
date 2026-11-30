import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useWebcam } from "./useWebcam";

describe("useWebcam", () => {
  const originalMediaDevices = navigator.mediaDevices;

  afterEach(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      value: originalMediaDevices,
      configurable: true,
    });
    vi.restoreAllMocks();
  });

  it("starts a live stream with dimensions, stops tracks on stop() and unmount", async () => {
    const stopTrack = vi.fn();
    const fakeStream = {
      getTracks: () => [{ stop: stopTrack }],
      getVideoTracks: () => [
        {
          stop: stopTrack,
          getSettings: () => ({ width: 1280, height: 720, deviceId: "cam-1" }),
        },
      ],
    } as unknown as MediaStream;

    const getUserMedia = vi.fn().mockResolvedValue(fakeStream);
    const enumerateDevices = vi.fn().mockResolvedValue([
      { kind: "videoinput", deviceId: "cam-1", label: "USB Metrology Cam" },
    ]);

    Object.defineProperty(navigator, "mediaDevices", {
      value: {
        getUserMedia,
        enumerateDevices,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      },
      configurable: true,
    });

    const { result, unmount } = renderHook(() => useWebcam());
    await waitFor(() => expect(result.current.devices).toHaveLength(1));

    await act(async () => {
      await result.current.start();
    });

    expect(result.current.status).toBe("live");
    expect(result.current.actualSize).toEqual({ width: 1280, height: 720 });
    expect(result.current.stream).toBe(fakeStream);

    act(() => {
      result.current.stop();
    });
    expect(stopTrack).toHaveBeenCalledTimes(1);
    expect(result.current.status).toBe("idle");
    expect(result.current.stream).toBeNull();

    // Re-start and confirm unmount also cleans up active tracks.
    await act(async () => {
      await result.current.start();
    });
    unmount();
    expect(stopTrack).toHaveBeenCalledTimes(2);
  });

  it("maps NotAllowedError to a clear permission message", async () => {
    const denied = new DOMException("Permission dismissed", "NotAllowedError");
    Object.defineProperty(navigator, "mediaDevices", {
      value: {
        getUserMedia: vi.fn().mockRejectedValue(denied),
        enumerateDevices: vi.fn().mockResolvedValue([]),
      },
      configurable: true,
    });

    const { result } = renderHook(() => useWebcam());
    await act(async () => {
      await result.current.start();
    });

    expect(result.current.status).toBe("error");
    expect(result.current.error).toMatch(/permission/i);
  });

  it("reports a clear error when navigator.mediaDevices is unavailable", async () => {
    Object.defineProperty(navigator, "mediaDevices", {
      value: undefined,
      configurable: true,
    });

    const { result } = renderHook(() => useWebcam());
    await act(async () => {
      await result.current.start();
    });

    expect(result.current.status).toBe("error");
    expect(result.current.error).toMatch(/getUserMedia/i);
  });
});
