import { useCallback, useEffect, useRef, useState } from "react";

export type WebcamStatus = "idle" | "starting" | "live" | "error";

export type WebcamResolution = "640x480" | "1280x720" | "1920x1080";

export const WEBCAM_RESOLUTIONS: Record<WebcamResolution, { width: number; height: number; label: string }> = {
  "640x480": { width: 640, height: 480, label: "640×480 (VGA)" },
  "1280x720": { width: 1280, height: 720, label: "1280×720 (HD)" },
  "1920x1080": { width: 1920, height: 1080, label: "1920×1080 (Full HD)" },
};

function formatCameraError(err: unknown): string {
  if (err instanceof DOMException) {
    switch (err.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Camera access was denied. Allow camera permission in your browser or OS settings.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No camera device was found.";
      case "NotReadableError":
      case "TrackStartError":
        return "The camera is already in use by another application.";
      case "OverconstrainedError":
        return "The selected camera does not support that resolution or device ID.";
      default:
        return err.message || `Camera error (${err.name}).`;
    }
  }
  return err instanceof Error ? err.message : "Failed to start camera.";
}

function stopTracks(stream: MediaStream | null): void {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

export async function captureVideoFrame(
  video: HTMLVideoElement,
  prefix = "webcam",
): Promise<File | null> {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (width === 0 || height === 0) return null;

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, width, height);

  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) return null;
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  return new File([blob], `${prefix}-${stamp}.png`, { type: "image/png" });
}

export function useWebcam() {
  const [status, setStatus] = useState<WebcamStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState<string>("");
  const [resolution, setResolution] = useState<WebcamResolution>("1280x720");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [actualSize, setActualSize] = useState<{ width: number; height: number } | null>(null);

  const streamRef = useRef<MediaStream | null>(null);

  const refreshDevices = useCallback(async () => {
    const media = navigator.mediaDevices;
    if (!media?.enumerateDevices) return;
    try {
      const list = await media.enumerateDevices();
      const cams = list.filter((d) => d.kind === "videoinput");
      setDevices(cams);
      setDeviceId((current) => (current && cams.some((c) => c.deviceId === current) ? current : (cams[0]?.deviceId ?? "")));
    } catch {
      // Ignore enumeration errors before permission is granted.
    }
  }, []);

  useEffect(() => {
    void refreshDevices();
    const media = navigator.mediaDevices;
    if (!media?.addEventListener) return;
    const onChange = () => void refreshDevices();
    media.addEventListener("devicechange", onChange);
    return () => media.removeEventListener("devicechange", onChange);
  }, [refreshDevices]);

  const stop = useCallback(() => {
    stopTracks(streamRef.current);
    streamRef.current = null;
    setStream(null);
    setActualSize(null);
    setStatus("idle");
  }, []);

  useEffect(() => () => stopTracks(streamRef.current), []);

  const start = useCallback(
    async (overrideDeviceId?: string, overrideResolution?: WebcamResolution) => {
      const targetDevice = overrideDeviceId ?? deviceId;
      const targetRes = overrideResolution ?? resolution;
      const preset = WEBCAM_RESOLUTIONS[targetRes];

      stopTracks(streamRef.current);
      streamRef.current = null;
      setStream(null);
      setActualSize(null);
      setError(null);

      const getUserMedia = navigator.mediaDevices?.getUserMedia?.bind(navigator.mediaDevices);
      if (!getUserMedia) {
        setStatus("error");
        setError("Camera capture (navigator.mediaDevices.getUserMedia) is unavailable in this context.");
        return;
      }

      setStatus("starting");
      try {
        const videoConstraint: MediaTrackConstraints = {
          width: { ideal: preset.width },
          height: { ideal: preset.height },
          ...(targetDevice ? { deviceId: { exact: targetDevice } } : {}),
        };
        const nextStream = await getUserMedia({ video: videoConstraint, audio: false });
        streamRef.current = nextStream;
        setStream(nextStream);
        setStatus("live");

        const track = nextStream.getVideoTracks()[0];
        const settings = track?.getSettings?.();
        if (settings?.width && settings?.height) {
          setActualSize({ width: settings.width, height: settings.height });
        }
        if (settings?.deviceId) {
          setDeviceId(settings.deviceId);
        }
        await refreshDevices();
      } catch (err) {
        stopTracks(streamRef.current);
        streamRef.current = null;
        setStream(null);
        setStatus("error");
        setError(formatCameraError(err));
      }
    },
    [deviceId, resolution, refreshDevices],
  );

  return {
    status,
    error,
    devices,
    deviceId,
    setDeviceId,
    resolution,
    setResolution,
    stream,
    actualSize,
    start,
    stop,
  };
}
