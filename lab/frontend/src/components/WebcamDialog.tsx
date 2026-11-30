import { useQueryClient } from "@tanstack/react-query";
import {
  Badge,
  Button,
  Callout,
  Dialog,
  ErrorBox,
  Field,
  NumberInput,
  ProgressBar,
  Select,
} from "@vitavision/ui";
import { Camera, Layers, Video, VideoOff } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { getBackend } from "../api/backend";
import type { ImageOut } from "../api/backend";
import {
  WEBCAM_RESOLUTIONS,
  captureVideoFrame,
  useWebcam,
  type WebcamResolution,
} from "../hooks/useWebcam";
import { useLab } from "../state/LabContext";

export function WebcamDialog({
  open,
  onOpenChange,
  onCaptured,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCaptured?: (image: ImageOut) => void;
}) {
  const backend = getBackend();
  const queryClient = useQueryClient();
  const { selectImage } = useLab();
  const webcam = useWebcam();

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const burstCancelRef = useRef(false);

  const [busy, setBusy] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [captureCount, setCaptureCount] = useState(0);
  const [burstCount, setBurstCount] = useState(5);
  const [burstIntervalMs, setBurstIntervalMs] = useState(500);
  const [burstProgress, setBurstProgress] = useState<{ done: number; total: number } | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.srcObject = webcam.stream;
  }, [webcam.stream, open]);

  const handleOpenChange = (nextOpen: boolean) => {
    if (!nextOpen) {
      burstCancelRef.current = true;
      webcam.stop();
      setBurstProgress(null);
      setUploadError(null);
    }
    onOpenChange(nextOpen);
  };

  const snapOnce = async () => {
    const video = videoRef.current;
    if (!video || webcam.status !== "live") return;
    setBusy(true);
    setUploadError(null);
    try {
      const file = await captureVideoFrame(video, "webcam");
      if (!file) {
        setUploadError("Video frame is not ready yet — wait a moment and try again.");
        return;
      }
      const uploaded = await backend.uploadImage(file);
      await queryClient.invalidateQueries({ queryKey: ["images"] });
      selectImage(uploaded.id);
      setCaptureCount((n) => n + 1);
      onCaptured?.(uploaded);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Failed to save captured frame.");
    } finally {
      setBusy(false);
    }
  };

  const startBurst = async () => {
    const video = videoRef.current;
    if (!video || webcam.status !== "live") return;
    const total = Math.max(2, Math.min(20, Math.round(burstCount)));
    const delay = Math.max(150, Math.round(burstIntervalMs));
    burstCancelRef.current = false;
    setUploadError(null);
    setBurstProgress({ done: 0, total });

    try {
      let lastUploaded: ImageOut | null = null;
      for (let i = 0; i < total; i++) {
        if (burstCancelRef.current) break;
        const file = await captureVideoFrame(video, `burst-${i + 1}`);
        if (file) {
          lastUploaded = await backend.uploadImage(file);
          setCaptureCount((n) => n + 1);
        }
        setBurstProgress({ done: i + 1, total });
        if (i + 1 < total && !burstCancelRef.current) {
          await new Promise((resolve) => window.setTimeout(resolve, delay));
        }
      }
      await queryClient.invalidateQueries({ queryKey: ["images"] });
      if (lastUploaded) {
        selectImage(lastUploaded.id);
        onCaptured?.(lastUploaded);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Burst capture failed.");
    } finally {
      setBurstProgress(null);
    }
  };

  const statusTone =
    webcam.status === "live" ? "normal" : webcam.status === "error" ? "defect" : "neutral";
  const statusLabel =
    webcam.status === "live"
      ? webcam.actualSize
        ? `Live · ${webcam.actualSize.width}×${webcam.actualSize.height}`
        : "Live"
      : webcam.status === "starting"
        ? "Starting…"
        : webcam.status === "error"
          ? "Error"
          : "Idle";

  return (
    <Dialog
      open={open}
      onOpenChange={handleOpenChange}
      title="Webcam capture"
      description="Acquire frames from a connected camera into the active library (converted to grayscale on ingest)."
      className="max-w-2xl"
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-2 gap-3">
          <Field label="Camera device">
            <Select
              value={webcam.deviceId}
              onValueChange={(id) => {
                webcam.setDeviceId(id);
                if (webcam.status === "live") void webcam.start(id, webcam.resolution);
              }}
              options={
                webcam.devices.length > 0
                  ? webcam.devices.map((d, idx) => ({
                      value: d.deviceId,
                      label: d.label || `Camera ${idx + 1}`,
                    }))
                  : [{ value: "", label: "Default camera" }]
              }
            />
          </Field>
          <Field label="Resolution preset">
            <Select
              value={webcam.resolution}
              onValueChange={(v) => {
                const res = v as WebcamResolution;
                webcam.setResolution(res);
                if (webcam.status === "live") void webcam.start(webcam.deviceId, res);
              }}
              options={(Object.keys(WEBCAM_RESOLUTIONS) as WebcamResolution[]).map((key) => ({
                value: key,
                label: WEBCAM_RESOLUTIONS[key].label,
              }))}
            />
          </Field>
        </div>

        <div className="relative overflow-hidden rounded-control border border-line bg-canvas">
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="aspect-video w-full object-contain"
          />
          {webcam.status !== "live" && (
            <div className="absolute inset-0 grid place-items-center p-4 text-center text-xs text-fg-muted">
              Click “Start camera” to preview live video.
            </div>
          )}
          <div className="absolute top-2 left-2 flex items-center gap-2">
            <Badge tone={statusTone}>{statusLabel}</Badge>
            {captureCount > 0 && <Badge tone="info">{captureCount} saved</Badge>}
          </div>
        </div>

        {(webcam.error ?? uploadError) !== null && (
          <ErrorBox>{webcam.error ?? uploadError}</ErrorBox>
        )}

        <div className="flex flex-wrap items-center gap-2">
          {webcam.status === "live" ? (
            <Button
              size="sm"
              icon={<VideoOff />}
              onClick={webcam.stop}
              disabled={burstProgress !== null}
            >
              Stop camera
            </Button>
          ) : (
            <Button
              size="sm"
              variant="primary"
              icon={<Video />}
              loading={webcam.status === "starting"}
              onClick={() => void webcam.start()}
            >
              Start camera
            </Button>
          )}
          <Button
            size="sm"
            variant="primary"
            icon={<Camera />}
            disabled={webcam.status !== "live" || burstProgress !== null}
            loading={busy}
            onClick={() => void snapOnce()}
          >
            Snap to Library
          </Button>
        </div>

        <div className="flex flex-wrap items-end gap-2 rounded-control border border-line bg-raised p-2.5">
          <Field label="Burst frames" className="w-28">
            <NumberInput
              min={2}
              max={20}
              step={1}
              value={burstCount}
              onValueChange={setBurstCount}
            />
          </Field>
          <Field label="Interval (ms)" className="w-28">
            <NumberInput
              min={150}
              max={5000}
              step={50}
              value={burstIntervalMs}
              onValueChange={setBurstIntervalMs}
            />
          </Field>
          {burstProgress === null ? (
            <Button
              size="sm"
              icon={<Layers />}
              disabled={webcam.status !== "live" || busy}
              onClick={() => void startBurst()}
            >
              Capture burst
            </Button>
          ) : (
            <Button
              size="sm"
              onClick={() => {
                burstCancelRef.current = true;
              }}
            >
              Cancel burst
            </Button>
          )}
          <div className="ml-auto text-[11px] text-fg-subtle">
            Frames become immediately selectable for Teach, Motion, and Calibration.
          </div>
        </div>

        {burstProgress !== null && (
          <ProgressBar
            fraction={burstProgress.done / Math.max(burstProgress.total, 1)}
            label={`Capturing ${burstProgress.done}/${burstProgress.total}`}
          />
        )}

        <Callout tone="info">
          Single frames are PNG-encoded at the active video stream resolution and added directly to
          the session library.
        </Callout>
      </div>
    </Dialog>
  );
}
