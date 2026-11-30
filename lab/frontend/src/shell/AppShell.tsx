/**
 * The frame every workspace lives in: header, rail, canvas, inspector, status.
 *
 * Built on `@vitavision/workbench`'s `AppShell`, which owns the viewport-filling layout, the
 * landmarks and the resizable, remembered inspector. This component decides what goes in
 * each slot.
 *
 * The canvas is mounted **here**, once, and every route draws into it through `LabContext`.
 * That is what lets stepping from Teach to Find keep the image on screen at the same zoom
 * instead of unmounting and re-fetching it.
 *
 * The workspace rail goes in workbench's `rail` slot, a fixed-width `<nav>` at the far left
 * outside the resizable panels, rather than in `left`, which is a resizable panel.
 */

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button, DensityProvider, Empty, ErrorBox, Skeleton, ThemeToggle } from "@vitavision/ui";
import { AppShell as WorkbenchShell } from "@vitavision/workbench";
import { Camera } from "lucide-react";
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { useNavigate } from "react-router";

import { getBackend } from "../api/backend";
import { CanvasStage } from "../canvas/CanvasStage";
import { WebcamDialog } from "../components/WebcamDialog";
import { useLab } from "../state/LabContext";
import { FrameSwitcher } from "./FrameSwitcher";
import { StatusBar } from "./StatusBar";
import { LAB_THEME_STORAGE_KEY } from "./theme";
import { WorkspaceRail } from "./WorkspaceRail";

/** Where the inspector's width is remembered (`<key>:right`). */
const SHELL_STORAGE_KEY = "metrology-lab-shell";

function matchesAccept(name: string, accept: string): boolean {
  const exts = accept
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  if (exts.length === 0) return true;
  const lower = name.toLowerCase();
  return exts.some((ext) => lower.endsWith(ext));
}

export function AppShell({
  steps,
  inspector,
  /** Set by a workspace that owns the whole area (the Library grid), which
   * replaces the canvas rather than drawing over it. */
  fullBleed,
}: {
  steps?: ReactNode;
  inspector: ReactNode;
  fullBleed?: ReactNode;
}) {
  const backend = getBackend();
  const desktop = backend.canOpenFiles();
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { selectedImage, imagesLoading, selectImage } = useLab();

  const [webcamOpen, setWebcamOpen] = useState(false);
  const [dragging, setDragging] = useState(false);

  const uploadDroppedFiles = useMutation({
    mutationFn: async (files: File[]) => {
      const uploaded = [];
      for (const file of files) uploaded.push(await backend.uploadImage(file));
      return uploaded;
    },
    onSuccess: (frames) => {
      void queryClient.invalidateQueries({ queryKey: ["images"] });
      if (frames[0]) selectImage(frames[0].id);
    },
  });

  const openDroppedPaths = useMutation({
    mutationFn: (paths: string[]) => backend.openImagePaths(paths),
    onSuccess: (frames) => {
      void queryClient.invalidateQueries({ queryKey: ["images"] });
      if (frames[0]) selectImage(frames[0].id);
    },
  });

  const loadSamples = useMutation({
    mutationFn: () => backend.loadSamples(),
    onSuccess: (frames) => {
      void queryClient.invalidateQueries({ queryKey: ["images"] });
      if (frames[0]) selectImage(frames[0].id);
    },
  });

  const ingestFiles = useCallback(
    (files: File[]) => {
      const accept = typeof backend.imageAccept === "function" ? backend.imageAccept() : "";
      const valid = files.filter((f) => f.type.startsWith("image/") || matchesAccept(f.name, accept));
      if (valid.length > 0) uploadDroppedFiles.mutate(valid);
    },
    [backend, uploadDroppedFiles],
  );

  // Global clipboard image paste (Cmd/Ctrl+V).
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      const files: File[] = [];
      for (const item of items) {
        if (item.kind === "file" && item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) files.push(f);
        }
      }
      if (files.length === 0) return;
      event.preventDefault();
      ingestFiles(files);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [ingestFiles]);

  // Global drag-and-drop outside Library (Library mounts workbench's own FileDrop).
  const hasFullBleed = fullBleed !== undefined;
  useEffect(() => {
    if (hasFullBleed) return;
    const accept = typeof backend.imageAccept === "function" ? backend.imageAccept() : "";

    if (desktop && typeof backend.onFileDrop === "function") {
      return backend.onFileDrop({
        onEnter: () => setDragging(true),
        onLeave: () => setDragging(false),
        onDrop: (paths) => {
          setDragging(false);
          const valid = paths.filter((p) => matchesAccept(p, accept));
          if (valid.length > 0) openDroppedPaths.mutate(valid);
        },
      });
    }

    const onDragOver = (event: DragEvent) => {
      if (!event.dataTransfer?.types.includes("Files")) return;
      event.preventDefault();
      setDragging(true);
    };
    const onDragLeave = (event: DragEvent) => {
      if (event.relatedTarget === null) setDragging(false);
    };
    const onDrop = (event: DragEvent) => {
      setDragging(false);
      if (!event.dataTransfer?.files?.length) return;
      event.preventDefault();
      ingestFiles(Array.from(event.dataTransfer.files));
    };
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [hasFullBleed, desktop, backend, ingestFiles, openDroppedPaths]);

  return (
    <>
      <WorkbenchShell
        className="h-full"
        storageKey={SHELL_STORAGE_KEY}
        header={
          // `relative` because the frame switcher's dropdown is positioned against this bar.
          <div className="relative flex items-center gap-3 border-b border-line bg-surface px-3 py-1.5">
            <h1 className="shrink-0 text-sm font-semibold tracking-tight text-fg">Visual Metrology Lab</h1>
            <FrameSwitcher />
            <div className="ml-auto flex items-center gap-1.5">
              <Button
                size="sm"
                variant="ghost"
                icon={<Camera />}
                onClick={() => setWebcamOpen(true)}
                title="Capture from webcam"
                aria-label="Capture from webcam"
              >
                Webcam
              </Button>
              <ThemeToggle storageKey={LAB_THEME_STORAGE_KEY} />
            </div>
          </div>
        }
        rail={<WorkspaceRail />}
        main={
          <div className="relative flex h-full min-h-0 flex-col">
            {steps && <div className="border-b border-line bg-surface">{steps}</div>}
            <div className="min-h-0 flex-1 p-2">
              {fullBleed ??
                (imagesLoading ? (
                  <Skeleton className="h-full w-full" />
                ) : selectedImage === null ? (
                  <div className="grid h-full place-items-center p-6">
                    <div className="flex max-w-md flex-col items-center gap-3 text-center">
                      <Empty>
                        Open or capture a frame to begin, drop an image here, or paste from your
                        clipboard.
                      </Empty>
                      <div className="flex flex-wrap justify-center gap-2">
                        <Button
                          size="sm"
                          variant="primary"
                          loading={loadSamples.isPending}
                          onClick={() => loadSamples.mutate()}
                        >
                          Load sample suite
                        </Button>
                        <Button size="sm" icon={<Camera />} onClick={() => setWebcamOpen(true)}>
                          Webcam…
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => void navigate("/library")}>
                          Open Library
                        </Button>
                      </div>
                      {loadSamples.isError && <ErrorBox>{loadSamples.error.message}</ErrorBox>}
                    </div>
                  </div>
                ) : (
                  <CanvasStage image={selectedImage} />
                ))}
            </div>
            {dragging && !hasFullBleed && (
              <div className="pointer-events-none absolute inset-2 z-30 grid place-items-center rounded-control border-2 border-dashed border-signal bg-signal/10 text-sm font-medium text-signal">
                Drop images to open
              </div>
            )}
          </div>
        }
        right={
          <div className="p-2">
            <DensityProvider value="compact">{inspector}</DensityProvider>
          </div>
        }
        rightSize={{ defaultSize: 384, minSize: 288, maxSize: 640 }}
        bottom={<StatusBar />}
      />

      <WebcamDialog open={webcamOpen} onOpenChange={setWebcamOpen} />
    </>
  );
}
