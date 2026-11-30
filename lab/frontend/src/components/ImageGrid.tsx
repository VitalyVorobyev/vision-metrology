/**
 * The open frames, as a grid of thumbnails.
 *
 * A grid rather than the old 224 px column: a capture is browsed by comparing
 * frames, and a single-file-wide list makes that a scrolling exercise.
 *
 * Each card fetches its thumbnail **only once it is near the viewport** (`Thumb`),
 * which is what keeps a folder of thousands of frames cheap to open.
 *
 * Not workbench's `SequenceNavigator`: that is one row of small thumbnails for
 * stepping, which the header uses. Browsing a capture wants a grid, each frame's
 * name and size, and a double-click to open it.
 */

import { cn, focusRing } from "@vitavision/ui";
import { X } from "lucide-react";

import type { ImageOut } from "../api/backend";
import { Thumb } from "./Thumb";

export function ImageGrid({
  images,
  selectedId,
  onSelect,
  onOpen,
  onDelete,
}: {
  images: ImageOut[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onOpen: (id: string) => void;
  onDelete?: (id: string) => void;
}) {
  return (
    <ul className="grid h-full grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] content-start gap-3 overflow-y-auto p-1">
      {images.map((img) => (
        <li key={img.id}>
          <Card
            image={img}
            selected={img.id === selectedId}
            onSelect={() => onSelect(img.id)}
            onOpen={() => onOpen(img.id)}
            onDelete={onDelete ? () => onDelete(img.id) : undefined}
          />
        </li>
      ))}
    </ul>
  );
}

function Card({
  image,
  selected,
  onSelect,
  onOpen,
  onDelete,
}: {
  image: ImageOut;
  selected: boolean;
  onSelect: () => void;
  onOpen: () => void;
  onDelete?: (() => void) | undefined;
}) {
  return (
    <div className="group relative">
      <button
        type="button"
        onClick={onSelect}
        onDoubleClick={onOpen}
        title={image.path ?? image.filename}
        className={cn(
          "flex w-full flex-col gap-1 rounded-control border p-1.5 text-left transition-colors",
          focusRing,
          selected ? "border-signal bg-signal/10" : "border-line hover:border-line-strong",
        )}
      >
        <div className="aspect-square w-full overflow-hidden rounded bg-canvas">
          <Thumb imageId={image.id} alt={image.filename} className="h-full w-full object-contain" />
        </div>
        <span className="truncate text-xs text-fg-muted">{image.filename}</span>
        <span className="font-mono text-[10px] text-fg-subtle">
          {image.width}×{image.height}
        </span>
      </button>
      {onDelete && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onDelete();
          }}
          aria-label={`Remove ${image.filename}`}
          title={`Remove ${image.filename}`}
          className={cn(
            "absolute top-2.5 right-2.5 grid size-5 place-items-center rounded-control border border-line bg-surface/90 text-fg-subtle opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100 hover:border-defect hover:text-defect",
            focusRing,
          )}
        >
          <X className="size-3" aria-hidden />
        </button>
      )}
    </div>
  );
}
