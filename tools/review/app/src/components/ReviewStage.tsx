/** One run's results over the picture, with the reviewer's marks. The picture is drawn with
 * stage2d, whose image coordinates name pixel centres as the library's do. */

import {
  DraftShape,
  ImageLayer,
  ImageStage,
  PointSet,
  PolylineSet,
  STAGE_HIT_PRIORITY,
  StageReadout,
  StageSurface,
  useStageHitTest,
  type DraftShapeSpec,
  type MarkerShape,
  type Point,
  type PointSetItem,
  type PolylineSetItem,
  type StageHandle,
  type StageView,
  type StageViewChange,
} from "@vitavision/stage2d";
import { memo, useMemo, useState, type ReactNode, type Ref } from "react";

import { imageUrl, type Remark, type ResultLayer, type ReviewCase } from "../model/api";
import { colourOf, REMARK_COLOUR } from "../model/colours";
import { factsOf } from "../model/review";

/** An open ring, so that the pinned place itself stays visible. */
const RING: Readonly<Record<string, MarkerShape>> = {
  ring: {
    paint: "line",
    size: 9,
    path: (x, y, u) => `M${x - 9 * u} ${y}a${9 * u} ${9 * u} 0 1 0 ${18 * u} 0a${9 * u} ${9 * u} 0 1 0 ${-18 * u} 0`,
  },
};
const PANS = ["middle", "right"] as const;

const ResultLayerView = memo(function ResultLayerView({ layer, marked }: { layer: ResultLayer; marked: string | null }) {
  const colour = layer.colour === "cycle" ? null : colourOf(layer.colour, 0);
  const lines = useMemo<PolylineSetItem[]>(
    () =>
      layer.shape === "lines"
        ? layer.items.map((points, i) => ({ id: `${layer.id}:${i}`, points, stroke: colour ?? colourOf("cycle", i), dashed: layer.dashed }))
        : [],
    [layer, colour],
  );
  const points = useMemo<PointSetItem[]>(
    () => (layer.shape === "points" ? layer.items.map((p, i) => ({ id: `${layer.id}:${i}`, x: p[0]!, y: p[1]! })) : []),
    [layer],
  );
  const selected = useMemo(() => (marked?.startsWith(`${layer.id}:`) ? [marked] : []), [marked, layer.id]);
  if (layer.shape === "lines")
    return <PolylineSet items={lines} selected={selected} interactive={false} vertexScale={64} layerId={layer.id} label={layer.label} />;
  const items =
    colour === null ? points.map((p, i) => ({ ...p, color: colourOf("cycle", i) })) : points.map((p) => ({ ...p, color: colour }));
  return <PointSet items={items} kind="plus" selectedIds={selected} layerId={layer.id} label={layer.label} />;
});

/** What is under the pointer, in words. */
function Hovered({ at, layers }: { at: Point | null; layers: readonly ResultLayer[] }) {
  const { hitTestAll } = useStageHitTest();
  const hit = at && hitTestAll(at).find((h) => layers.some((l) => l.id === h.layerId));
  const found = hit && factsOf(layers, String(hit.id));
  return (
    <div className="flex items-center gap-2">
      {found && (
        <span className="rounded-control bg-overlay/90 px-2 py-1 text-xs text-fg shadow-lg">
          <b className="font-medium">{found.label}</b>
          {found.facts.map(([name, value]) => ` · ${name} ${value}`)}
        </span>
      )}
      <StageReadout cursor={at} />
    </div>
  );
}

function RemarkSurface({ onMark, onSelect }: { onMark: (from: Point, to: Point | null) => void; onSelect: (id: string) => void }) {
  const { hitTestAll } = useStageHitTest();
  const [draft, setDraft] = useState<DraftShapeSpec | null>(null);
  return (
    <>
      <StageSurface
        cursor="crosshair"
        onPress={({ point: from, radius }) => ({
          onMove: (to) => setDraft({ kind: "rect", from, to }),
          onCancel: () => setDraft(null),
          onEnd: (to, _event, moved) => {
            setDraft(null);
            const old = moved ? undefined : hitTestAll(from, radius).find((h) => h.layerId.startsWith("remark"));
            if (old) onSelect(String(old.id));
            else onMark(from, moved ? to : null);
          },
        })}
      />
      <DraftShape shape={draft} stroke={REMARK_COLOUR} />
    </>
  );
}

export interface ReviewStageProps {
  reviewed: ReviewCase;
  size: [number, number];
  layers: readonly ResultLayer[];
  remarks: readonly Remark[];
  selected: Remark | null;
  run: string | null;
  onMark: (from: Point, to: Point | null) => void;
  onSelect: (id: string) => void;
  gain: number;
  view: StageView | null;
  onView: (view: StageView, change: StageViewChange) => void;
  toolbar?: ReactNode;
  banner?: ReactNode;
  ref?: Ref<StageHandle> | undefined;
}

export function ReviewStage({
  reviewed,
  size,
  layers,
  remarks,
  selected,
  run,
  onMark,
  onSelect,
  gain,
  view,
  onView,
  toolbar,
  banner,
  ref,
}: ReviewStageProps) {
  const [cursor, setCursor] = useState<Point | null>(null);
  const pins = useMemo<PointSetItem[]>(
    () =>
      remarks.map((r) =>
        r.kind === "pin"
          ? { id: r.id, x: r.x, y: r.y, kind: "ring", color: REMARK_COLOUR, label: r.category ?? "?" }
          : { id: r.id, x: r.x, y: r.y, kind: "dot", color: REMARK_COLOUR, label: r.category ?? "?" },
      ),
    [remarks],
  );
  const boxes = useMemo<PolylineSetItem[]>(
    () =>
      remarks
        .filter((r) => r.kind === "box")
        .map(({ id, x, y, width = 0, height = 0 }) => ({
          id,
          closed: true,
          points: [x, y, x + width, y, x + width, y + height, x, y + height],
        })),
    [remarks],
  );
  const chosen = useMemo(() => (selected ? [selected.id] : []), [selected]);
  const marked = selected && selected.run === run ? (selected.nearest?.id ?? null) : null;
  return (
    <ImageStage
      ref={ref}
      image={{ width: size[0], height: size[1] }}
      view={view}
      onView={onView}
      initialView="fit"
      shortcuts={false}
      panButton={PANS}
      doubleClickFit={false}
      label={`${reviewed.title}${run ? `, run ${run}` : ""}`}
      toolbar={toolbar}
      banner={banner}
      readout={<Hovered at={cursor} layers={layers} />}
      onHover={setCursor}
    >
      <ImageLayer src={imageUrl(reviewed.id)} alt={reviewed.title} gain={gain} />
      {layers.map((layer) => (
        <ResultLayerView key={layer.id} layer={layer} marked={marked} />
      ))}
      <PolylineSet
        items={boxes}
        selected={chosen}
        stroke={REMARK_COLOUR}
        interactive={false}
        layerId="remark-box"
        priority={STAGE_HIT_PRIORITY.point + 5}
        label="Boxes"
      />
      <PointSet
        items={pins}
        markers={RING}
        selectedIds={chosen}
        layerId="remark-pin"
        priority={STAGE_HIT_PRIORITY.point + 10}
        label="Pins"
      />
      <RemarkSurface onMark={onMark} onSelect={onSelect} />
    </ImageStage>
  );
}
