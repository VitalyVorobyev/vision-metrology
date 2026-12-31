/**
 * Features workspace step: Ribbon Tracker (`RibbonTracker`).
 *
 * Tracks a two-walled ribbon along a prior polyline and measures centerline, walls,
 * width profile, and per-station reject diagnostics.
 */

import { useMutation } from "@tanstack/react-query";
import { LineChart } from "@vitavision/charts";
import type { Series } from "@vitavision/charts";
import {
  Badge,
  Button,
  ErrorBox,
  Field,
  NumberInput,
  Panel,
  ReadoutStrip,
  SegmentedControl,
  Switch,
  Table,
} from "@vitavision/ui";
import type { Column } from "@vitavision/ui";
import { useEffect, useMemo, useState } from "react";

import { getBackend } from "../../api/backend";
import type { RibbonResponse, RibbonStationOut } from "../../api/backend";
import { toMeasurePrimitives } from "../../overlay/toMeasurePrimitive";
import { useLab } from "../../state/LabContext";
import { FeaturesShell } from "../FeaturesPage";

const STATION_COLUMNS: Column<RibbonStationOut>[] = [
  { key: "pos", header: "Center (x, y)", cell: (r) => `${r.x.toFixed(1)}, ${r.y.toFixed(1)}` },
  {
    key: "w",
    header: "Width",
    numeric: true,
    cell: (r) => (r.width != null ? r.width.toFixed(2) : "—"),
  },
  {
    key: "off",
    header: "Offset",
    numeric: true,
    cell: (r) => (r.offset != null ? r.offset.toFixed(2) : "—"),
  },
  {
    key: "status",
    header: "Status",
    cell: (r) =>
      r.reject ? (
        <Badge tone="defect">{r.reject}</Badge>
      ) : (
        <Badge tone="normal">ok</Badge>
      ),
  },
];

function defaultHorizontalPrior(w: number, h: number): [number, number][] {
  const m = Math.max(8, Math.round(w * 0.06));
  const y = Math.round(h * 0.5);
  return [
    [m, y],
    [w - m, y],
  ];
}

export function RibbonPage() {
  const { selectedImage, roi, setRoiMode, setOverlay, setPreviewUrl } = useLab();

  const [polarity, setPolarity] = useState<"light" | "dark">("light");
  const [minWidth, setMinWidth] = useState(6);
  const [maxWidth, setMaxWidth] = useState(36);
  const [spacing, setSpacing] = useState(4);
  const [maxOffset, setMaxOffset] = useState(28);
  const [halfWidth, setHalfWidth] = useState(2);
  const [threshold, setThreshold] = useState(12);
  const [passes, setPasses] = useState(3);
  const [coupled, setCoupled] = useState(true);
  const [customPrior, setCustomPrior] = useState<[number, number][] | null>(null);
  const [last, setLast] = useState<{ imageId: string; res: RibbonResponse } | null>(null);

  useEffect(() => {
    setRoiMode(true);
    setPreviewUrl(null);
    return () => {
      setRoiMode(false);
      setOverlay([]);
    };
  }, [setRoiMode, setPreviewUrl, setOverlay]);

  const prior = useMemo<[number, number][]>(() => {
    if (customPrior && customPrior.length >= 2) return customPrior;
    if (!selectedImage) {
      return [
        [16, 96],
        [240, 96],
      ];
    }
    return defaultHorizontalPrior(selectedImage.width, selectedImage.height);
  }, [customPrior, selectedImage]);

  const mutation = useMutation({
    mutationFn: () => {
      if (!selectedImage) throw new Error("Open an image first.");
      return getBackend().featuresRibbon({
        image_id: selectedImage.id,
        prior,
        polarity,
        min_width: minWidth,
        max_width: maxWidth,
        spacing,
        max_offset: maxOffset,
        half_width: halfWidth,
        threshold,
        coupled,
        passes,
      });
    },
    onSuccess: (res) => {
      if (!selectedImage) return;
      setLast({ imageId: selectedImage.id, res });
      setOverlay(toMeasurePrimitives(res.overlay));
    },
  });

  const data = selectedImage && last?.imageId === selectedImage.id ? last.res : null;

  const widthSeries: Series[] = useMemo(() => {
    if (!data) return [];
    const pts = data.stations
      .map((s, idx) => (s.width != null ? { x: idx, y: s.width } : null))
      .filter((p): p is { x: number; y: number } => p !== null);
    return pts.length > 0 ? [{ name: "width (px)", points: pts }] : [];
  }, [data]);

  return (
    <FeaturesShell>
      <div className="flex flex-col gap-4">
        <Panel
          title="Ribbon Tracker"
          actions={data ? <Badge tone="info">{data.elapsed_ms.toFixed(1)} ms</Badge> : null}
        >
          <div className="flex flex-col gap-3">
            <Field label="Prior curve presets" description="Or draw a box on the canvas and snap its midline.">
              <div className="flex flex-wrap gap-1.5">
                <Button
                  size="sm"
                  onClick={() =>
                    selectedImage &&
                    setCustomPrior(defaultHorizontalPrior(selectedImage.width, selectedImage.height))
                  }
                >
                  Horiz. mid
                </Button>
                <Button
                  size="sm"
                  onClick={() => {
                    if (!selectedImage) return;
                    const m = Math.max(8, Math.round(selectedImage.height * 0.06));
                    const x = Math.round(selectedImage.width * 0.5);
                    setCustomPrior([
                      [x, m],
                      [x, selectedImage.height - m],
                    ]);
                  }}
                >
                  Vert. mid
                </Button>
                <Button
                  size="sm"
                  disabled={!roi || roi[2] <= 0 || roi[3] <= 0}
                  onClick={() => {
                    if (!roi) return;
                    const ym = Math.round((roi[1] + roi[3] * 0.5) * 10) / 10;
                    setCustomPrior([
                      [Math.round(roi[0] * 10) / 10, ym],
                      [Math.round((roi[0] + roi[2]) * 10) / 10, ym],
                    ]);
                  }}
                >
                  From ROI
                </Button>
              </div>
            </Field>

            <div className="flex flex-col gap-1.5 rounded-control border border-line p-2">
              <div className="flex items-center justify-between text-[11px] text-fg-muted">
                <span>Prior vertices ({prior.length})</span>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    const lastPt = prior[prior.length - 1] ?? [100, 100];
                    setCustomPrior([...prior, [lastPt[0] + 20, lastPt[1]]]);
                  }}
                >
                  + Point
                </Button>
              </div>
              {prior.map(([vx, vy], idx) => (
                <div key={idx} className="grid grid-cols-[1fr_1fr_auto] items-center gap-1.5">
                  <NumberInput
                    aria-label={`Prior vertex ${idx + 1} x`}
                    step={1}
                    precision={1}
                    value={vx}
                    onValueChange={(nextX) =>
                      setCustomPrior(prior.map((pt, i) => (i === idx ? [nextX, pt[1]] : pt)))
                    }
                  />
                  <NumberInput
                    aria-label={`Prior vertex ${idx + 1} y`}
                    step={1}
                    precision={1}
                    value={vy}
                    onValueChange={(nextY) =>
                      setCustomPrior(prior.map((pt, i) => (i === idx ? [pt[0], nextY] : pt)))
                    }
                  />
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={prior.length <= 2}
                    onClick={() => setCustomPrior(prior.filter((_, i) => i !== idx))}
                  >
                    ×
                  </Button>
                </div>
              ))}
            </div>

            <Field label="Polarity">
              <SegmentedControl
                value={polarity}
                onValueChange={(v) => setPolarity(v as "light" | "dark")}
                options={[
                  { value: "light", label: "Light ribbon" },
                  { value: "dark", label: "Dark ribbon" },
                ]}
              />
            </Field>

            <div className="grid grid-cols-2 gap-2">
              <Field label="Min width (px)">
                <NumberInput min={1} max={200} step={1} precision={1} value={minWidth} onValueChange={setMinWidth} />
              </Field>
              <Field label="Max width (px)">
                <NumberInput min={2} max={300} step={1} precision={1} value={maxWidth} onValueChange={setMaxWidth} />
              </Field>
              <Field label="Spacing (px)">
                <NumberInput min={1} max={50} step={0.5} precision={1} value={spacing} onValueChange={setSpacing} />
              </Field>
              <Field label="Max offset (px)">
                <NumberInput min={2} max={120} step={1} precision={1} value={maxOffset} onValueChange={setMaxOffset} />
              </Field>
              <Field label="Strip half-width">
                <NumberInput min={0} max={20} step={0.5} precision={1} value={halfWidth} onValueChange={setHalfWidth} />
              </Field>
              <Field label="Gradient thresh">
                <NumberInput min={1} max={150} step={1} precision={1} value={threshold} onValueChange={setThreshold} />
              </Field>
              <Field label="Tracking passes">
                <NumberInput min={1} max={10} step={1} value={passes} onValueChange={setPasses} />
              </Field>
              <div className="flex items-end pb-1">
                <Switch label="Coupled DP" checked={coupled} onCheckedChange={setCoupled} />
              </div>
            </div>

            <Button variant="primary" loading={mutation.isPending} onClick={() => mutation.mutate()}>
              Track ribbon
            </Button>
            {mutation.isError && <ErrorBox>{mutation.error.message}</ErrorBox>}
          </div>
        </Panel>

        {data && (
          <Panel
            title="Ribbon Summary"
            actions={
              <Badge tone={data.stop === "converged" ? "normal" : "warning"}>{data.stop}</Badge>
            }
          >
            <div className="flex flex-col gap-3">
              <ReadoutStrip
                items={[
                  { label: "Used / Stations", value: `${data.n_used} / ${data.station_count}` },
                  { label: "Support", value: `${(data.support * 100).toFixed(1)}%` },
                  {
                    label: "Path evidence",
                    value: data.path_evidence != null ? data.path_evidence.toFixed(2) : "—",
                  },
                  {
                    label: "Width mean",
                    value: data.width_mean != null ? `${data.width_mean.toFixed(2)} px` : "—",
                  },
                  {
                    label: "Center RMS",
                    value: data.center_rms != null ? `${data.center_rms.toFixed(3)} px` : "—",
                  },
                ]}
              />
              {widthSeries.length > 0 && (
                <LineChart
                  series={widthSeries}
                  label="Width profile"
                  xLabel="station"
                  yLabel="px"
                />
              )}
              {data.stations.length > 0 && (
                <div className="max-h-60 overflow-auto rounded-control border border-line">
                  <Table
                    columns={STATION_COLUMNS}
                    rows={data.stations.slice(0, 80)}
                    rowKey={(_r, idx) => String(idx)}
                  />
                </div>
              )}
            </div>
          </Panel>
        )}
      </div>
    </FeaturesShell>
  );
}
