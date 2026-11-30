/**
 * Features workspace steps: Blobs & Segmentation (Otsu, Adaptive, Region Growing, CCL),
 * and Laser Stripe Extraction (`LaserExtractor`).
 */

import { useMutation } from "@tanstack/react-query";
import {
  Badge,
  Button,
  ErrorBox,
  Field,
  NumberInput,
  Panel,
  ReadoutStrip,
  SegmentedControl,
  Select,
  Switch,
  Table,
} from "@vitavision/ui";
import type { Column } from "@vitavision/ui";
import { useEffect, useState } from "react";

import { getBackend } from "../../api/backend";
import type {
  BlobOut,
  LaserResponse,
  LaserSampleOut,
  SegmentResponse,
} from "../../api/backend";
import { toMeasurePrimitives } from "../../overlay/toMeasurePrimitive";
import { useLab } from "../../state/LabContext";
import { FeaturesShell } from "../FeaturesPage";

const BLOB_COLUMNS: Column<BlobOut>[] = [
  { key: "lbl", header: "#", cell: (r) => <Badge tone="info">#{r.label}</Badge> },
  { key: "area", header: "Area", numeric: true, cell: (r) => String(r.pixel_count) },
  { key: "pos", header: "Centroid", numeric: true, cell: (r) => `${r.cx.toFixed(1)}, ${r.cy.toFixed(1)}` },
  { key: "circ", header: "Circ", numeric: true, cell: (r) => r.circularity.toFixed(2) },
  { key: "sol", header: "Solid", numeric: true, cell: (r) => r.solidity.toFixed(2) },
];

const LASER_COLUMNS: Column<LaserSampleOut>[] = [
  { key: "x", header: "X", numeric: true, cell: (r) => r.x.toFixed(2) },
  { key: "y", header: "Y", numeric: true, cell: (r) => r.y.toFixed(2) },
  { key: "w", header: "Width", numeric: true, cell: (r) => r.width.toFixed(2) },
  { key: "s", header: "Score", numeric: true, cell: (r) => r.score.toFixed(1) },
];

export function BlobsPage() {
  const backend = getBackend();
  const { selectedImage, setOverlay, setPreviewUrl, setRoiMode } = useLab();

  const [mode, setMode] = useState<"otsu" | "fixed" | "adaptive" | "region_grow">("otsu");
  const [threshold, setThreshold] = useState(128);
  const [invert, setInvert] = useState(false);
  const [radius, setRadius] = useState(15);
  const [offset, setOffset] = useState(5.0);
  const [maxGap, setMaxGap] = useState(2.0);
  const [minArea, setMinArea] = useState(25);
  const [morphOp, setMorphOp] = useState<"none" | "open" | "close" | "erode" | "dilate">("none");
  const [morphRadius, setMorphRadius] = useState(1);
  const [showMask, setShowMask] = useState(true);
  const [last, setLast] = useState<{
    imageId: string;
    res: SegmentResponse;
    resolvedUrl: string;
  } | null>(null);

  useEffect(() => {
    setRoiMode(false);
    return () => {
      setOverlay([]);
      setPreviewUrl(null);
    };
  }, [setRoiMode, setOverlay, setPreviewUrl]);

  const active = selectedImage && last?.imageId === selectedImage.id ? last : null;

  useEffect(() => {
    setPreviewUrl(active && showMask ? active.resolvedUrl : null);
  }, [active, showMask, setPreviewUrl]);

  const mutation = useMutation({
    mutationFn: async () => {
      if (!selectedImage) throw new Error("Open an image first.");
      const res = await backend.featuresSegment({
        image_id: selectedImage.id,
        mode,
        threshold,
        invert,
        radius,
        offset,
        max_gap: maxGap,
        min_area: minArea,
        morph_op: morphOp,
        morph_radius: morphRadius,
        connectivity: 8,
      });
      const resolvedUrl = await backend.resolveCropUrl(res.mask_url);
      return { imageId: selectedImage.id, res, resolvedUrl };
    },
    onSuccess: (next) => {
      setLast(next);
      setOverlay(toMeasurePrimitives(next.res.overlay));
    },
  });

  return (
    <FeaturesShell>
      <div className="flex flex-col gap-4">
        <Panel
          title="Segmentation & Blobs"
          actions={active ? <Badge tone="info">{active.res.elapsed_ms.toFixed(1)} ms</Badge> : null}
        >
          <div className="flex flex-col gap-3">
            <Field label="Segmentation mode">
              <Select
                value={mode}
                onValueChange={(v) => setMode(v as typeof mode)}
                options={[
                  { value: "otsu", label: "Otsu global threshold" },
                  { value: "fixed", label: "Fixed threshold" },
                  { value: "adaptive", label: "Adaptive local mean" },
                  { value: "region_grow", label: "Edgel region growing" },
                ]}
              />
            </Field>

            {mode === "fixed" && (
              <Field label="Threshold (0..255)">
                <NumberInput min={0} max={255} step={1} precision={0} value={threshold} onValueChange={setThreshold} />
              </Field>
            )}

            {mode === "adaptive" && (
              <div className="grid grid-cols-2 gap-2">
                <Field label="Radius (px)">
                  <NumberInput min={1} max={128} step={1} precision={0} value={radius} onValueChange={setRadius} />
                </Field>
                <Field label="Offset">
                  <NumberInput min={-128} max={128} step={1} precision={1} value={offset} onValueChange={setOffset} />
                </Field>
              </div>
            )}

            {mode === "region_grow" && (
              <Field label="Max edge gap (px)">
                <NumberInput min={0.5} max={20} step={0.5} precision={1} value={maxGap} onValueChange={setMaxGap} />
              </Field>
            )}

            {mode !== "region_grow" && (
              <>
                <Switch checked={invert} onCheckedChange={setInvert} label="Invert foreground / background" />
                <div className="grid grid-cols-2 gap-2">
                  <Field label="Mask cleanup">
                    <Select
                      value={morphOp}
                      onValueChange={(v) => setMorphOp(v as typeof morphOp)}
                      options={[
                        { value: "none", label: "None" },
                        { value: "open", label: "Open" },
                        { value: "close", label: "Close" },
                        { value: "erode", label: "Erode" },
                        { value: "dilate", label: "Dilate" },
                      ]}
                    />
                  </Field>
                  {morphOp !== "none" && (
                    <Field label="Morph radius">
                      <NumberInput min={1} max={32} step={1} precision={0} value={morphRadius} onValueChange={setMorphRadius} />
                    </Field>
                  )}
                </div>
              </>
            )}

            <Field label="Min blob area (px²)">
              <NumberInput min={1} max={100000} step={10} precision={0} value={minArea} onValueChange={setMinArea} />
            </Field>

            <Button variant="primary" loading={mutation.isPending} onClick={() => mutation.mutate()}>
              Segment blobs
            </Button>
            {mutation.isError && <ErrorBox>{mutation.error.message}</ErrorBox>}
          </div>
        </Panel>

        {active && (
          <Panel
            title={`Blobs (${active.res.blob_count})`}
            actions={<Switch checked={showMask} onCheckedChange={setShowMask} label="Color mask" />}
          >
            <div className="flex flex-col gap-3">
              {active.res.threshold_used != null && (
                <ReadoutStrip items={[{ label: "Threshold", value: String(active.res.threshold_used) }]} />
              )}
              <div className="max-h-72 overflow-auto rounded-control border border-line">
                <Table
                  columns={BLOB_COLUMNS}
                  rows={active.res.blobs}
                  rowKey={(r) => String(r.label)}
                />
              </div>
            </div>
          </Panel>
        )}
      </div>
    </FeaturesShell>
  );
}

export function LaserPage() {
  const { selectedImage, setOverlay, setPreviewUrl, setRoiMode } = useLab();
  const [axis, setAxis] = useState<"cols" | "rows">("cols");
  const [sigma, setSigma] = useState(1.5);
  const [minScore, setMinScore] = useState(15.0);
  const [minWidth, setMinWidth] = useState(1.5);
  const [maxWidth, setMaxWidth] = useState(25.0);
  const [last, setLast] = useState<{ imageId: string; res: LaserResponse } | null>(null);

  useEffect(() => {
    setRoiMode(false);
    setPreviewUrl(null);
    return () => setOverlay([]);
  }, [setRoiMode, setPreviewUrl, setOverlay]);

  const mutation = useMutation({
    mutationFn: () => {
      if (!selectedImage) throw new Error("Open an image first.");
      return getBackend().featuresLaser({
        image_id: selectedImage.id,
        axis,
        sigma,
        min_score: minScore,
        min_width: minWidth,
        max_width: maxWidth,
      });
    },
    onSuccess: (res) => {
      if (!selectedImage) return;
      setLast({ imageId: selectedImage.id, res });
      setOverlay(toMeasurePrimitives(res.overlay));
    },
  });

  const data = selectedImage && last?.imageId === selectedImage.id ? last.res : null;

  return (
    <FeaturesShell>
      <div className="flex flex-col gap-4">
        <Panel
          title="Laser Stripe Extractor"
          actions={data ? <Badge tone="info">{data.elapsed_ms.toFixed(1)} ms</Badge> : null}
        >
          <div className="flex flex-col gap-3">
            <Field label="Scan axis">
              <SegmentedControl
                value={axis}
                onValueChange={(v) => setAxis(v as "cols" | "rows")}
                options={[
                  { value: "cols", label: "Columns (horiz. stripe)" },
                  { value: "rows", label: "Rows (vert. stripe)" },
                ]}
              />
            </Field>
            <div className="grid grid-cols-2 gap-2">
              <Field label="DoG sigma (px)">
                <NumberInput min={0.4} max={10} step={0.1} precision={2} value={sigma} onValueChange={setSigma} />
              </Field>
              <Field label="Min score">
                <NumberInput min={0} max={500} step={1} precision={1} value={minScore} onValueChange={setMinScore} />
              </Field>
              <Field label="Min width (px)">
                <NumberInput min={0.5} max={50} step={0.5} precision={1} value={minWidth} onValueChange={setMinWidth} />
              </Field>
              <Field label="Max width (px)">
                <NumberInput min={1} max={100} step={0.5} precision={1} value={maxWidth} onValueChange={setMaxWidth} />
              </Field>
            </div>

            <Button variant="primary" loading={mutation.isPending} onClick={() => mutation.mutate()}>
              Extract stripe
            </Button>
            {mutation.isError && <ErrorBox>{mutation.error.message}</ErrorBox>}
          </div>
        </Panel>

        {data && (
          <Panel title="Stripe Summary">
            <div className="flex flex-col gap-3">
              <ReadoutStrip
                items={[
                  { label: "Samples", value: String(data.sample_count) },
                  { label: "Coverage", value: `${(data.coverage * 100).toFixed(1)}%` },
                  { label: "Mean width", value: data.mean_width != null ? `${data.mean_width.toFixed(2)} px` : "—" },
                  { label: "Mean score", value: data.mean_score != null ? data.mean_score.toFixed(1) : "—" },
                ]}
              />
              {data.samples.length > 0 && (
                <div className="max-h-64 overflow-auto rounded-control border border-line">
                  <Table
                    columns={LASER_COLUMNS}
                    rows={data.samples.slice(0, 80)}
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
