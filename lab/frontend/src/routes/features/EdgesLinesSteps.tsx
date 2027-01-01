/**
 * Features workspace steps: Subpixel Edges + Contour Graph + Primitives, and LSD Line Segments.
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
  Section,
  SegmentedControl,
  Select,
  Switch,
  Table,
} from "@vitavision/ui";
import type { Column } from "@vitavision/ui";
import { useEffect, useState } from "react";

import { getBackend } from "../../api/backend";
import type {
  EdgesResponse,
  FeaturePrimitiveOut,
  LineSegmentOut,
  LsdResponse,
} from "../../api/backend";
import { toMeasurePrimitives } from "../../overlay/toMeasurePrimitive";
import { useLab } from "../../state/LabContext";
import { FeaturesShell } from "../FeaturesPage";

const PRIMITIVE_COLUMNS: Column<FeaturePrimitiveOut>[] = [
  { key: "kind", header: "Kind", cell: (r) => <Badge tone={r.kind === "arc" ? "warning" : "normal"}>{r.kind}</Badge> },
  { key: "len", header: "Len", numeric: true, cell: (r) => r.length.toFixed(1) },
  { key: "rad", header: "Radius", numeric: true, cell: (r) => (r.radius != null ? r.radius.toFixed(1) : "—") },
  { key: "rms", header: "RMS", numeric: true, cell: (r) => r.rms.toFixed(3) },
  { key: "pts", header: "Pts", numeric: true, cell: (r) => String(r.n_points) },
];

const LSD_COLUMNS: Column<LineSegmentOut>[] = [
  { key: "len", header: "Length", numeric: true, cell: (r) => r.length.toFixed(1) },
  { key: "ang", header: "Angle°", numeric: true, cell: (r) => r.angle_deg.toFixed(1) },
  { key: "w", header: "Width", numeric: true, cell: (r) => r.width.toFixed(2) },
  { key: "nfa", header: "log₁₀NFA", numeric: true, cell: (r) => r.nfa.toFixed(1) },
];

export function EdgesPage() {
  const { selectedImage, setOverlay, setPreviewUrl, setRoiMode } = useLab();
  const [smoothKind, setSmoothKind] = useState<"none" | "binomial3">("binomial3");
  const [subpix, setSubpix] = useState<"none" | "parabolic_along_normal">("parabolic_along_normal");
  const [buildContours, setBuildContours] = useState(true);
  const [connectivity, setConnectivity] = useState<4 | 8>(8);
  const [minCompSize, setMinCompSize] = useState(8);
  const [segmentPrimitives, setSegmentPrimitives] = useState(true);
  const [maxDev, setMaxDev] = useState(1.0);
  const [last, setLast] = useState<{ imageId: string; res: EdgesResponse } | null>(null);

  useEffect(() => {
    setRoiMode(false);
    setPreviewUrl(null);
    return () => setOverlay([]);
  }, [setRoiMode, setPreviewUrl, setOverlay]);

  const mutation = useMutation({
    mutationFn: () => {
      if (!selectedImage) throw new Error("Open an image first.");
      return getBackend().featuresEdges({
        image_id: selectedImage.id,
        smooth_kind: smoothKind,
        subpix,
        build_contours: buildContours,
        connectivity,
        min_component_size: minCompSize,
        segment_primitives: segmentPrimitives,
        max_line_dev: maxDev,
        max_arc_dev: maxDev,
        min_segment_points: 8,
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
          title="Edges & Contour Primitives"
          actions={data ? <Badge tone="info">{data.elapsed_ms.toFixed(1)} ms</Badge> : null}
        >
          <div className="flex flex-col gap-3">
            <Field label="Pre-smoothing">
              <SegmentedControl
                value={smoothKind}
                onValueChange={(v) => setSmoothKind(v as "none" | "binomial3")}
                options={[
                  { value: "binomial3", label: "Binomial 1-2-1" },
                  { value: "none", label: "None" },
                ]}
              />
            </Field>
            <Field label="Subpixel refinement">
              <SegmentedControl
                value={subpix}
                onValueChange={(v) => setSubpix(v as "none" | "parabolic_along_normal")}
                options={[
                  { value: "parabolic_along_normal", label: "Parabolic" },
                  { value: "none", label: "Pixel grid" },
                ]}
              />
            </Field>

            <Section step={1} title="Topology & Primitives">
              <div className="flex flex-col gap-2.5">
                <Switch
                  checked={buildContours}
                  onCheckedChange={setBuildContours}
                  label="Build junction-aware contour graph"
                />
                {buildContours && (
                  <>
                    <div className="grid grid-cols-2 gap-2">
                      <Field label="Connectivity">
                        <SegmentedControl
                          value={String(connectivity)}
                          onValueChange={(v) => setConnectivity(v === "4" ? 4 : 8)}
                          options={[
                            { value: "8", label: "8-conn" },
                            { value: "4", label: "4-conn" },
                          ]}
                        />
                      </Field>
                      <Field label="Min chain px">
                        <NumberInput min={1} max={500} step={1} precision={0} value={minCompSize} onValueChange={setMinCompSize} />
                      </Field>
                    </div>
                    <Switch
                      checked={segmentPrimitives}
                      onCheckedChange={setSegmentPrimitives}
                      label="Segment into lines & circular arcs"
                    />
                    {segmentPrimitives && (
                      <Field label="Max deviation (px)">
                        <NumberInput min={0.1} max={10} step={0.1} precision={2} value={maxDev} onValueChange={setMaxDev} />
                      </Field>
                    )}
                  </>
                )}
              </div>
            </Section>

            <Button variant="primary" loading={mutation.isPending} onClick={() => mutation.mutate()}>
              Extract edges
            </Button>
            {mutation.isError && <ErrorBox>{mutation.error.message}</ErrorBox>}
          </div>
        </Panel>

        {data && (
          <Panel title="Summary">
            <div className="flex flex-col gap-3">
              <ReadoutStrip
                items={[
                  { label: "Edgels", value: String(data.edgel_count) },
                  { label: "Contours", value: String(data.contour_count) },
                  { label: "Junctions", value: String(data.junction_count) },
                  { label: "Lines", value: String(data.line_count) },
                  { label: "Arcs", value: String(data.arc_count) },
                  { label: "Unexplained", value: String(data.unexplained_count) },
                ]}
              />
              {data.primitives.length > 0 && (
                <div className="max-h-72 overflow-auto rounded-control border border-line">
                  <Table
                    columns={PRIMITIVE_COLUMNS}
                    rows={data.primitives}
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

export function LinesPage() {
  const { selectedImage, setOverlay, setPreviewUrl, setRoiMode } = useLab();
  const [downscale, setDownscale] = useState(0);
  const [preSmooth, setPreSmooth] = useState<"none" | "binomial121" | "binomial5" | "binomial7">("none");
  const [angTh, setAngTh] = useState(22.5);
  const [densityTh, setDensityTh] = useState(0.7);
  const [minLength, setMinLength] = useState(10);
  const [last, setLast] = useState<{ imageId: string; res: LsdResponse } | null>(null);

  useEffect(() => {
    setRoiMode(false);
    setPreviewUrl(null);
    return () => setOverlay([]);
  }, [setRoiMode, setPreviewUrl, setOverlay]);

  const mutation = useMutation({
    mutationFn: () => {
      if (!selectedImage) throw new Error("Open an image first.");
      return getBackend().featuresLsd({
        image_id: selectedImage.id,
        downscale_levels: downscale,
        pre_smooth: preSmooth,
        angle_tolerance_deg: angTh,
        density_th: densityTh,
        min_length: minLength,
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
          title="LSD Line Segments"
          actions={data ? <Badge tone="info">{data.elapsed_ms.toFixed(1)} ms</Badge> : null}
        >
          <div className="flex flex-col gap-3">
            <div className="grid grid-cols-2 gap-2">
              <Field label="Downscale levels">
                <NumberInput min={0} max={4} step={1} precision={0} value={downscale} onValueChange={setDownscale} />
              </Field>
              <Field label="Min length (px)">
                <NumberInput min={1} max={1000} step={1} precision={0} value={minLength} onValueChange={setMinLength} />
              </Field>
            </div>
            <Field label="Pyramid pre-smooth">
              <Select
                value={preSmooth}
                onValueChange={(v) => setPreSmooth(v as typeof preSmooth)}
                options={[
                  { value: "none", label: "None" },
                  { value: "binomial121", label: "Binomial 1-2-1" },
                  { value: "binomial5", label: "Binomial 5-tap" },
                  { value: "binomial7", label: "Binomial 7-tap" },
                ]}
              />
            </Field>
            <div className="grid grid-cols-2 gap-2">
              <Field label="Angle tolerance (°)">
                <NumberInput min={1} max={90} step={1} precision={1} value={angTh} onValueChange={setAngTh} />
              </Field>
              <Field label="Min density">
                <NumberInput min={0.1} max={1.0} step={0.05} precision={2} value={densityTh} onValueChange={setDensityTh} />
              </Field>
            </div>

            <Button variant="primary" loading={mutation.isPending} onClick={() => mutation.mutate()}>
              Detect segments
            </Button>
            {mutation.isError && <ErrorBox>{mutation.error.message}</ErrorBox>}
          </div>
        </Panel>

        {data && (
          <Panel
            title="Detected Segments"
            actions={<Badge tone="neutral">{data.segment_count}</Badge>}
          >
            <div className="max-h-80 overflow-auto rounded-control border border-line">
              <Table
                columns={LSD_COLUMNS}
                rows={data.segments}
                rowKey={(_r, idx) => String(idx)}
              />
            </div>
          </Panel>
        )}
      </div>
    </FeaturesShell>
  );
}
