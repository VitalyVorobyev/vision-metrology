import { LineChart } from "@vitavision/charts";
import {
  Badge,
  Button,
  cn,
  ErrorBox,
  Field,
  NumberInput,
  Panel,
  Section,
  Select,
  Switch,
} from "@vitavision/ui";
import type { Series } from "@vitavision/charts";
import { useMutation } from "@tanstack/react-query";
import { useState } from "react";

import { getBackend } from "../api/backend";
import { Thumb } from "../components/Thumb";
import type {
  DisplacementResponse,
  ImageOut,
  MaskedTranslationResponse,
  Roi,
} from "../api/backend";

/** Cumulative trajectory as two `LineChart` series (frame index on x, px on y) —
 * pure so the mapping is covered without rendering the chart. */
export function trajectorySeries(
  resp: Pick<DisplacementResponse | MaskedTranslationResponse, "cumulative_x" | "cumulative_y">,
): Series[] {
  return [
    {
      name: "cumulative dx",
      points: resp.cumulative_x.map((v, i) => ({ x: i, y: v })),
    },
    {
      name: "cumulative dy",
      points: resp.cumulative_y.map((v, i) => ({ x: i, y: v })),
    },
  ];
}

/** Toggle `id` in an ordered sequence: append if absent, drop if present. This
 * is the whole multi-select — click images in the rail below in the order you
 * want them tracked; click again to remove one. */
export function toggleSequence(sequence: string[], id: string): string[] {
  return sequence.includes(id) ? sequence.filter((existing) => existing !== id) : [...sequence, id];
}

const REFINE_OPTIONS = [
  { value: "lucas_kanade", label: "Lucas-Kanade" },
  { value: "none", label: "quadratic only" },
];

const MODE_OPTIONS = [
  { value: "window", label: "Window ZNCC + LK" },
  { value: "masked", label: "Masked Translation (TranslationEstimator)" },
];

/** Inter-frame displacement over an ordered sequence of frames
 * (`POST /api/displacement` or `POST /api/displacement/masked`): drag a window or
 * optional exclusion mask on the canvas, pick the frame sequence, and run. */
export function MotionTab({
  images,
  windowRoi,
}: {
  images: ImageOut[];
  windowRoi: Roi | null;
}) {
  const [mode, setMode] = useState<"window" | "masked">("window");
  const [sequence, setSequence] = useState<string[]>([]);
  const [searchX, setSearchX] = useState(12);
  const [searchY, setSearchY] = useState(12);
  const [refine, setRefine] = useState<"none" | "lucas_kanade">("lucas_kanade");
  const [lkIters, setLkIters] = useState(3);
  const [minScore, setMinScore] = useState(0.5);
  const [searchRadius, setSearchRadius] = useState(16);
  const [minSupport, setMinSupport] = useState(200);
  const [minMargin, setMinMargin] = useState(0.02);
  const [regionCheck, setRegionCheck] = useState(true);

  const hasValidRoi = windowRoi !== null && windowRoi[2] > 0 && windowRoi[3] > 0;

  const mutation = useMutation({
    mutationFn: () =>
      getBackend().displacement({
        image_ids: sequence,
        window: windowRoi as Roi,
        search_x: searchX,
        search_y: searchY,
        refine,
        lk_iters: lkIters,
        min_score: minScore,
      }),
  });

  const maskedMutation = useMutation({
    mutationFn: () =>
      getBackend().displacementMasked({
        image_ids: sequence,
        search_radius: searchRadius,
        min_support: minSupport,
        min_score: minScore,
        min_margin: minMargin,
        exclude_roi: hasValidRoi ? windowRoi : null,
        region_check: regionCheck,
      }),
  });

  const canRun = mode === "masked" ? sequence.length >= 2 : sequence.length >= 2 && hasValidRoi;
  const activePending = mode === "masked" ? maskedMutation.isPending : mutation.isPending;
  const activeError = mode === "masked" ? maskedMutation.error : mutation.error;
  const isError = mode === "masked" ? maskedMutation.isError : mutation.isError;

  return (
    <div className="flex flex-col gap-4">
      <Panel title="Motion">
        <div className="flex flex-col gap-4">
          <Field label="Estimator mode">
            <Select
              value={mode}
              onValueChange={(v) => setMode(v as "window" | "masked")}
              options={MODE_OPTIONS}
            />
          </Field>

          <Section
            step={1}
            title={mode === "masked" ? "Optional exclusion mask" : "Drag a box on the image"}
            hint={
              mode === "masked"
                ? "Optionally draw a box over a moving object to exclude it; leave clear for full-frame."
                : "Window to track, in the currently shown frame."
            }
          >
            <p className="text-xs text-fg-muted">
              {windowRoi
                ? `${mode === "masked" ? "exclude" : "window"}: x=${windowRoi[0].toFixed(1)} y=${windowRoi[1].toFixed(1)} w=${windowRoi[2].toFixed(1)} h=${windowRoi[3].toFixed(1)}`
                : mode === "masked"
                  ? "No exclusion mask (using all pixels)."
                  : "No window drawn yet."}
            </p>
          </Section>

          <Section step={2} title="Pick an ordered frame sequence" hint="Click images below, in the order to track.">
            <div className="flex flex-wrap gap-2">
              {images.map((img) => {
                const order = sequence.indexOf(img.id);
                const selected = order >= 0;
                return (
                  <button
                    key={img.id}
                    type="button"
                    onClick={() => setSequence((prev) => toggleSequence(prev, img.id))}
                    className={cn(
                      "relative flex h-12 w-12 items-center justify-center rounded border",
                      selected ? "border-signal bg-signal/10" : "border-line hover:border-line-strong",
                    )}
                  >
                    <Thumb
                      imageId={img.id}
                      alt={img.filename}
                      className="h-full w-full rounded object-contain"
                    />
                    {selected && (
                      <Badge tone="neutral" className="absolute -right-1.5 -top-1.5">
                        {order + 1}
                      </Badge>
                    )}
                  </button>
                );
              })}
            </div>
            {sequence.length > 0 && (
              <Button size="sm" variant="ghost" onClick={() => setSequence([])}>
                Clear sequence ({sequence.length})
              </Button>
            )}
          </Section>

          <Section step={3} title="Config">
            {mode === "window" ? (
              <div className="grid grid-cols-2 gap-3">
                <Field label="Search x">
                  <NumberInput unit="px" min={1} value={searchX} onValueChange={setSearchX} />
                </Field>
                <Field label="Search y">
                  <NumberInput unit="px" min={1} value={searchY} onValueChange={setSearchY} />
                </Field>
                <Field label="Refine">
                  <Select
                    value={refine}
                    onValueChange={(v) => setRefine(v as "none" | "lucas_kanade")}
                    options={REFINE_OPTIONS}
                  />
                </Field>
                <Field label="LK iterations">
                  <NumberInput
                    min={1}
                    max={20}
                    value={lkIters}
                    onValueChange={setLkIters}
                    disabled={refine === "none"}
                  />
                </Field>
                <Field label="Min score" annotation="-1..1">
                  <NumberInput min={-1} max={1} step={0.05} value={minScore} onValueChange={setMinScore} />
                </Field>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3">
                <Field label="Search radius">
                  <NumberInput unit="px" min={1} max={128} value={searchRadius} onValueChange={setSearchRadius} />
                </Field>
                <Field label="Min support">
                  <NumberInput unit="px" min={16} step={50} value={minSupport} onValueChange={setMinSupport} />
                </Field>
                <Field label="Min score" annotation="-1..1">
                  <NumberInput min={-1} max={1} step={0.05} value={minScore} onValueChange={setMinScore} />
                </Field>
                <Field label="Min margin">
                  <NumberInput min={0} max={1} step={0.01} precision={3} value={minMargin} onValueChange={setMinMargin} />
                </Field>
                <div className="col-span-2">
                  <Switch label="Regional χ² consistency check" checked={regionCheck} onCheckedChange={setRegionCheck} />
                </div>
              </div>
            )}
          </Section>

          <Button
            variant="primary"
            disabled={!canRun}
            loading={activePending}
            onClick={() => (mode === "masked" ? maskedMutation.mutate() : mutation.mutate())}
          >
            Run
          </Button>
          {isError && activeError && <ErrorBox>{activeError.message}</ErrorBox>}
        </div>
      </Panel>

      {mode === "window" && mutation.data && (
        <Panel title="Trajectory">
          <LineChart
            series={trajectorySeries(mutation.data)}
            label="Cumulative displacement"
            xLabel="frame index"
            yLabel="px"
          />
          <ul className="mt-3 flex flex-col gap-1">
            {mutation.data.pairs.map((p, i) => (
              <li
                key={`${p.from_image_id}-${p.to_image_id}`}
                className="flex items-center justify-between gap-2 font-mono text-[11px] text-fg-subtle"
              >
                <span className="flex items-center gap-1.5">
                  <Badge tone={p.status === "accepted" ? "normal" : "defect"}>{p.status}</Badge>
                  <span>
                    {i}: {p.from_image_id} to {p.to_image_id}
                  </span>
                </span>
                <span>
                  {p.dx != null && p.dy != null ? `dx=${p.dx.toFixed(3)} dy=${p.dy.toFixed(3)}` : "no shift"}
                  {p.score != null ? ` score=${p.score.toFixed(3)}` : ""}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      )}

      {mode === "masked" && maskedMutation.data && (
        <Panel
          title="Masked Registration Trajectory"
          actions={<Badge tone="info">{maskedMutation.data.elapsed_ms.toFixed(1)} ms</Badge>}
        >
          <LineChart
            series={trajectorySeries(maskedMutation.data)}
            label="Cumulative displacement"
            xLabel="frame index"
            yLabel="px"
          />
          <ul className="mt-3 flex flex-col gap-1.5">
            {maskedMutation.data.pairs.map((p, i) => (
              <li
                key={`${p.from_image_id}-${p.to_image_id}`}
                className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-fg-subtle"
              >
                <span className="flex items-center gap-1.5">
                  <Badge tone={p.status === "accepted" ? "normal" : "defect"}>{p.status}</Badge>
                  <span>
                    {i}: {p.from_image_id} → {p.to_image_id}
                  </span>
                </span>
                <span>
                  {p.dx != null && p.dy != null ? `dx=${p.dx.toFixed(3)} dy=${p.dy.toFixed(3)}` : "no shift"}
                  {p.score != null ? ` z=${p.score.toFixed(3)}` : ""}
                  {p.region_chi2 != null ? ` χ²=${p.region_chi2.toFixed(2)}` : ""}
                </span>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  );
}
