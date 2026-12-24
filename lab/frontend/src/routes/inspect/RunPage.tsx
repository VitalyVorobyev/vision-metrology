/**
 * Running a recipe over frames, and its results: a table linked to the canvas, a summary of
 * each dimension, and the CSV file.
 */

import {
  Badge,
  Button,
  Checkbox,
  Disclosure,
  Empty,
  ErrorBox,
  Field,
  Kbd,
  Panel,
  ProgressBar,
  ReadoutStrip,
  Select,
  Table,
  type Column,
} from "@vitavision/ui";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Crosshair, Download } from "lucide-react";
import { Fragment, useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";

import { getBackend } from "../../api/backend";
import type { ImageOut } from "../../api/backend";
import { stepThrough } from "../../state/contourInventory";
import {
  completeness,
  countParts,
  fileName,
  frameOverlay,
  objectIds,
  overlayBounds,
  pickRow,
  randomErrorOnly,
  resultRows,
  resultsCsv,
  summarize,
  VERDICT,
  verdictOf,
  WARNING,
  type DimensionSummary,
  type InspectionRun,
  type ResultRow,
} from "../../state/inspection";
import { useInspection } from "../../state/InspectionContext";
import { isTypingTarget } from "../../state/keyboard";
import { useLab } from "../../state/LabContext";
import { atLeast } from "../../state/rotatedBox";
import { InspectShell } from "./InspectShell";

/** Rows drawn at once: a table with every row of a long run would be slow to scroll. */
const MAX_ROWS = 500;
const FRAME_PAD = 0.25;
const MIN_FRAME = 48;

export function RunPage() {
  const { run } = useInspection();
  return (
    <InspectShell>
      <div className="flex flex-col gap-3">
        <RunPanel />
        {run !== null && <Results run={run} />}
      </div>
    </InspectShell>
  );
}

function RunPanel() {
  const backend = getBackend();
  const { images, selectedImage } = useLab();
  const { recipes, stored, unsaved, open, run, start, stop } = useInspection();
  const recipe = stored ?? recipes[0] ?? null;
  const running = run?.state === "running";
  const ready = recipe !== null && recipe.problems.length === 0 && !unsaved && !running;
  const frame = ({ id, filename }: ImageOut) => ({ imageId: id, filename });

  const folder = useMutation({
    mutationFn: async () => {
      const dir = await backend.pickFolder();
      if (dir === null || recipe === null) return;
      const files = await backend.scanDir(dir, false);
      if (files.length === 0) throw new Error(`There are no images in ${dir}.`);
      start(recipe, files.map(({ path, name }) => ({ path, filename: name })));
    },
  });

  return (
    <Panel title="Run">
      <div className="flex flex-col gap-3">
        <Field label="Recipe">
          <Select
            value={recipe?.id ?? ""}
            disabled={unsaved || running}
            onValueChange={(id) => open(recipes.find((r) => r.id === id) ?? null)}
            options={recipes.map((r) => ({ value: r.id, label: `${r.recipe.name} (version ${r.recipe.version})` }))}
            placeholder="Save a recipe first"
          />
        </Field>
        {unsaved && <ErrorBox>The recipe has changes that are not saved. Save them in the Recipe step first.</ErrorBox>}
        {recipe !== null && recipe.problems.length > 0 && (
          <ErrorBox>This recipe cannot be run: {recipe.problems.join("; ")}.</ErrorBox>
        )}
        <div className="flex flex-wrap gap-2">
          <Button
            variant="primary"
            className="flex-1"
            disabled={!ready || images.length === 0}
            onClick={() => recipe && start(recipe, images.map(frame))}
          >
            {images.length === 1 ? "Run the frame" : `Run all ${images.length} frames`}
          </Button>
          {images.length > 1 && (
            <Button
              disabled={!ready || selectedImage === null}
              onClick={() => recipe && selectedImage && start(recipe, [frame(selectedImage)])}
            >
              This frame
            </Button>
          )}
          {backend.canOpenFiles() && (
            <Button disabled={!ready} loading={folder.isPending} onClick={() => folder.mutate()}>
              A folder…
            </Button>
          )}
        </div>
        {running && (
          <div className="flex items-center gap-2">
            <ProgressBar
              className="flex-1"
              fraction={run.frames.length / Math.max(run.total, 1)}
              label={`${run.frames.length}/${run.total} frames`}
            />
            <Button size="sm" onClick={stop}>
              Stop
            </Button>
          </div>
        )}
        {run?.state === "stopped" && (
          <ErrorBox>
            The run stopped after {run.frames.length} of {run.total} frames{run.error === null ? "" : `: ${run.error}`}.
          </ErrorBox>
        )}
        {folder.isError && <ErrorBox>{folder.error.message}</ErrorBox>}
      </div>
    </Panel>
  );
}

const number = (value: number | null | undefined, digits = 3) => (value == null ? "—" : value.toFixed(digits));

function Results({ run }: { run: InspectionRun }) {
  const queryClient = useQueryClient();
  const { images, selectedImage, selectImage, setOverlay, setOverlayPicker, canvas } = useLab();
  const [onlyFaults, setOnlyFaults] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const { recipe, frames } = run;

  const rows = useMemo(() => resultRows(frames), [frames]);
  const wanted = useMemo(
    () => (onlyFaults ? rows.filter((row) => verdictOf(row) !== "pass") : rows),
    [rows, onlyFaults],
  );
  const shown = useMemo(() => wanted.slice(0, MAX_ROWS), [wanted]);
  const order = useMemo(() => shown.map((row) => row.key), [shown]);
  const counts = useMemo(() => countParts(frames), [frames]);
  const summary = useMemo(() => summarize(rows), [rows]);
  const warned = useMemo(() => frames.filter((f) => f.warnings.length > 0), [frames]);
  const active = rows.find((row) => row.key === selected) ?? null;
  const partial = frames.length < run.total;
  const bare = useMemo(() => randomErrorOnly(recipe), [recipe]);

  /* A row counts on the canvas only while its own frame is shown. */
  const frame = frames.find((f) => f.image_id === selectedImage?.id) ?? null;
  const idsOf = useCallback(
    (key: string | null) => {
      const row = rows.find((r) => r.key === key);
      return objectIds(recipe, row !== undefined && row.frame === frame ? row : null);
    },
    [rows, frame, recipe],
  );
  const selectedIds = useMemo(() => idsOf(selected), [idsOf, selected]);
  const hoveredIds = useMemo(() => idsOf(hovered), [idsOf, hovered]);
  const overlay = useMemo(
    () => (frame === null ? [] : frameOverlay(recipe, frame, selectedIds, hoveredIds)),
    [recipe, frame, selectedIds, hoveredIds],
  );
  useEffect(() => setOverlay(overlay), [overlay, setOverlay]);
  useEffect(() => () => setOverlay([]), [setOverlay]);

  const frameRows = useMemo(() => shown.filter((row) => row.frame === frame), [shown, frame]);
  useEffect(() => {
    if (frameRows.length === 0) {
      setOverlayPicker(null);
      return;
    }
    setOverlayPicker({
      pick: (point, tolerance) => pickRow(recipe, frameRows, overlay, point, tolerance),
      hovered,
      onHover: setHovered,
      onSelect: setSelected,
    });
    return () => setOverlayPicker(null);
  }, [recipe, frameRows, overlay, hovered, setOverlayPicker]);

  /** Show a frame: one that the run opened may not be in the list yet. */
  const show = useCallback(
    async (id: string) => {
      if (id === "" || id === selectedImage?.id) return;
      if (!images.some((image) => image.id === id)) await queryClient.invalidateQueries({ queryKey: ["images"] });
      selectImage(id);
    },
    [images, selectedImage, selectImage, queryClient],
  );
  const select = useCallback(
    (key: string | null) => {
      setSelected(key);
      const row = rows.find((r) => r.key === key);
      if (row !== undefined) void show(row.frame.image_id);
    },
    [rows, show],
  );
  const bounds = useMemo(() => overlayBounds(overlay, selectedIds), [overlay, selectedIds]);
  const zoom = () => {
    if (bounds !== null) canvas.current?.frame(atLeast(bounds, MIN_FRAME), FRAME_PAD);
  };

  const onKey = useEffectEvent((event: KeyboardEvent) => {
    if (order.length === 0 || isTypingTarget(event.target) || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      select(stepThrough(order, selected, event.key === "ArrowDown" ? 1 : -1));
    } else if (selected !== null && event.key.toLowerCase() === "f") {
      zoom();
    } else if (selected !== null && event.key === "Escape") {
      setSelected(null);
    } else {
      return;
    }
    event.preventDefault();
  });
  useEffect(() => {
    const listener = (event: KeyboardEvent) => onKey(event);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  // Keep the selection in view as it moves, from the keys or from the image.
  const scrollRef = useRef<HTMLDivElement>(null);
  const position = selected === null ? -1 : order.indexOf(selected);
  useEffect(() => {
    if (position < 0) return;
    scrollRef.current?.querySelectorAll("tbody tr")[position]?.scrollIntoView?.({ block: "nearest" });
  }, [position]);

  const save = useMutation({
    mutationFn: () => {
      const part = partial ? `-${completeness(run).replaceAll(" ", "-")}` : "";
      return getBackend().saveTextFile(fileName(recipe, `-results${part}.csv`), resultsCsv(run));
    },
  });

  const columns: Column<ResultRow>[] = [
    {
      key: "frame",
      header: "Frame",
      cell: (row) => <span className="block max-w-20 truncate" title={row.frame.filename}>{row.frame.filename}</span>,
    },
    ...(recipe.parts_per_frame > 1
      ? [{ key: "part", header: "Part", numeric: true, cell: (row: ResultRow) => row.part.index + 1 }]
      : []),
    { key: "dimension", header: "Dimension", cell: (row) => row.dimension.name },
    // Before the numbers: in a narrow panel, the last columns are out of sight.
    { key: "verdict", header: "Verdict", cell: (row) => <VerdictBadge verdict={verdictOf(row)} /> },
    { key: "value", header: "Value", numeric: true, cell: (row) => number(row.dimension.value) },
    { key: "sigma", header: "σ", numeric: true, cell: (row) => number(row.dimension.sigma) },
    { key: "used", header: "Used", numeric: true, cell: (row) => weakest(row.dimension.fits) },
    { key: "rms", header: "rms", numeric: true, cell: (row) => number(largestRms(row.dimension.fits)) },
  ];
  const summaryColumns: Column<DimensionSummary>[] = [
    { key: "name", header: "Dimension", cell: (d) => d.name },
    { key: "n", header: "n", numeric: true, cell: (d) => (d.n === d.parts ? d.n : `${d.n} of ${d.parts}`) },
    { key: "mean", header: "Mean", numeric: true, cell: (d) => `${number(d.mean)} ${d.mean === null ? "" : d.unit}` },
    { key: "spread", header: "Spread", numeric: true, cell: (d) => number(d.spread) },
    {
      key: "outside",
      header: "Outside",
      numeric: true,
      cell: (d) => (d.outside === null ? "—" : `${number(100 * d.outside, 1)} %`),
    },
  ];

  if (frames.length === 0) return run.state === "running" ? null : <Empty>No frame was inspected.</Empty>;
  return (
    <>
      <Panel
        title={`${recipe.name}, version ${recipe.version}`}
        actions={
          <Button size="sm" icon={<Download />} loading={save.isPending} onClick={() => save.mutate()}>
            CSV
          </Button>
        }
      >
        <div className="flex flex-col gap-3">
          <ReadoutStrip
            items={(["pass", "fail", "uncertain", "not_found", "error"] as const)
              .filter((v) => v === "pass" || v === "fail" || counts[v] > 0)
              .map((v) => ({ label: VERDICT[v].label.toLowerCase(), value: counts[v] }))}
          />
          {save.isError && <ErrorBox>{save.error.message}</ErrorBox>}
          {warned.length > 0 && (
            <Disclosure summary="Frames with a warning" count={warned.length}>
              <ul className="flex max-h-40 flex-col gap-1 overflow-y-auto text-xs text-fg-muted">
                {warned.map((f, i) => (
                  <li key={i}>
                    <Button size="sm" variant="ghost" onClick={() => void show(f.image_id)}>
                      {f.filename}
                    </Button>{" "}
                    {f.warnings.map((w) => WARNING[w]).join(", ")}
                  </li>
                ))}
              </ul>
            </Disclosure>
          )}
          {bare.length > 0 && (
            <p className="text-[11px] text-fg-muted">
              Random error only, without an allowance for light, focus or calibration: {bare.join(", ")}.
            </p>
          )}
          <Checkbox checked={onlyFaults} onCheckedChange={setOnlyFaults} label="Only what did not pass" />
        </div>
        <div ref={scrollRef} className="mt-2 max-h-[40vh] overflow-y-auto border-y border-line">
          <Table
            columns={columns}
            rows={shown}
            rowKey={(row) => row.key}
            caption="Results"
            empty={partial ? `Everything passed in the ${completeness(run)} that ran.` : "Everything passed."}
            isRowActive={(row) => row.key === selected || row.key === hovered}
            onRowHover={(row) => setHovered(row?.key ?? null)}
            onRowClick={(row) => select(row.key)}
          />
        </div>
        {wanted.length > shown.length && (
          <p className="mt-2 text-[11px] text-fg-muted">
            The first {shown.length} of {wanted.length} rows. The CSV file has all of them.
          </p>
        )}
        {active === null ? (
          <p className="mt-2 text-[11px] text-fg-subtle">
            Click a row, or an object on the image. <Kbd>↑</Kbd> <Kbd>↓</Kbd> step, <Kbd>F</Kbd> frames, <Kbd>Esc</Kbd>{" "}
            clears.
          </p>
        ) : (
          <Details row={active} unit={recipe.unit} onZoom={bounds === null ? null : zoom} />
        )}
      </Panel>
      <Panel title="Summary">
        <Table caption="Summary of each dimension" columns={summaryColumns} rows={summary} rowKey={(d) => d.name} />
      </Panel>
    </>
  );
}

type Fits = ResultRow["dimension"]["fits"];

/** The calipers that the least supported fit used. */
function weakest(fits: Fits): string {
  const [fit] = [...fits].sort((a, b) => a.n_used / a.n_calipers - b.n_used / b.n_calipers);
  return fit === undefined ? "—" : `${fit.n_used}/${fit.n_calipers}`;
}

function largestRms(fits: Fits): number | null {
  return fits.length === 0 ? null : Math.max(...fits.map((fit) => fit.rms));
}

function VerdictBadge({ verdict }: { verdict: keyof typeof VERDICT }) {
  return <Badge tone={VERDICT[verdict].tone} className="whitespace-nowrap">{VERDICT[verdict].label}</Badge>;
}

function Details({ row, unit, onZoom }: { row: ResultRow; unit: string; onZoom: (() => void) | null }) {
  const { frame, part, dimension: d } = row;
  const limits = `${d.lower ?? "no lower limit"} to ${d.upper ?? "no upper limit"} ${d.unit}`;
  return (
    <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs [&>dd]:text-fg [&>dt]:text-fg-muted">
      <dt>Part</dt>
      <dd className="flex items-center gap-2">
        {frame.filename}, part {part.index + 1} <VerdictBadge verdict={part.verdict} />
        {onZoom !== null && (
          <Button size="sm" variant="ghost" icon={<Crosshair />} onClick={onZoom} title="Zoom to it (F)" className="ml-auto">
            Frame
          </Button>
        )}
      </dd>
      <dt>{d.name}</dt>
      <dd className="font-mono tabular-nums">
        {d.value == null ? "not measured" : `${number(d.value, 4)} ± ${number(d.sigma, 4)} ${d.unit}`}
      </dd>
      <dt>Limits</dt>
      <dd className="font-mono tabular-nums">
        {limits}, k = {d.k}
      </dd>
      <dt>Allowance</dt>
      <dd className="font-mono tabular-nums">
        {d.allowance === 0 ? "none" : `${d.allowance} ${d.unit}, added in quadrature to σ`}
      </dd>
      {d.fits.map((fit) => (
        <Fragment key={fit.object}>
          <dt>{fit.object}</dt>
          <dd className="font-mono tabular-nums">
            {fit.n_used} of {fit.n_calipers} calipers, rms {number(fit.rms, 4)} {unit}
          </dd>
        </Fragment>
      ))}
      {d.value != null && (
        <>
          <dt>From nominal</dt>
          <dd className="font-mono tabular-nums">
            {d.value >= d.nominal ? "+" : ""}
            {number(d.value - d.nominal, 4)} {d.unit}
          </dd>
        </>
      )}
      {(d.reason ?? part.reason) != null && (
        <>
          <dt>Reason</dt>
          <dd>{d.reason ?? part.reason}</dd>
        </>
      )}
    </dl>
  );
}
