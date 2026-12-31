/** The panels beside the picture: remarks, what is drawn, and the settings of the run. */

import { Badge, Button, Callout, Field, Input, Panel, Textarea, ToggleChip } from "@vitavision/ui";
import { useState } from "react";

import type { CaseFeedback, Remark, Result, ResultLayer, ReviewCase, Settings } from "../model/api";
import { colourOf } from "../model/colours";
import { CATEGORY_KEYS } from "../model/keymap";
import { changedSettings, factsOf, fieldText, showValue } from "../model/review";

export interface RemarksPanelProps {
  said: CaseFeedback;
  selected: Remark | null;
  categories: readonly string[];
  result: Result | null;
  onSelect: (id: string | null) => void;
  onEdit: (id: string, patch: { category?: string | null; comment?: string }) => void;
  onDelete: (id: string) => void;
  onComment: (text: string) => void;
}

export function RemarksPanel({ said, selected, categories, result, onSelect, onEdit, onDelete, onComment }: RemarksPanelProps) {
  const near = selected?.nearest && result && factsOf(result.layers, selected.nearest.id);
  return (
    <Panel title="Remarks">
      <div className="grid gap-2.5">
        {said.remarks.length === 0 && <p className="text-xs text-fg-muted">Click a place in the picture, or drag a box around it.</p>}
        <ul className="grid gap-1">
          {said.remarks.map((r) => (
            <li key={r.id}>
              <button
                type="button"
                aria-current={r === selected}
                onClick={() => onSelect(r === selected ? null : r.id)}
                className="w-full rounded-control px-2 py-1 text-left text-xs text-fg hover:bg-raised aria-[current=true]:bg-raised"
              >
                <b className="font-medium">{r.category ?? "pick a category"}</b>{" "}
                <span className="font-mono text-fg-muted">
                  {r.kind} {r.x.toFixed(1)}, {r.y.toFixed(1)}
                </span>
                {r.comment && <span className="block">{r.comment}</span>}
              </button>
            </li>
          ))}
        </ul>
        {selected && (
          <div className="grid gap-2.5 border-t border-line pt-2.5">
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Category">
              {categories.map((name) => (
                <ToggleChip
                  key={name}
                  size="sm"
                  checked={selected.category === name}
                  onCheckedChange={(on) => onEdit(selected.id, { category: on ? name : null })}
                >
                  {name}
                  {CATEGORY_KEYS[name] && <kbd className="ml-1.5 font-mono text-fg-muted">{CATEGORY_KEYS[name].toUpperCase()}</kbd>}
                </ToggleChip>
              ))}
            </div>
            <Field label="Comment (optional)">
              <Input id="remark-comment" value={selected.comment} onChange={(e) => onEdit(selected.id, { comment: e.target.value })} />
            </Field>
            <p className="text-xs text-fg-muted">
              {selected.nearest ? `Nearest result: ${near?.label ?? selected.nearest.id}, ${selected.nearest.distance} px away. ` : ""}
              Made on run {selected.run}.
            </p>
            <Button size="sm" variant="secondary" onClick={() => onDelete(selected.id)}>
              Delete this remark
            </Button>
          </div>
        )}
        <Field label="Comment on the whole case (optional)">
          <Textarea id="case-comment" minRows={2} maxRows={8} value={said.comment} onValueChange={onComment} />
        </Field>
      </div>
    </Panel>
  );
}

export interface LayersPanelProps {
  layers: readonly ResultLayer[];
  shown: (layer: ResultLayer) => boolean;
  onToggle: (layer: ResultLayer) => void;
}

/** The legend, which also turns layers on and off. */
export function LayersPanel({ layers, shown, onToggle }: LayersPanelProps) {
  return (
    <Panel title="What is drawn">
      <ul className="grid gap-1.5">
        {layers.map((layer) => (
          <li key={layer.id}>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-fg">
              <input type="checkbox" checked={shown(layer)} onChange={() => onToggle(layer)} className="accent-signal" />
              <span className="flex w-7 shrink-0 justify-center gap-0.5 rounded-sm bg-black p-1" aria-hidden>
                {(layer.colour === "cycle" ? [0, 1, 2] : [0]).map((i) => (
                  <span
                    key={i}
                    className={layer.shape === "points" ? "size-1.5 rounded-full" : "h-0.5 flex-1 self-center"}
                    style={{ background: colourOf(layer.colour, i) }}
                  />
                ))}
              </span>
              <span className="flex-1">{layer.label}</span>
              <span className="font-mono text-fg-muted">{layer.items.length}</span>
            </label>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

export interface SettingsPanelProps {
  /** Of the run on show. */
  used: Settings;
  defaults: Settings;
  onRun: (changed: Settings) => Promise<void>;
}

/** Mount it with a key of case and run, so that the fields start from that run. */
export function SettingsPanel({ used, defaults, onRun }: SettingsPanelProps) {
  const [typed, setTyped] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const { changed, errors } = changedSettings(used, defaults, typed);
  const count = Object.keys(changed).length;
  const start = async () => {
    setBusy(true);
    await onRun({ ...used, ...changed });
    setBusy(false);
  };
  return (
    <Panel title="Settings of this run">
      <form
        className="grid gap-2.5"
        onSubmit={(e) => {
          e.preventDefault();
          if (count > 0 && Object.keys(errors).length === 0) void start();
        }}
      >
        <div className="grid grid-cols-[1fr_6.5rem] items-center gap-x-2 gap-y-1 text-xs">
          {Object.entries(defaults).map(([name, standard]) => (
            <label key={name} className="contents">
              <span className={name in changed ? "font-semibold text-fg" : "text-fg-muted"} title={`Default: ${showValue(standard)}`}>
                {name}
                {errors[name] && <span className="ml-1 text-defect">{errors[name]}</span>}
              </span>
              <Input
                className="font-mono"
                placeholder="none"
                value={typed[name] ?? fieldText(used[name] ?? null)}
                onChange={(e) => setTyped((t) => ({ ...t, [name]: e.target.value }))}
              />
            </label>
          ))}
        </div>
        <Button size="sm" type="submit" loading={busy} disabled={busy || count === 0 || Object.keys(errors).length > 0}>
          {count === 0 ? "Change a setting to run again" : `Run again with ${count} changed`}
        </Button>
      </form>
    </Panel>
  );
}

export function AboutPanel({ reviewed, result }: { reviewed: ReviewCase; result: Result | null }) {
  return (
    <Panel title="About this case">
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs [&_dd]:break-words [&_dt]:text-fg-muted">
        <dt>case</dt>
        <dd className="font-mono">{reviewed.id}</dd>
        <dt>library</dt>
        <dd>{result ? `${result.library.version}${result.library.commit ? `, commit ${result.library.commit}` : ""}` : "none"}</dd>
        <dt>image</dt>
        <dd>
          {reviewed.licence}, {reviewed.source}
        </dd>
      </dl>
    </Panel>
  );
}

export function Summary({ result, name }: { result: Result | null; name: string | null }) {
  if (name === null) return <Callout tone="warning">This case has no run yet. Start tools/review/run.py.</Callout>;
  if (!result) return null;
  if (result.error)
    return (
      <Callout tone="error">
        Run {name} failed: {result.error}
      </Callout>
    );
  return (
    <span className="flex flex-wrap items-center gap-1.5 text-xs text-fg-muted">
      <Badge tone="neutral">{name}</Badge>
      {Object.entries(result.summary)
        .map(([k, v]) => `${k}: ${showValue(v)}`)
        .join(" · ")}
      {result.ms !== undefined && ` · ${result.ms} ms`}
    </span>
  );
}
