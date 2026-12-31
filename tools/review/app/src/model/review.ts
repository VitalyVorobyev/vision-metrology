/** The page's own decisions, without a screen: which run, which case next, which result is nearest. */

import type { Feedback, ResultLayer, ReviewCase, Run, Settings, SettingValue } from "./api";

/** The wanted run if it holds the case; else the newest run that does and is not `not`. Runs made
 * by "Run again" are taken only when wanted, or when there is nothing else. */
export function pickRun(runs: readonly Run[], caseId: string, wanted: string | null, not: string | null = null): string | null {
  const able = runs.filter((r) => r.cases.includes(caseId) && r.name !== not);
  const found = able.find((r) => r.name === wanted) ?? able.find((r) => !r.name.startsWith("try-")) ?? able[0];
  return found?.name ?? null;
}

/** The next case without a verdict, after `from` and then from the start; null when all have one. */
export function nextUnreviewed(cases: readonly ReviewCase[], feedback: Feedback, from: string): string | null {
  const at = cases.findIndex((c) => c.id === from);
  const order = [...cases.slice(at + 1), ...cases.slice(0, Math.max(at, 0))];
  return order.find((c) => !feedback[c.id]?.verdict)?.id ?? null;
}

/** The cases one operator after another, in the operators' order. */
export function byOperator(cases: readonly ReviewCase[], operators: readonly { id: string }[]): ReviewCase[] {
  return operators.flatMap((o) => cases.filter((c) => c.operator === o.id));
}

function distanceTo(points: readonly number[], x: number, y: number): number {
  let best = Math.hypot((points[0] ?? Infinity) - x, (points[1] ?? Infinity) - y);
  for (let i = 2; i + 1 < points.length; i += 2) {
    const [ax, ay, bx, by] = [points[i - 2]!, points[i - 1]!, points[i]!, points[i + 1]!];
    const [dx, dy] = [bx - ax, by - ay];
    const length = dx * dx + dy * dy;
    const t = length === 0 ? 0 : Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / length));
    best = Math.min(best, Math.hypot(ax + t * dx - x, ay + t * dy - y));
  }
  return best;
}

/** The nearest item of the layers on show. "structure" layers are what the operator was given. */
export function nearest(layers: readonly ResultLayer[], x: number, y: number): { id: string; distance: number } | null {
  let best: { id: string; distance: number } | null = null;
  for (const layer of layers) {
    if (layer.colour === "structure") continue;
    layer.items.forEach((points, i) => {
      const distance = distanceTo(points, x, y);
      if (best === null || distance < best.distance) best = { id: `${layer.id}:${i}`, distance };
    });
  }
  const found = best as { id: string; distance: number } | null;
  return found && { ...found, distance: Math.round(found.distance * 100) / 100 };
}

/** The facts of the item `<layer>:<index>`, ready to read. */
export function factsOf(layers: readonly ResultLayer[], id: string): { label: string; facts: [string, string][] } | null {
  const at = id.lastIndexOf(":");
  const layer = layers.find((l) => l.id === id.slice(0, at));
  const index = Number(id.slice(at + 1));
  if (!layer || !(index < layer.items.length)) return null;
  return { label: layer.label, facts: Object.entries(layer.facts).map(([name, values]) => [name, showValue(values[index] ?? null)]) };
}

export const showValue = (v: SettingValue): string => (v === null ? "none" : v === true ? "yes" : v === false ? "no" : String(v));
/** A setting as the text of its field; an empty field is "none". */
export const fieldText = (v: SettingValue): string => (v === null ? "" : String(v));

/** The settings that the typed fields change, or what is wrong with them. The type of a setting is
 * that of its default; a default of none also takes a number. */
export function changedSettings(
  used: Settings,
  defaults: Settings,
  typed: Record<string, string>,
): { changed: Settings; errors: Record<string, string> } {
  const changed: Settings = {};
  const errors: Record<string, string> = {};
  for (const [name, raw] of Object.entries(typed)) {
    const [text, standard] = [raw.trim(), defaults[name] ?? null];
    let value: SettingValue = text;
    if (typeof standard === "boolean") {
      if (text !== "true" && text !== "false") errors[name] = "true or false";
      value = text === "true";
    } else if (typeof standard !== "string") {
      value = text === "" ? null : Number(text);
      if (value === null ? standard !== null : !Number.isFinite(value)) errors[name] = "a number";
    }
    if (!(name in errors) && value !== (used[name] ?? null)) changed[name] = value;
  }
  return { changed, errors };
}
