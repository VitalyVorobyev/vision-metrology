import { beforeEach, describe, expect, it, vi } from "vitest";

import px from "../../../contract/fixtures/recipe_px.json";
import allowance from "../../../contract/fixtures/recipe_allowance.json";
import crowd from "../../../contract/fixtures/recipe_crowd.json";
import missing from "../../../contract/fixtures/recipe_missing.json";
import type { ImageOut, InspectedFrameOut, LabBackend, Recipe, RecipeOut, RecipeRunResponse } from "../api/backend";
import {
  completeness,
  countParts,
  CSV_HEADER,
  fileName,
  frameOverlay,
  objectIds,
  overlayBounds,
  pickRow,
  randomErrorOnly,
  resultRows,
  resultsCsv,
  runInspection,
  summarize,
  verdictOf,
} from "./inspection";

const NONE = new Set<string>();
/** The recipe of a request as the lab stores it, with the defaults filled in. */
const recipeOf = (fixture: { request: { recipe: unknown } }) => {
  const sent = fixture.request.recipe as Recipe;
  const dimensions = sent.dimensions.map((d) => ({ ...{ k: 2, allowance: 0 }, ...d }));
  return { ...{ format: "vm-lab-recipe", format_version: 1, version: 3, parts_per_frame: 1 }, ...sent, dimensions } as Recipe;
};
const RECIPE = recipeOf(px);
const FRAMES: InspectedFrameOut[] = (px.response as unknown as RecipeRunResponse).frames;
const GAPS: InspectedFrameOut[] = (missing.response as unknown as RecipeRunResponse).frames;
const CROWD: InspectedFrameOut[] = (crowd.response as unknown as RecipeRunResponse).frames;

/** Every field of a CSV text, as a reader of RFC 4180 sees them. */
function parse(text: string): string[][] {
  const lines: string[][] = [[]];
  let field = "";
  for (let i = 0, quoted = false; i < text.length; i += 1) {
    const c = text[i]!;
    if (quoted) {
      if (c !== '"') field += c;
      else if (text[i + 1] === '"') field += text[++i]!;
      else quoted = false;
    } else if (c === '"') quoted = true;
    else if (c === "," || (c === "\r" && text[i + 1] === "\n")) {
      lines.at(-1)!.push(field);
      field = "";
      if (c === "\r") {
        i += 1;
        lines.push([]);
      }
    } else field += c;
  }
  return lines.slice(0, -1);
}

function table(recipe: Recipe, frames: InspectedFrameOut[], total = frames.length): Record<string, string>[] {
  const [header, ...lines] = parse(resultsCsv({ recipe, frames, total }));
  expect(header).toEqual([...CSV_HEADER]);
  return lines.map((line) => {
    expect(line).toHaveLength(CSV_HEADER.length);
    return Object.fromEntries(line.map((field, i): [string, string] => [CSV_HEADER[i]!, field]));
  });
}

describe("the CSV file", () => {
  it("has the header that lab/README.md documents", () => {
    expect(CSV_HEADER.join(",")).toBe(
      "recipe,recipe_version,run,frame,frame_id,part,part_verdict,x_px,y_px,angle_deg,scale,score," +
        "dimension,kind,unit,nominal,lower,upper,k,allowance,value,sigma,deviation," +
        "a_used,a_calipers,a_rms,b_used,b_calipers,b_rms,verdict,reason,warnings",
    );
  });

  it("has one line per part and dimension, with the values unrounded", () => {
    const lines = table(RECIPE, FRAMES);
    const parts = FRAMES.flatMap((frame) => frame.parts);
    expect(lines).toHaveLength(parts.length * RECIPE.dimensions.length);
    const first = parts[0]!.dimensions[0]!;
    expect(lines[0]).toMatchObject({ recipe: RECIPE.name, recipe_version: "3", part: "1", unit: first.unit });
    expect(Number(lines[0]!["value"])).toBe(first.value);
    expect(Number(lines[0]!["deviation"])).toBe(first.value! - first.nominal);
    expect(Number(lines[0]!["angle_deg"])).toBeCloseTo((parts[0]!.pose!.angle * 180) / Math.PI);
  });

  it("says in every line how much of a stopped run there is", () => {
    expect(new Set(table(RECIPE, FRAMES).map((line) => line["run"]))).toEqual(new Set(["complete"]));
    expect(new Set(table(RECIPE, FRAMES, 40).map((line) => line["run"]))).toEqual(new Set(["2 of 40 frames"]));
    expect(completeness({ frames: FRAMES, total: 2 })).toBe("complete");
  });

  it("says what the fits of a dimension used", () => {
    const [bore, distance] = table(RECIPE, FRAMES);
    const [a, b] = FRAMES[0]!.parts[0]!.dimensions[1]!.fits;
    expect(bore).toMatchObject({ a_used: "16", a_calipers: "16", b_used: "", b_calipers: "", b_rms: "" });
    expect(distance).toMatchObject({ a_rms: String(a!.rms), b_used: String(b!.n_used), b_rms: String(b!.rms) });
  });

  it("gives the allowance, and the reason of a part that no dimension explains", () => {
    expect(table(recipeOf(allowance), allowance.response.frames as InspectedFrameOut[]).map((l) => l["allowance"])).toEqual(["0.25", "0.4"]);
    const [line] = table(recipeOf(crowd), CROWD);
    expect(line).toMatchObject({ part_verdict: "uncertain", verdict: "uncertain", warnings: "more_parts" });
    expect(line!["reason"]).toBe("the frame holds more parts than the recipe expects");
  });

  it("lists a part that was not found with empty values, and why", () => {
    const lost = table(RECIPE, GAPS).filter((line) => line["part_verdict"] === "not_found");
    expect(lost.length).toBeGreaterThan(0);
    for (const line of lost) {
      expect(line).toMatchObject({ value: "", sigma: "", x_px: "", verdict: "not_measured" });
      expect(line["reason"]).toBe("the part was not found");
    }
  });

  it("does not hand a formula to a spreadsheet, and leaves negative numbers alone", () => {
    const frame = structuredClone(FRAMES[0]!);
    frame.filename = '=HYPERLINK("http://x","a, b").png';
    const [part] = frame.parts;
    const [a, b, ...others] = part!.dimensions;
    part!.dimensions = [
      { ...a!, name: " +1", value: -2.5, reason: "@x" },
      { ...b!, name: "-gap", reason: 'two\r\nlines; "quoted"' },
      ...others,
    ];
    const [first, second] = table({ ...RECIPE, name: "\t=1" }, [frame]);
    expect(first).toMatchObject({
      ...{ recipe: "'\t=1", frame: `'=HYPERLINK("http://x","a, b").png`, dimension: "' +1" },
      ...{ reason: "'@x", value: "-2.5" },
    });
    expect(second).toMatchObject({ dimension: "'-gap", reason: 'two\r\nlines; "quoted"' });
  });

  it("does so inside a field too, where a reader with another separator begins a cell", () => {
    const frame = structuredClone(FRAMES[0]!);
    const field = (name: string) => {
      frame.parts[0]!.dimensions[0]!.name = name;
      const csv = resultsCsv({ recipe: RECIPE, frames: [frame], total: 1 });
      const [, line] = parse(csv);
      return { value: line![CSV_HEADER.indexOf("dimension")]!, csv };
    };
    for (const [text, safe] of [
      ["a;=1+1", "a;'=1+1"],
      ["a, @x", "a,' @x"],
      ["a\t+1", "a\t'+1"],
      ["a\n=1\r-2", "a\n'=1\r'-2"],
      ['a;"=1"', `a;'"=1"`],
      ["=1;=2", "'=1;'=2"],
      ["a-b=c", "a-b=c"],
    ] as const) {
      const { value, csv } = field(text);
      expect(value).toBe(safe);
      expect(csv.includes(`"${safe.replaceAll('"', '""')}"`)).toBe(/[",;\t\r\n]/.test(text));
    }
  });
});

describe("the verdict of a row", () => {
  it("is not a pass in a frame with more parts than expected", () => {
    const [first, second] = CROWD.map((frame) => resultRows([frame]).map(verdictOf));
    expect(new Set(first)).toEqual(new Set(["uncertain"]));
    expect(new Set(second)).toEqual(new Set(["pass"]));
  });

  it("is that of a part that was not measured at all", () => {
    expect(resultRows(GAPS).map(verdictOf)).toContain("not_found");
  });
});

it("names the dimensions whose verdict counts the random error only", () => {
  const recipe = recipeOf(allowance);
  expect(randomErrorOnly(recipe)).toEqual([]);
  const [a, b] = recipe.dimensions;
  const bare = { ...a!, allowance: 0 };
  // With k = 0 the value is compared as it is, without any error.
  expect(randomErrorOnly({ ...recipe, dimensions: [bare, { ...bare, name: "plain", k: 0 }, b!] })).toEqual([a!.name]);
});

describe("the summary", () => {
  it("counts, averages and shares the values outside the limits", () => {
    const frame = FRAMES[0]!;
    const base = frame.parts[0]!.dimensions[0]!;
    const values = [9, 10, 12, null];
    const rows = values.map((value, i) => ({
      ...{ key: String(i), frame, part: frame.parts[0]! },
      dimension: { ...base, name: "d", lower: 9.5, upper: null, value },
    }));
    const [line] = summarize(rows);
    expect(line).toMatchObject({ name: "d", parts: 4, n: 3 });
    expect(line!.mean).toBeCloseTo(31 / 3);
    expect(line!.spread).toBeCloseTo(1.5275, 4);
    expect(line!.outside).toBeCloseTo(1 / 3);
    expect(summarize(rows.slice(3))[0]).toMatchObject({ n: 0, mean: null, spread: null, outside: null });
    expect(summarize(rows.slice(0, 1))[0]).toMatchObject({ n: 1, spread: null });
  });

  it("counts a part that was not found on its own, never as passed", () => {
    const counts = countParts(GAPS);
    const parts = GAPS.flatMap((frame) => frame.parts);
    expect(counts.not_found).toBe(parts.filter((part) => part.pose == null).length);
    expect(counts.not_found).toBeGreaterThan(0);
    expect(Object.values(counts).reduce((a, b) => a + b)).toBe(parts.length);
  });
});

describe("a row and the canvas", () => {
  // Both backends send every fit in this tone.
  const circle = (cx: number, id: string) => ({ kind: "circle" as const, id, cx, cy: 50, r: 10, tone: "normal" as const });
  const frame = structuredClone(FRAMES[0]!);
  const [part] = frame.parts;
  part!.overlay = RECIPE.objects.map((_, i) => circle(100 * (i + 1), `part-0-object-${i}`));
  const rows = resultRows([frame]);

  it("lights the objects of its dimension, and is picked by them", () => {
    const between = rows.find((row) => RECIPE.dimensions.find((d) => d.name === row.dimension.name)!.b != null)!;
    const ids = objectIds(RECIPE, between);
    expect(ids.size).toBe(2);
    const overlay = frameOverlay(RECIPE, frame, ids, NONE);
    expect(overlay.filter((p) => p.state === "selected").map((p) => p.id)).toEqual([...ids]);
    const picked = pickRow(RECIPE, [between], overlay, { x: overlay[0]!.kind === "circle" ? 110 : 0, y: 50 }, 4);
    expect(picked).toBe(ids.has("part-0-object-0") ? between.key : null);
    expect(pickRow(RECIPE, rows, overlay, { x: 5, y: 200 }, 4)).toBeNull();
    expect(overlayBounds(overlay, new Set(["part-0-object-0"]))).toEqual({ x: 90, y: 40, width: 20, height: 20 });
    expect(overlayBounds(overlay, NONE)).toBeNull();
  });

  it("draws an object that no dimension uses without a verdict", () => {
    const [first] = RECIPE.dimensions;
    const overlay = frameOverlay({ ...RECIPE, dimensions: [first!] }, frame, NONE, NONE);
    const toned = overlay.flatMap((p) => (p.kind === "circle" && p.tone !== undefined ? [p.id] : []));
    expect(toned).toEqual([`part-0-object-${RECIPE.objects.findIndex((o) => o.label === first!.a)}`]);
  });

  it("draws no object as passed in a frame with more parts than expected", () => {
    const recipe = recipeOf(crowd);
    const crowded = structuredClone(CROWD[0]!);
    crowded.parts[0]!.overlay = recipe.objects.map((_, i) => circle(100 * (i + 1), `part-0-object-${i}`));
    const tones = frameOverlay(recipe, crowded, NONE, NONE).flatMap((p) => (p.kind === "circle" ? [p.tone] : []));
    expect(new Set(tones)).toEqual(new Set(["warn", undefined]));
  });

  it("draws an object in the colour of its worst dimension", () => {
    const failing = structuredClone(frame);
    for (const d of failing.parts[0]!.dimensions) d.verdict = "pass";
    failing.parts[0]!.dimensions[0]!.verdict = "fail";
    const used = objectIds(RECIPE, resultRows([failing])[0]!);
    for (const p of frameOverlay(RECIPE, failing, NONE, NONE)) {
      if (p.kind === "circle") expect(p.tone).toBe(used.has(p.id!) ? "defect" : "normal");
    }
  });
});

describe("a run", () => {
  const STORED: RecipeOut = { id: "recipe-1", recipe: RECIPE, problems: [] };
  const answer = (id: string) => ({ ...FRAMES[0]!, image_id: id });
  const runRecipe = vi.fn((_id: string, req: { image_ids: string[] }) =>
    Promise.resolve({ frames: req.image_ids.map(answer) }),
  );
  const backend = (over: object) => ({ runRecipe, ...over }) as unknown as LabBackend;
  beforeEach(() => {
    runRecipe.mockClear();
  });
  const frames = [{ imageId: "img-1", filename: "a.png" }, { imageId: "img-2", filename: "b.png" }];

  it("asks for one frame at a time, of the version it started with", async () => {
    const seen: string[] = [];
    await runInspection(backend({}), STORED, frames, (f) => seen.push(f.image_id), new AbortController().signal);
    expect(seen).toEqual(["img-1", "img-2"]);
    expect(runRecipe).toHaveBeenCalledWith("recipe-1", { image_ids: ["img-1"], version: 3, overlay: true });
  });

  it("stops between two frames", async () => {
    const controller = new AbortController();
    await runInspection(backend({}), STORED, frames, () => controller.abort(), controller.signal);
    expect(runRecipe).toHaveBeenCalledTimes(1);
  });

  it("keeps a file that cannot be opened as a result, and goes on", async () => {
    const openImagePaths = vi.fn(([path]: string[]) =>
      path === "/f/bad.png"
        ? Promise.reject(new Error("reading /f/bad.png: not an image"))
        : Promise.resolve([{ id: "img-9" } as ImageOut]),
    );
    const seen: InspectedFrameOut[] = [];
    const files = [
      { path: "/f/bad.png", filename: "bad.png" },
      { path: "/f/ok.png", filename: "ok.png" },
    ];
    await runInspection(backend({ openImagePaths }), STORED, files, (f) => seen.push(f), new AbortController().signal);
    expect(seen.map((f) => f.image_id)).toEqual(["", "img-9"]);
    expect(seen[0]!.parts).toHaveLength(RECIPE.parts_per_frame);
    expect(countParts(seen).error).toBe(RECIPE.parts_per_frame);
    expect(table(RECIPE, seen)[0]).toMatchObject({ frame: "bad.png", part_verdict: "error" });
  });

  it("ends when the recipe cannot be run any more", async () => {
    runRecipe.mockRejectedValueOnce(new Error("the recipe is now version 4, not 3"));
    const run = runInspection(backend({}), STORED, frames, () => {}, new AbortController().signal);
    await expect(run).rejects.toThrow("now version 4");
  });
});

it("makes a file name of any recipe name", () => {
  expect(fileName({ ...RECIPE, name: "Plate 7/B: Ø12" }, ".json")).toBe("Plate-7-B-Ø12-v3.json");
  expect(fileName({ ...RECIPE, name: "../.." }, ".json")).toBe("recipe-v3.json");
});
