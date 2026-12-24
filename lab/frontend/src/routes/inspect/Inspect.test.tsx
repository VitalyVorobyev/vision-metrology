/**
 * The Inspect steps through the real pages and the shared state: what the editor sends when a
 * recipe is saved, and how the results table, the canvas and the CSV file belong together.
 * The frame around them needs layout, so the harness leaves it out.
 */

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { MeasurePrimitive } from "@vitavision/stage2d";
import { TooltipProvider } from "@vitavision/ui";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useEffect, type ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import crowd from "../../../../contract/fixtures/recipe_crowd.json";
import px from "../../../../contract/fixtures/recipe_px.json";
import type * as BackendModule from "../../api/backend";
import type { CalibrationOut, LabBackend, ModelOut, Recipe, RecipeIn, RecipeOut, RecipeRunResponse } from "../../api/backend";
import { InspectionProvider } from "../../state/InspectionContext";
import { LabProvider, useLab } from "../../state/LabContext";
import { RecipePage } from "./RecipePage";
import { RunPage } from "./RunPage";

vi.mock("../../shell/AppShell", () => ({
  AppShell: ({ inspector }: { inspector: ReactNode }) => <div>{inspector}</div>,
}));

/** The committed run, with a mark for each object to point at. */
const RESPONSE = structuredClone(px.response) as unknown as RecipeRunResponse;
for (const part of RESPONSE.frames.flatMap((frame) => frame.parts)) {
  part.overlay = px.request.recipe.objects.map((_, i) => ({
    ...{ kind: "circle" as const, id: `part-${part.index}-object-${i}`, cx: 40 * i, cy: 40, r: 10 },
  }));
}
const [GOOD, BAD] = RESPONSE.frames;
const IMAGES = [
  { id: "img-1", filename: "teach.png" },
  { id: GOOD!.image_id, filename: GOOD!.filename },
  { id: BAD!.image_id, filename: BAD!.filename },
].map((image) => ({ ...image, width: 320, height: 240, sha256: "" }));
const MODEL = {
  ...{ id: "model-1", image_id: "img-1", roi: [90, 70, 140, 100], origin: [160, 120] },
  ...{ reference_angle: 0, min_contrast: 0.2, point_counts: [100], num_levels_built: 3, max_levels: null },
} as ModelOut;

const CALIBRATION = { id: "cal-1", filename: "rig.json", format: "rig_extrinsics", n_cameras: 1 } as CalibrationOut;

let store: RecipeOut[] = [];
const createRecipe = vi.fn((recipe: RecipeIn) => {
  const stored: RecipeOut = {
    id: `recipe-${store.length + 1}`,
    recipe: { format: "vm-lab-recipe", format_version: 1, version: 1, ...recipe },
    problems: [],
  };
  store = [...store, stored];
  return Promise.resolve(stored);
});
const updateRecipe = vi.fn<LabBackend["updateRecipe"]>();
const runRecipe = vi.fn<LabBackend["runRecipe"]>();
const saveTextFile = vi.fn((_name: string, _text: string) => Promise.resolve(true));

const BACKEND = {
  canOpenFiles: () => false,
  listImages: () => Promise.resolve(IMAGES),
  listModels: () => Promise.resolve([MODEL]),
  listCalibrations: () => Promise.resolve([CALIBRATION]),
  listRecipes: () => Promise.resolve({ recipes: store, unreadable: [] }),
  ...{ createRecipe, updateRecipe, runRecipe, saveTextFile },
} as unknown as LabBackend;

vi.mock("../../api/backend", async (importOriginal) => {
  const actual = await importOriginal<typeof BackendModule>();
  return { ...actual, getBackend: () => BACKEND };
});

let lab: ReturnType<typeof useLab>;
function Probe() {
  const state = useLab();
  useEffect(() => {
    lab = state;
  });
  return null;
}

function show(page: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <TooltipProvider>
          <LabProvider>
            <InspectionProvider>
              <Probe />
              {page}
            </InspectionProvider>
          </LabProvider>
        </TooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

const button = (name: string | RegExp) => screen.getByRole("button", { name });
const type = (label: string | RegExp, value: string) => {
  const field = screen.getByLabelText(label);
  fireEvent.focus(field);
  fireEvent.change(field, { target: { value } });
  fireEvent.blur(field);
};

beforeEach(() => {
  store = [];
  for (const mock of [createRecipe, updateRecipe, runRecipe, saveTextFile]) mock.mockClear();
});

describe("the Recipe step", () => {
  it("makes a recipe from a box on the image the model was taught from", async () => {
    show(<RecipePage />);
    await waitFor(() => expect(button("New").hasAttribute("disabled")).toBe(false));
    fireEvent.click(button("New"));
    act(() => lab.setRoi([116, 108, 24, 24]));
    fireEvent.click(await screen.findByRole("button", { name: "Add circle from the box" }));
    // Drawn over the image at once.
    await waitFor(() => expect(lab.overlay).toMatchObject([{ kind: "circle", cx: 128, cy: 120, r: 12 }]));

    fireEvent.change(screen.getByLabelText("Name of object 1"), { target: { value: "left hole" } });
    fireEvent.click(button("Add dimension"));
    type(/^Nominal/, "24");
    type(/^Lower limit/, "23.5");
    type("Name", "plate");
    fireEvent.click(button("Save"));

    await waitFor(() => expect(createRecipe).toHaveBeenCalledTimes(1));
    expect(createRecipe.mock.calls[0]![0]).toMatchObject({
      ...{ name: "plate", model: { id: "model-1" }, unit: "px", parts_per_frame: 1 },
      objects: [{ kind: "circle", label: "left hole", cx: 128, cy: 120, r: 12 }],
      dimensions: [{ kind: "diameter", a: "left hole", b: null, nominal: 24, lower: 23.5, upper: null, k: 2 }],
    });
    // Stored, it is the recipe in hand, and there is nothing left to save.
    expect(await screen.findByRole("button", { name: "Saved" })).toBeTruthy();
    expect(button("Export").hasAttribute("disabled")).toBe(false);
  });

  it("asks before a new recipe replaces unsaved changes", async () => {
    show(<RecipePage />);
    await waitFor(() => expect(button("New").hasAttribute("disabled")).toBe(false));
    fireEvent.click(button("New"));
    fireEvent.click(await screen.findByRole("button", { name: "Add circle" }));
    fireEvent.click(button("New"));
    fireEvent.click(await screen.findByRole("button", { name: "Discard" }));
    await waitFor(() => expect(screen.queryByLabelText("Name of object 1")).toBeNull());
  });
});

describe("a recipe whose model and calibration were replaced", () => {
  const choose = async (label: string, option: RegExp) => {
    fireEvent.keyDown(screen.getByRole("combobox", { name: label }), { key: "ArrowDown" });
    fireEvent.click(await screen.findByRole("option", { name: option }));
  };

  it("is saved with the present ones only after they are chosen again", async () => {
    const content = { ...(px.request.recipe as object), version: 1, format: "vm-lab-recipe", format_version: 1 } as unknown as Recipe;
    const plane = { nx: 0, ny: 0, nz: 1, d: 2 };
    const recipe: Recipe = {
      ...content,
      unit: "mm",
      model: { id: "model-1", sha256: "old" },
      calibration: { id: "cal-1", sha256: "old", camera_index: 0, plane },
    };
    const problems = ["model model-1", "calibration cal-1"].map((what) => `${what} is not the one the recipe was made with`);
    store = [{ id: "recipe-1", recipe, problems }];
    updateRecipe.mockRejectedValue(new Error("refused"));
    show(<RecipePage />);
    await waitFor(() => expect(button("New").hasAttribute("disabled")).toBe(false));
    await choose("Recipe", /version 1/);

    // What the plane says is what the measurement does.
    expect(screen.getByText("nx·x + ny·y + nz·z + d = 0, in mm")).toBeTruthy();
    type("d", "3");
    fireEvent.click(button("Save as version 2"));
    await waitFor(() => expect(updateRecipe).toHaveBeenCalledTimes(1));
    expect(updateRecipe.mock.calls[0]![1]).toMatchObject({ model: { sha256: "old" }, calibration: { sha256: "old", plane: { d: 3 } } });

    await choose("Model", /^model-1 \(img-1\)$/);
    await choose("Calibration", /^cal-1 \(rig_extrinsics, 1 cam\)$/);
    fireEvent.click(button("Save as version 2"));
    await waitFor(() => expect(updateRecipe).toHaveBeenCalledTimes(2));
    const [, sent] = updateRecipe.mock.calls[1]!;
    expect(sent.model).toEqual({ id: "model-1" });
    expect(sent.calibration).toEqual({ id: "cal-1", camera_index: 0, plane: { ...plane, d: 3 } });
  });
});

describe("the Run step", () => {
  /** As the lab stores it, with the defaults filled in. */
  const recipeOf = (sent: { dimensions: object[] }) =>
    ({
      ...{ version: 1, parts_per_frame: 1 },
      ...sent,
      dimensions: sent.dimensions.map((d) => ({ ...{ k: 2, allowance: 0 }, ...d })),
    }) as unknown as Recipe;
  const recipe = recipeOf(px.request.recipe);
  const rows = () => within(screen.getByRole("table", { name: "Results" })).getAllByRole("row").slice(1);
  const selected = () => lab.overlay.filter((p: MeasurePrimitive) => p.state === "selected").map((p) => p.id);

  async function run() {
    store = [{ id: "recipe-1", recipe, problems: [] }];
    runRecipe.mockImplementation((_id, req) =>
      Promise.resolve({
        ...RESPONSE,
        frames: req.image_ids.map((id) => RESPONSE.frames.find((f) => f.image_id === id) ?? { ...GOOD!, image_id: id }),
      }),
    );
    show(<RunPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run all 3 frames" }));
    await waitFor(() => expect(runRecipe).toHaveBeenCalledTimes(3));
    await screen.findByRole("table", { name: "Results" });
    await waitFor(() => expect(screen.queryByRole("button", { name: "Stop" })).toBeNull());
  }

  it("lists every dimension of every part, and only the faults on request", async () => {
    await run();
    expect(rows()).toHaveLength(3 * recipe.dimensions.length);
    fireEvent.click(screen.getByRole("checkbox", { name: "Only what did not pass" }));
    const faults = BAD!.parts[0]!.dimensions.filter((d) => d.verdict !== "pass");
    expect(rows()).toHaveLength(faults.length);
    expect(within(rows()[0]!).getByText("Fail")).toBeTruthy();
  });

  it("shows the frame of a row, with the objects of its dimension", async () => {
    await run();
    fireEvent.click(rows().at(-1)!);
    await waitFor(() => expect(lab.selectedImage?.id).toBe(BAD!.image_id));
    await waitFor(() => expect(selected().length).toBeGreaterThan(0));
    const last = recipe.dimensions.at(-1)!;
    const wanted = recipe.objects.flatMap((o, i) => (o.label === last.a || o.label === last.b ? [`part-0-object-${i}`] : []));
    expect(new Set(selected())).toEqual(new Set(wanted));

    // The keys step through the table, and Escape clears.
    fireEvent.keyDown(window, { key: "ArrowUp" });
    await waitFor(() => expect(rows().at(-2)!.getAttribute("aria-current")).toBeTruthy());
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(selected()).toEqual([]));
  });

  it("saves the results as a CSV file named after the recipe", async () => {
    await run();
    fireEvent.click(button("CSV"));
    await waitFor(() => expect(saveTextFile).toHaveBeenCalledTimes(1));
    const [name, text] = saveTextFile.mock.calls[0]!;
    expect(name).toMatch(/-v1-results\.csv$/);
    expect(text.trimEnd().split("\r\n")).toHaveLength(1 + 3 * recipe.dimensions.length);
  });

  it("lists what passed in a frame with more parts than expected among what did not pass", async () => {
    store = [{ id: "recipe-1", recipe: recipeOf(crowd.request.recipe), problems: [] }];
    const frame = crowd.response.frames[0] as unknown as RecipeRunResponse["frames"][number];
    runRecipe.mockImplementation((_id, req) =>
      Promise.resolve({ ...RESPONSE, frames: req.image_ids.map((image_id) => ({ ...frame, image_id })) }),
    );
    show(<RunPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run all 3 frames" }));
    await waitFor(() => expect(rows()).toHaveLength(6));
    fireEvent.click(screen.getByRole("checkbox", { name: "Only what did not pass" }));
    expect(rows()).toHaveLength(6);
    expect(within(rows()[0]!).getByText("Uncertain")).toBeTruthy();
    expect(screen.queryByText(/Everything passed/)).toBeNull();
    fireEvent.click(rows()[0]!);
    expect(await screen.findByText("the frame holds more parts than the recipe expects")).toBeTruthy();
    // These recipes have no allowance.
    expect(screen.getByText(/random error only/i)).toBeTruthy();
  });

  it("marks the file of a stopped run", async () => {
    store = [{ id: "recipe-1", recipe, problems: [] }];
    runRecipe.mockResolvedValueOnce({ ...RESPONSE, frames: [GOOD!] }).mockRejectedValue(new Error("no answer"));
    show(<RunPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run all 3 frames" }));
    await screen.findByText(/stopped after 1 of 3 frames/);
    fireEvent.click(screen.getByRole("checkbox", { name: "Only what did not pass" }));
    expect(screen.getByText("Everything passed in the 1 of 3 frames that ran.")).toBeTruthy();
    fireEvent.click(button("CSV"));
    await waitFor(() => expect(saveTextFile).toHaveBeenCalledTimes(1));
    const [name, text] = saveTextFile.mock.calls[0]!;
    expect(name).toMatch(/-v1-results-1-of-3-frames\.csv$/);
    expect(text.split("\r\n")[1]).toContain(",1 of 3 frames,");
  });

  it("does not run a recipe whose model is missing", async () => {
    store = [{ id: "recipe-1", recipe, problems: ["model model-1 is missing"] }];
    show(<RunPage />);
    expect(await screen.findByText(/model model-1 is missing/)).toBeTruthy();
    expect(button("Run all 3 frames").hasAttribute("disabled")).toBe(true);
  });
});
