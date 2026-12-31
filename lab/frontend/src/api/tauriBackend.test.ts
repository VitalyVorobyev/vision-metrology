import { beforeEach, describe, expect, it, vi } from "vitest";

import shell from "../../src-tauri/src/lib.rs?raw";
import recipes from "../../src-tauri/src/ipc_recipes.rs?raw";
import type { LabBackend } from "./backend";

const invoke = vi.fn<(command: string, args?: Record<string, unknown>) => Promise<unknown>>();
/** The listener of each event, and the webview's drag-and-drop handler. */
const listeners = new Map<string, (event: { payload: unknown }) => void>();
const unlisten = vi.fn();
const listen = (name: string, handler: (event: { payload: unknown }) => void) => {
  listeners.set(name, handler);
  return Promise.resolve(unlisten);
};

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (command: string, ...args: [Record<string, unknown>?]) => invoke(command, ...args),
  convertFileSrc: (path: string) => `asset://localhost/${path}`,
}));
vi.mock("@tauri-apps/api/event", () => ({ listen }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn().mockResolvedValue(null) }));
vi.mock("@tauri-apps/api/webview", () => ({
  getCurrentWebview: () => ({ onDragDropEvent: (handler: () => void) => listen("drop", handler) }),
}));

// Imported after the mocks so that its own imports resolve to them.
const { createTauriBackend } = await import("./tauriBackend");

/** The arguments of each command, read from its Rust signature, as Tauri names them. */
const COMMANDS = new Map(
  [...`${shell}${recipes}`.matchAll(/#\[tauri::command\]\n(?:pub )?(?:async )?fn (\w+)\(([^)]*)\)/g)].map(
    ([, name, parameters]) => {
      const names = [...parameters!.matchAll(/(\w+): (?!tauri::)/g)].map((m) => m[1]!);
      return [name!, names.map((n) => n.replace(/_(\w)/g, (_, c: string) => c.toUpperCase()))];
    },
  ),
);

describe("createTauriBackend", () => {
  const backend = createTauriBackend();
  beforeEach(() => {
    invoke.mockReset().mockResolvedValue({ answer: 7 });
    unlisten.mockReset();
  });

  /** Requests pass as they are: their fields are those of the generated API types. */
  const req = { image_id: "img-1" } as never;
  const png = new File([new Uint8Array([137, 80, 78, 71])], "disc.png", { type: "image/png" });
  const bytes = [137, 80, 78, 71];
  const CALLS: [keyof LabBackend, unknown[], string, Record<string, unknown>?][] = [
    ["listImages", [], "images_list"],
    ["uploadImage", [png], "images_upload", { filename: "disc.png", bytes }],
    ["openImagePaths", [["/f/a.png"]], "images_open_paths", { paths: ["/f/a.png"] }],
    ["scanDir", ["/f", true], "images_scan_dir", { dir: "/f", recursive: true }],
    ["deleteImage", ["img-1"], "images_delete", { imageId: "img-1" }],
    ["loadSamples", [], "load_samples"],
    ["prewarmThumbnails", [["img-1"]], "prewarm_thumbnails", { imageIds: ["img-1"] }],
    ["listModels", [], "models_list"],
    ["teachPreview", [req], "teach_preview", { req }],
    ["teachModel", [req], "models_create", { req }],
    ["deleteModel", ["model-1"], "models_delete", { modelId: "model-1" }],
    ["modelGeometry", ["model-1", 2, "model"], "model_geometry", { modelId: "model-1", level: 2, frame: "model" }],
    ["find", [req], "find", { req }],
    ["batchFind", [req], "batch_find", { req }],
    ["measure", [req], "measure", { req }],
    ["listCalibrations", [], "calibration_list"],
    ["uploadCalibration", [png], "calibration_upload", { filename: "disc.png", bytes }],
    ["deleteCalibration", ["cal-1"], "calibration_delete", { calibrationId: "cal-1" }],
    ["displacement", [req], "displacement", { req }],
    ["displacementMasked", [req], "displacement_masked", { req }],
    ["mosaic", [req], "mosaic", { req }],
    ["preprocess", [req], "preprocess", { req }],
    ["savePreprocess", ["pre-1"], "preprocess_save", { resultId: "pre-1", req: null }],
    ["featuresEdges", [req], "features_edges", { req }],
    ["featuresLsd", [req], "features_lsd", { req }],
    ["featuresSegment", [req], "features_segment", { req }],
    ["featuresLaser", [req], "features_laser", { req }],
    ["featuresRibbon", [req], "features_ribbon", { req }],
    ["findScale", [req], "find_scale", { req }],
    ["listRecipes", [], "recipes_list"],
    ["createRecipe", [req], "recipes_create", { req }],
    ["updateRecipe", ["recipe-1", req], "recipes_update", { recipeId: "recipe-1", req }],
    ["renameRecipe", ["recipe-1", "lid"], "recipes_rename", { recipeId: "recipe-1", name: "lid" }],
    ["duplicateRecipe", ["recipe-1"], "recipes_duplicate", { recipeId: "recipe-1" }],
    ["importRecipe", ["{}"], "recipes_import", { text: "{}" }],
    ["deleteRecipe", ["recipe-1"], "recipes_delete", { recipeId: "recipe-1" }],
    ["runRecipe", ["recipe-1", req], "recipes_run", { recipeId: "recipe-1", req }],
    ["checkImage", ["img-1"], "image_check", { imageId: "img-1" }],
    ["saveTextFile", ["lid.csv", "a\r\n"], "text_file_save", { suggestedName: "lid.csv", text: "a\r\n" }],
  ];

  /** The one call made, checked against the command's Rust signature. */
  function called(command: string, args?: Record<string, unknown>) {
    expect(invoke.mock.calls).toEqual([args === undefined ? [command] : [command, args]]);
    expect(Object.keys(args ?? {}), command).toEqual(COMMANDS.get(command));
    invoke.mockClear();
  }

  it.each(CALLS)("%s invokes its command with the arguments the shell names", async (method, given, command, args) => {
    const answer = await (backend[method] as (...given: unknown[]) => Promise<unknown>)(...given);
    called(command, args);
    if (!/^(delete|prewarm)/.test(method)) expect(answer).toEqual({ answer: 7 });
  });

  it("makes a URL of an image's file, and a name of a crop that is fetched later", async () => {
    expect(backend.imageAccept()).toBe(".png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.pgm,.ppm");
    invoke.mockResolvedValue("ok");
    expect(await backend.health()).toEqual({ status: "ok" });
    called("health");
    invoke.mockResolvedValue("/cache/thumb.png");
    expect(await backend.imageUrl("img-1", "thumb")).toBe("asset://localhost//cache/thumb.png");
    called("image_tier_path", { imageId: "img-1", tier: "thumb" });

    invoke.mockResolvedValue([9, 9, 9]);
    for (const [key, command, args] of [
      [backend.rectifyCropUrl("img-1", "model-1", 2), "rectify_crop", { imageId: "img-1", modelId: "model-1", index: 2 }],
      [backend.mosaicImageUrl("mosaic-1", false), "mosaic_image", { mosaicId: "mosaic-1", feather: false }],
      [backend.mosaicImageUrl("mosaic-1", true), "mosaic_image", { mosaicId: "mosaic-1", feather: true }],
      [backend.mosaicSourceIdUrl("mosaic-1"), "mosaic_source_id", { mosaicId: "mosaic-1" }],
      ["preprocess:pre-1", "preprocess_image", { resultId: "pre-1" }],
      ["mask:mask-1", "features_mask_image", { resultId: "mask-1" }],
    ] as const) {
      expect(await backend.resolveCropUrl(key)).toMatch(/^blob:/);
      called(command, args);
    }
    expect(await backend.modelCropUrl("model-1", [1, 2, 3, 4], 0.5)).toMatch(/^blob:/);
    called("model_crop", { req: { model_id: "model-1", rect: [1, 2, 3, 4], px_per_unit: 0.5 } });
  });

  it("fetches a crop once, until its match is rectified again", async () => {
    const request = { image_id: "img-7", model_id: "model-1" } as never;
    const crop = () => backend.resolveCropUrl(backend.rectifyCropUrl("img-7", "model-1", 0));
    invoke.mockResolvedValue([9]);
    await crop();
    await crop();
    expect(invoke).toHaveBeenCalledTimes(1);

    invoke.mockClear();
    invoke.mockResolvedValue({ matches: [{ index: 0, crop_key: "img-7/model-1/0" }] });
    const { matches } = await backend.rectify(request);
    called("rectify", { req: request });
    expect(matches[0]!.crop_url).toBe("img-7/model-1/0");
    invoke.mockResolvedValue([9]);
    await crop();
    expect(invoke).toHaveBeenCalledTimes(1);
  });

  it("passes the shell's events on until it is told to stop", async () => {
    for (const [subscribe, name] of [
      ["onProgress", "lab://progress"],
      ["onBatchProgress", "lab://batch"],
      ["onThumbReady", "lab://thumb"],
    ] as const) {
      const heard = vi.fn();
      const stop = backend[subscribe](heard);
      listeners.get(name)!({ payload: { n: 1 } });
      expect(heard).toHaveBeenCalledWith({ n: 1 });
      stop();
      await Promise.resolve();
      expect(unlisten, name).toHaveBeenCalledTimes(1);
      unlisten.mockClear();
    }

    const drops = { onEnter: vi.fn(), onLeave: vi.fn(), onDrop: vi.fn() };
    const stop = backend.onFileDrop(drops);
    const paths = ["/cap/a.png", "/cap/b.bmp"];
    for (const type of ["enter", "over", "leave", "drop"]) listeners.get("drop")!({ payload: { type, paths } });
    expect(drops.onEnter).toHaveBeenCalledTimes(1);
    expect(drops.onLeave).toHaveBeenCalledTimes(1);
    expect(drops.onDrop.mock.calls).toEqual([[paths]]);
    stop();
    await Promise.resolve();
    expect(unlisten).toHaveBeenCalled();
  });
});
