import { beforeEach, describe, expect, it, vi } from "vitest";

const invokeMock = vi.fn<(...args: unknown[]) => unknown>();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (...args: unknown[]) => invokeMock(...args),
  // The real one is a Tauri-runtime call; the shape it produces is all this
  // module depends on, and asserting on it is how we notice if the tier path
  // ever stops being handed to the webview as a URL.
  convertFileSrc: (path: string) => `asset://localhost/${path}`,
}));

vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn().mockResolvedValue(() => {}),
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn().mockResolvedValue(null),
}));

/** The webview's drag-and-drop handler, as `onFileDrop` registers it. */
type DragDropHandler = (event: { payload: { type: string; paths?: string[] } }) => void;
let dragDrop: DragDropHandler | null = null;
const unlistenDragDrop = vi.fn();

vi.mock("@tauri-apps/api/webview", () => ({
  getCurrentWebview: () => ({
    onDragDropEvent: (handler: DragDropHandler) => {
      dragDrop = handler;
      return Promise.resolve(unlistenDragDrop);
    },
  }),
}));

// Imported after the mocks so `tauriBackend.ts`'s own imports resolve to them.
const { createTauriBackend } = await import("./tauriBackend");

describe("createTauriBackend", () => {
  beforeEach(() => {
    invokeMock.mockReset();
  });

  it("health() maps the bare status string into the same shape httpBackend returns", async () => {
    invokeMock.mockResolvedValueOnce("ok");
    const backend = createTauriBackend();

    await expect(backend.health()).resolves.toEqual({ status: "ok" });
    expect(invokeMock).toHaveBeenCalledWith("health");
  });

  it("listImages() invokes images_list with no arguments", async () => {
    const images = [{ id: "img-1", filename: "a.png", width: 4, height: 4, sha256: "abc" }];
    invokeMock.mockResolvedValueOnce(images);
    const backend = createTauriBackend();

    await expect(backend.listImages()).resolves.toEqual(images);
    expect(invokeMock).toHaveBeenCalledWith("images_list");
  });

  it("uploadImage() reads the File into a plain byte array before invoking", async () => {
    const bytes = new Uint8Array([137, 80, 78, 71]);
    const file = new File([bytes], "disc.png", { type: "image/png" });
    invokeMock.mockResolvedValueOnce({ id: "img-1", filename: "disc.png", width: 1, height: 1, sha256: "x" });
    const backend = createTauriBackend();

    await backend.uploadImage(file);

    expect(invokeMock).toHaveBeenCalledWith("images_upload", {
      filename: "disc.png",
      bytes: Array.from(bytes),
    });
  });

  it("teachModel()/find()/measure()/rectify()/displacement() invoke the matching command with `req`", async () => {
    const backend = createTauriBackend();
    const cases: Array<[keyof typeof backend, string]> = [
      ["teachModel", "models_create"],
      ["find", "find"],
      ["measure", "measure"],
      ["displacement", "displacement"],
    ];
    for (const [method, command] of cases) {
      invokeMock.mockResolvedValueOnce({});
      await (backend[method] as (req: unknown) => Promise<unknown>)({ dummy: true });
      expect(invokeMock).toHaveBeenLastCalledWith(command, { req: { dummy: true } });
    }
  });

  /*
   * `teach_preview` is the one command with no OpenAPI counterpart *and* no contract
   * fixture — `lab/contract/fixtures/teach.json` pins the plain rectangle build only, and
   * `contract_parity.rs` passes `keep_contours: None` because the fixtures predate curated
   * teaching. So a renamed field on the Rust side is a runtime mismatch here, not a type
   * error, and this is the only thing standing between the contour inventory and a silently
   * empty list.
   */
  it("teachPreview() invokes teach_preview and passes ContourOut through field for field", async () => {
    invokeMock.mockResolvedValueOnce({
      contours: [
        { id: 0, points: [1, 2, 3, 4], closed: false, length: 2.83, mean_strength: 0.42 },
        { id: 1, points: [5, 6, 7, 8, 9, 10], closed: true, length: 5.66, mean_strength: 0.19 },
      ],
      total_points: 5,
    });
    const backend = createTauriBackend();

    const response = await backend.teachPreview({
      image_id: "img-1",
      roi: [24, 24, 80, 80],
      min_contrast: 0.15,
    });

    expect(invokeMock).toHaveBeenCalledWith("teach_preview", {
      req: { image_id: "img-1", roi: [24, 24, 80, 80], min_contrast: 0.15 },
    });
    expect(response.total_points).toBe(5);
    expect(response.contours).toHaveLength(2);
    // Named individually rather than compared as a blob: a field the Rust side renames
    // should fail on the field, not on a diff of two objects.
    const [first, second] = response.contours;
    expect(first?.id).toBe(0);
    expect(first?.points).toEqual([1, 2, 3, 4]);
    expect(first?.closed).toBe(false);
    expect(first?.length).toBeCloseTo(2.83, 6);
    expect(first?.mean_strength).toBeCloseTo(0.42, 6);
    expect(second?.closed).toBe(true);
  });

  it("rectify() renames the Rust side's crop_key to the LabBackend's crop_url", async () => {
    invokeMock.mockResolvedValueOnce({
      width: 10,
      height: 10,
      matches: [
        { index: 0, x: 1, y: 2, angle: 0, scale: 1, score: 0.9, support: 5, level: 0, validity: 1, crop_key: "img-1/model-1/0", width: 10, height: 10 },
      ],
    });
    const backend = createTauriBackend();

    const resp = await backend.rectify({
      image_id: "img-1",
      model_id: "model-1",
      crop: { rect: [0, 0, 1, 1] },
    } as unknown as Parameters<typeof backend.rectify>[0]);

    expect(resp.matches[0]?.crop_url).toBe("img-1/model-1/0");
  });

  it("imageUrl() renders the tier to a file and returns an asset URL for it", async () => {
    invokeMock.mockResolvedValueOnce("/cache/tiers/abc/thumb.png");
    const backend = createTauriBackend();

    const url = await backend.imageUrl("img-1", "thumb");

    expect(invokeMock).toHaveBeenCalledWith("image_tier_path", {
      imageId: "img-1",
      tier: "thumb",
    });
    // No pixels crossed the boundary — the command answered with a path, and
    // `convertFileSrc` (mocked below) turned it into something an <img> loads.
    expect(url).toBe("asset://localhost//cache/tiers/abc/thumb.png");
  });

  it("rectifyCropUrl() names a crop that resolveCropUrl then fetches", async () => {
    invokeMock.mockResolvedValueOnce([9, 9, 9]);
    const backend = createTauriBackend();

    const key = backend.rectifyCropUrl("img-1", "model-1", 0);
    expect(key).toBe("crop:img-1:model-1:0");

    const url = await backend.resolveCropUrl(key);
    expect(url.startsWith("blob:")).toBe(true);
    expect(invokeMock).toHaveBeenCalledWith("rectify_crop", {
      imageId: "img-1",
      modelId: "model-1",
      index: 0,
    });
  });

  it("scanDir() and openImagePaths() move paths, never bytes", async () => {
    invokeMock.mockResolvedValueOnce([]);
    const backend = createTauriBackend();
    await backend.scanDir("/frames", false);
    expect(invokeMock).toHaveBeenLastCalledWith("images_scan_dir", {
      dir: "/frames",
      recursive: false,
    });

    invokeMock.mockResolvedValueOnce([]);
    await backend.openImagePaths(["/frames/a.png"]);
    expect(invokeMock).toHaveBeenLastCalledWith("images_open_paths", {
      paths: ["/frames/a.png"],
    });
  });

  it("onFileDrop() reports the webview's native drags as paths, and unlistens", async () => {
    const backend = createTauriBackend();
    const handlers = { onEnter: vi.fn(), onLeave: vi.fn(), onDrop: vi.fn() };
    const stop = backend.onFileDrop(handlers);

    dragDrop!({ payload: { type: "enter", paths: ["/cap/a.png"] } });
    dragDrop!({ payload: { type: "over" } });
    dragDrop!({ payload: { type: "leave" } });
    dragDrop!({ payload: { type: "drop", paths: ["/cap/a.png", "/cap/b.bmp"] } });
    expect(handlers.onEnter).toHaveBeenCalledTimes(1);
    expect(handlers.onLeave).toHaveBeenCalledTimes(1);
    expect(handlers.onDrop).toHaveBeenCalledWith(["/cap/a.png", "/cap/b.bmp"]);

    stop();
    await Promise.resolve();
    expect(unlistenDragDrop).toHaveBeenCalled();
  });

  it("imageAccept() names what the native picker offers", () => {
    expect(createTauriBackend().imageAccept()).toBe(
      ".png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.pgm,.ppm",
    );
  });

  it("mosaic()/mosaicImageUrl()/mosaicSourceIdUrl() invoke native mosaic and resolve blobs", async () => {
    invokeMock.mockResolvedValueOnce({ id: "mosaic-1", width: 800, height: 600 });
    const backend = createTauriBackend();
    const res = await backend.mosaic({} as Parameters<typeof backend.mosaic>[0]);
    expect(res.id).toBe("mosaic-1");
    expect(invokeMock).toHaveBeenCalledWith("mosaic", { req: {} });

    const imgKey = backend.mosaicImageUrl("mosaic-1", false);
    const featherKey = backend.mosaicImageUrl("mosaic-1", true);
    const sidKey = backend.mosaicSourceIdUrl("mosaic-1");
    expect(imgKey).toBe("mosaic:mosaic-1:plain");
    expect(featherKey).toBe("mosaic:mosaic-1:feather");
    expect(sidKey).toBe("mosaic:mosaic-1:source_id");

    invokeMock.mockResolvedValueOnce([1, 2, 3]);
    const imgUrl = await backend.resolveCropUrl(imgKey);
    expect(imgUrl.startsWith("blob:")).toBe(true);
    expect(invokeMock).toHaveBeenLastCalledWith("mosaic_image", {
      mosaicId: "mosaic-1",
      feather: false,
    });

    invokeMock.mockResolvedValueOnce([4, 5, 6]);
    const sidUrl = await backend.resolveCropUrl(sidKey);
    expect(sidUrl.startsWith("blob:")).toBe(true);
    expect(invokeMock).toHaveBeenLastCalledWith("mosaic_source_id", {
      mosaicId: "mosaic-1",
    });
  });

  it("deleteImage()/deleteModel()/deleteCalibration()/loadSamples() invoke matching commands", async () => {
    const backend = createTauriBackend();
    invokeMock.mockResolvedValue(undefined);
    await backend.deleteImage("img-1");
    expect(invokeMock).toHaveBeenLastCalledWith("images_delete", { imageId: "img-1" });
    await backend.deleteModel("model-1");
    expect(invokeMock).toHaveBeenLastCalledWith("models_delete", { modelId: "model-1" });
    await backend.deleteCalibration("cal-1");
    expect(invokeMock).toHaveBeenLastCalledWith("calibration_delete", { calibrationId: "cal-1" });

    invokeMock.mockResolvedValueOnce([]);
    await backend.loadSamples();
    expect(invokeMock).toHaveBeenLastCalledWith("load_samples");
  });

  it("preprocess(), savePreprocess(), features*() and preview blob URLs invoke matching commands", async () => {
    const backend = createTauriBackend();

    const preReq = {
      image_id: "img-1",
      op: "median" as const,
      radius: 1,
      sigma: 1.0,
      order: 3,
      border: "clamp" as const,
      constant_value: 0,
      structuring_element: "square" as const,
    };
    invokeMock.mockResolvedValueOnce({ result_id: "pre-1", image_url: "preprocess:pre-1" });
    const pre = await backend.preprocess(preReq);
    expect(invokeMock).toHaveBeenLastCalledWith("preprocess", { req: preReq });
    expect(pre.image_url).toBe("preprocess:pre-1");

    invokeMock.mockResolvedValueOnce([1, 2, 3]);
    const preUrl = await backend.resolveCropUrl(pre.image_url);
    expect(preUrl.startsWith("blob:")).toBe(true);
    expect(invokeMock).toHaveBeenLastCalledWith("preprocess_image", { resultId: "pre-1" });

    invokeMock.mockResolvedValueOnce({ id: "img-2", filename: "a_median.png", width: 8, height: 8, sha256: "x" });
    await backend.savePreprocess("pre-1");
    expect(invokeMock).toHaveBeenLastCalledWith("preprocess_save", { resultId: "pre-1", req: null });

    const edgesReq = {
      image_id: "img-1",
      smooth_kind: "binomial3" as const,
      subpix: "parabolic_along_normal" as const,
      build_contours: true,
      connectivity: 8 as const,
      min_component_size: 8,
      segment_primitives: true,
      max_line_dev: 1.5,
      max_arc_dev: 1.5,
      min_segment_points: 8,
    };
    invokeMock.mockResolvedValueOnce({ edgel_count: 10 });
    await backend.featuresEdges(edgesReq);
    expect(invokeMock).toHaveBeenLastCalledWith("features_edges", { req: edgesReq });

    const lsdReq = {
      image_id: "img-1",
      downscale_levels: 1,
      pre_smooth: "binomial121" as const,
      ang_th: 22.5,
      density_th: 0.7,
      min_length: 10,
    };
    invokeMock.mockResolvedValueOnce({ segment_count: 2 });
    await backend.featuresLsd(lsdReq);
    expect(invokeMock).toHaveBeenLastCalledWith("features_lsd", { req: lsdReq });

    const segReq = {
      image_id: "img-1",
      mode: "otsu" as const,
      threshold: 128,
      invert: false,
      radius: 15,
      offset: 5,
      max_gap: 12,
      min_area: 10,
      morph_op: "none" as const,
      morph_radius: 1,
      connectivity: 8 as const,
    };
    invokeMock.mockResolvedValueOnce({ result_id: "mask-1", mask_url: "mask:mask-1", blob_count: 1, blobs: [], overlay: [], elapsed_ms: 1 });
    const seg = await backend.featuresSegment(segReq);
    expect(invokeMock).toHaveBeenLastCalledWith("features_segment", { req: segReq });
    invokeMock.mockResolvedValueOnce([7, 8]);
    const maskUrl = await backend.resolveCropUrl(seg.mask_url);
    expect(maskUrl.startsWith("blob:")).toBe(true);
    expect(invokeMock).toHaveBeenLastCalledWith("features_mask_image", { resultId: "mask-1" });

    const laserReq = {
      image_id: "img-1",
      axis: "rows" as const,
      sigma: 1.5,
      min_score: 5.0,
      min_width: 1.0,
      max_width: 15.0,
    };
    invokeMock.mockResolvedValueOnce({ sample_count: 5 });
    await backend.featuresLaser(laserReq);
    expect(invokeMock).toHaveBeenLastCalledWith("features_laser", { req: laserReq });

    const beadReq = {
      image_id: "img-1",
      prior: [
        [16, 96] as [number, number],
        [240, 96] as [number, number],
      ],
      polarity: "light" as const,
      min_width: 6,
      max_width: 40,
      spacing: 4,
      max_offset: 24,
      half_width: 2,
      threshold: 12,
      coupled: true,
      passes: 3,
    };
    invokeMock.mockResolvedValueOnce({ stop: "converged", station_count: 10 });
    await backend.featuresBead(beadReq);
    expect(invokeMock).toHaveBeenLastCalledWith("features_bead", { req: beadReq });

    const scaleReq = {
      image_id: "img-1",
      model_id: "mod-1",
      method: "moments" as const,
      polarity: "bright_on_dark" as const,
      roi: null,
      center: null,
      angle_margin_deg: 45,
      verify: true,
      min_score: 0.6,
      max_matches: 1,
    };
    invokeMock.mockResolvedValueOnce({ scale: 1.25, matches: [] });
    await backend.findScale(scaleReq);
    expect(invokeMock).toHaveBeenLastCalledWith("find_scale", { req: scaleReq });

    const maskedReq = {
      image_ids: ["img-1", "img-2"],
      search_radius: 16,
      min_support: 200,
      min_score: 0.5,
      min_margin: 0.02,
      exclude_roi: null,
      region_check: true,
    };
    invokeMock.mockResolvedValueOnce({ pairs: [], cumulative_x: [0], cumulative_y: [0] });
    await backend.displacementMasked(maskedReq);
    expect(invokeMock).toHaveBeenLastCalledWith("displacement_masked", { req: maskedReq });
  });

  it("recipe operations invoke their commands with the arguments the shell names", async () => {
    invokeMock.mockResolvedValue({ id: "recipe-1" });
    const backend = createTauriBackend();
    const recipe = { name: "plate" } as Parameters<typeof backend.createRecipe>[0];
    const run = { image_ids: ["img-1"], version: 2, overlay: true };

    await backend.listRecipes();
    await backend.createRecipe(recipe);
    await backend.updateRecipe("recipe-1", recipe);
    await backend.renameRecipe("recipe-1", "lid");
    await backend.duplicateRecipe("recipe-1");
    await backend.importRecipe("{}");
    await backend.deleteRecipe("recipe-1");
    await backend.runRecipe("recipe-1", run);
    await backend.checkImage("img-1");
    await backend.saveTextFile("lid-v1.csv", "a\r\n");

    expect(invokeMock.mock.calls).toEqual([
      ["recipes_list"],
      ["recipes_create", { req: recipe }],
      ["recipes_update", { recipeId: "recipe-1", req: recipe }],
      ["recipes_rename", { recipeId: "recipe-1", name: "lid" }],
      ["recipes_duplicate", { recipeId: "recipe-1" }],
      ["recipes_import", { text: "{}" }],
      ["recipes_delete", { recipeId: "recipe-1" }],
      ["recipes_run", { recipeId: "recipe-1", req: run }],
      ["image_check", { imageId: "img-1" }],
      ["text_file_save", { suggestedName: "lid-v1.csv", text: "a\r\n" }],
    ]);
  });
});
