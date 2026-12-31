/**
 * The transport boundary: one `LabBackend` interface, implemented today over HTTP.
 *
 * Every operation the UI needs is named here rather than called ad hoc, so a second
 * implementation — a future `tauriBackend` talking to a bundled sidecar over IPC instead
 * of loopback HTTP — can slot in behind `getBackend()` without the tabs/components
 * changing at all. Nothing outside this file (and `imageUrl`'s `<img src>` consumers)
 * should import `openapi-fetch` or call `fetch` directly.
 *
 * Types are aliases into `generated.ts`, produced from `lab/contract/openapi.json` by
 * `bun run generate:api`. A field the backend renames becomes a type error here.
 */

import createClient from "openapi-fetch";

import { resolveApiBaseUrl } from "./baseUrl";
import { isTauriShell } from "./shell";
import { createTauriBackend } from "./tauriBackend";
import type { components, paths } from "./generated";

type Schemas = components["schemas"];

/**
 * The contract's `ImageOut`, plus the desktop shell's own `path`.
 *
 * A browser upload has no path to report and the FastAPI schema has no such
 * field; an image opened from disk on the desktop does, and a folder view that
 * cannot tell you where a frame came from is missing the one thing a folder
 * view is for. Optional rather than a separate type, so every call site keeps
 * working against one shape.
 */
export type ImageOut = Schemas["ImageOut"] & { path?: string | null };
export type ImageTier = Schemas["Tier"];
export type ModelCreateRequest = Schemas["ModelCreateRequest"];
export type ModelOut = Schemas["ModelOut"];
export type FindRequest = Schemas["FindRequest"];
export type FindResponse = Schemas["FindResponse"];
export type MatchOut = Schemas["MatchOut"];
export type MeasureRequest = Schemas["MeasureRequest"];
export type MeasureResponse = Schemas["MeasureResponse"];
export type MeasureObjectIn = Schemas["MeasureObjectIn"];
export type MeasureObjectResultOut = Schemas["MeasureObjectResultOut"];
export type MeasureConfigIn = Schemas["MeasureConfigIn"];
export type FitConfigIn = Schemas["FitConfigIn"];
export type FixtureIn = Schemas["FixtureIn"];
export type CaliperResultOut = Schemas["CaliperResultOut"];
export type CaliperProfileOut = Schemas["CaliperProfileOut"];
export type EdgeMarkOut = Schemas["EdgeMarkOut"];
export type OverlayPrimitiveOut = Schemas["OverlayPrimitiveOut"];
export type CropSpecIn = Schemas["CropSpecIn"];
export type RectifyRequest = Schemas["RectifyRequest"];
export type RectifyResponse = Schemas["RectifyResponse"];
export type RectifyMatchOut = Schemas["RectifyMatchOut"];
export type Roi = NonNullable<ModelCreateRequest["roi"]>;
export type AngleRange = NonNullable<FindRequest["angle_range"]>;
export type CalibrationOut = Schemas["CalibrationOut"];
export type PlaneIn = Schemas["PlaneIn"];
export type DisplacementRequest = Schemas["DisplacementRequest"];
export type DisplacementResponse = Schemas["DisplacementResponse"];
export type DisplacementPairOut = Schemas["DisplacementPairOut"];
export type MosaicCameraIn = Schemas["MosaicCameraIn"];
export type MosaicGridIn = Schemas["MosaicGridIn"];
export type MosaicRequest = Schemas["MosaicRequest"];
export type MosaicCameraCoverageOut = Schemas["MosaicCameraCoverageOut"];
export type MosaicResponse = Schemas["MosaicResponse"];
export type ContourOut = Schemas["ContourOut"];
export type TeachPreviewRequest = Schemas["TeachPreviewRequest"];
export type TeachPreviewResponse = Schemas["TeachPreviewResponse"];
export type ModelGeometryOut = Schemas["ModelGeometryOut"];
export type SearchTuning = Schemas["SearchTuningIn"];
export type BatchFindRequest = Schemas["BatchFindRequest"];
export type BatchFindItem = Schemas["BatchFindItemOut"];
export type BatchFindResponse = Schemas["BatchFindResponse"];
export type FindRequestFull = FindRequest;

export type PreprocessRequest = Schemas["PreprocessRequest"];
export type PreprocessOp = PreprocessRequest["op"];
export type BorderKind = NonNullable<PreprocessRequest["border"]>;
export type SeShape = NonNullable<PreprocessRequest["structuring_element"]>;
export type PreprocessResponse = Schemas["PreprocessResponse"];
export type PreprocessSaveRequest = Schemas["PreprocessSaveRequest"];

export type EdgesRequest = Schemas["EdgesRequest"];
export type EdgesResponse = Schemas["EdgesResponse"];
export type FeatureContourOut = Schemas["FeatureContourOut"];
export type FeaturePrimitiveOut = Schemas["FeaturePrimitiveOut"];
export type LsdRequest = Schemas["LsdRequest"];
export type LsdResponse = Schemas["LsdResponse"];
export type LineSegmentOut = Schemas["LineSegmentOut"];
export type SegmentRequest = Schemas["SegmentRequest"];
export type SegmentResponse = Schemas["SegmentResponse"];
export type BlobOut = Schemas["BlobOut"];
export type LaserRequest = Schemas["LaserRequest"];
export type LaserResponse = Schemas["LaserResponse"];
export type LaserSampleOut = Schemas["LaserSampleOut"];
export type RibbonRequest = Schemas["RibbonRequest"];
export type RibbonResponse = Schemas["RibbonResponse"];
export type RibbonStationOut = Schemas["RibbonStationOut"];
export type ScaleFindRequest = Schemas["ScaleFindRequest"];
export type ScaleFindResponse = Schemas["ScaleFindResponse"];
export type MaskedTranslationRequest = Schemas["MaskedTranslationRequest"];
export type MaskedTranslationPairOut = Schemas["MaskedTranslationPairOut"];
export type MaskedTranslationResponse = Schemas["MaskedTranslationResponse"];

export type RecipeIn = Schemas["RecipeIn"];
export type Recipe = Schemas["Recipe"];
export type RecipeOut = Schemas["RecipeOut"];
export type RecipeListOut = Schemas["RecipeListOut"];
export type RecipeSearchIn = Schemas["RecipeSearchIn"];
export type RecipeCalibrationIn = Schemas["RecipeCalibrationIn"];
export type RecipeRunRequest = Schemas["RecipeRunRequest"];
export type RecipeRunResponse = Schemas["RecipeRunResponse"];
export type DimensionIn = Schemas["DimensionIn"];
export type DimensionKind = DimensionIn["kind"];
export type DimensionResultOut = Schemas["DimensionResultOut"];
export type ImageLimitsIn = Schemas["ImageLimitsIn"];
export type ImageCheckOut = Schemas["ImageCheckOut"];
export type InspectedFrameOut = Schemas["InspectedFrameOut"];
export type InspectedPartOut = Schemas["InspectedPartOut"];

/** Accepted image extensions shared by HTTP upload and Tauri picker/drop. */
export const ACCEPTED_IMAGE_EXTENSIONS = [
  "png",
  "jpg",
  "jpeg",
  "bmp",
  "tif",
  "tiff",
  "webp",
  "pgm",
  "ppm",
] as const;

/* ---------------------------------------------------------------------------
 * Desktop-only filesystem & event shapes.
 * ------------------------------------------------------------------------ */

/** One image file found by `scanDir`, described without decoding it. */
export interface DirEntry {
  path: string;
  name: string;
  bytes: number;
  width: number;
  height: number;
}

/** A thumbnail finished warming. */
export interface ThumbEvent {
  image_id: string;
  done: number;
  total: number;
}

export interface BatchProgress {
  done: number;
  total: number;
  image_id: string;
  matches: number;
  best_score: number | null;
  elapsed_ms: number;
}

/** A `lab://progress` tick: an operation started, or finished with a duration. */
export interface OpProgress {
  op: string;
  stage: "started" | "finished";
  elapsed_ms: number | null;
}

/** Files dragged over the window by the shell, reported as paths. */
export interface FileDropHandlers {
  /** A drag carrying files entered the window. */
  onEnter: () => void;
  /** It left without dropping. */
  onLeave: () => void;
  /** It was dropped: the paths, unfiltered. */
  onDrop: (paths: string[]) => void;
}

/** The operations every tab/component needs, transport-agnostic. */
export interface LabBackend {
  health(): Promise<{ status: string }>;
  listImages(): Promise<ImageOut[]>;
  /** Copy an image into the lab: the browser's way in, and the desktop's for a bare `File`. */
  uploadImage(file: File): Promise<ImageOut>;
  deleteImage(imageId: string): Promise<void>;
  loadSamples(): Promise<ImageOut[]>;
  /** The image files this transport opens, as an `<input accept>` string. */
  imageAccept(): string;
  imageUrl(imageId: string, tier: ImageTier): Promise<string>;
  listModels(): Promise<ModelOut[]>;
  teachPreview(req: TeachPreviewRequest): Promise<TeachPreviewResponse>;
  teachModel(req: ModelCreateRequest): Promise<ModelOut>;
  deleteModel(modelId: string): Promise<void>;
  /** A model's own points, for drawing what was actually learned. */
  modelGeometry(
    modelId: string,
    level: number,
    frame: "reference" | "model",
  ): Promise<ModelGeometryOut>;
  /** The model's reference image through `rect`, as a loadable URL. */
  modelCropUrl(modelId: string, rect: Roi, pxPerUnit: number): Promise<string>;
  find(req: FindRequestFull): Promise<FindResponse>;
  /** One model over a whole set of frames. */
  batchFind(req: BatchFindRequest): Promise<BatchFindResponse>;
  /** Subscribe to per-image batch progress. Returns an unsubscribe function. */
  onBatchProgress(cb: (p: BatchProgress) => void): () => void;
  /** Subscribe to operation timings. Returns an unsubscribe function. */
  onProgress(cb: (p: OpProgress) => void): () => void;
  measure(req: MeasureRequest): Promise<MeasureResponse>;
  rectify(req: RectifyRequest): Promise<RectifyResponse>;
  rectifyCropUrl(imageId: string, modelId: string, index: number): string;
  resolveCropUrl(key: string): Promise<string>;
  listCalibrations(): Promise<CalibrationOut[]>;
  uploadCalibration(file: File): Promise<CalibrationOut>;
  deleteCalibration(calibrationId: string): Promise<void>;
  displacement(req: DisplacementRequest): Promise<DisplacementResponse>;
  mosaic(req: MosaicRequest): Promise<MosaicResponse>;
  mosaicImageUrl(mosaicId: string, feather: boolean): string;
  mosaicSourceIdUrl(mosaicId: string): string;
  preprocess(req: PreprocessRequest): Promise<PreprocessResponse>;
  savePreprocess(resultId: string, req?: PreprocessSaveRequest): Promise<ImageOut>;
  featuresEdges(req: EdgesRequest): Promise<EdgesResponse>;
  featuresLsd(req: LsdRequest): Promise<LsdResponse>;
  featuresSegment(req: SegmentRequest): Promise<SegmentResponse>;
  featuresLaser(req: LaserRequest): Promise<LaserResponse>;
  featuresRibbon(req: RibbonRequest): Promise<RibbonResponse>;
  findScale(req: ScaleFindRequest): Promise<ScaleFindResponse>;
  displacementMasked(req: MaskedTranslationRequest): Promise<MaskedTranslationResponse>;

  listRecipes(): Promise<RecipeListOut>;
  createRecipe(recipe: RecipeIn): Promise<RecipeOut>;
  /** Store a changed recipe as its next version. */
  updateRecipe(recipeId: string, recipe: RecipeIn): Promise<RecipeOut>;
  renameRecipe(recipeId: string, name: string): Promise<RecipeOut>;
  duplicateRecipe(recipeId: string): Promise<RecipeOut>;
  /** Store the recipe in the text of an exported file. */
  importRecipe(text: string): Promise<RecipeOut>;
  deleteRecipe(recipeId: string): Promise<void>;
  runRecipe(recipeId: string, req: RecipeRunRequest): Promise<RecipeRunResponse>;
  /** Exposure and sharpness of a frame. */
  checkImage(imageId: string): Promise<ImageCheckOut>;
  /** Give the user a text file: a download, or a save dialog. `false` when they cancel. */
  saveTextFile(name: string, text: string): Promise<boolean>;

  // -- desktop filesystem operations ----------------------------------------

  /** Is this shell able to open files and folders from disk by path? */
  canOpenFiles(): boolean;
  /** Native picker; resolves to the chosen paths, or `[]` if cancelled. */
  pickImages(): Promise<string[]>;
  /** Native picker; resolves to the chosen folder, or `null` if cancelled. */
  pickFolder(): Promise<string | null>;
  /** Register images already on disk. No pixels cross the IPC boundary. */
  openImagePaths(paths: string[]): Promise<ImageOut[]>;
  /**
   * Hear files dragged onto the window, by path. Returns an unsubscribe function. The
   * browser's drops arrive as `File`s through the DOM instead, so there this hears nothing.
   */
  onFileDrop(handlers: FileDropHandlers): () => void;
  /** List a folder's image files without decoding any of them. */
  scanDir(dir: string, recursive: boolean): Promise<DirEntry[]>;
  /** Render missing thumbnails ahead of the grid reaching them. */
  prewarmThumbnails(imageIds: string[]): Promise<void>;
  /** Subscribe to thumbnail-warming progress. Returns an unsubscribe function. */
  onThumbReady(cb: (e: ThumbEvent) => void): () => void;
}

/**
 * Turn an openapi-fetch result into a value or an exception.
 *
 * The client returns `{ data, error }` rather than throwing, which is right for a
 * library and wrong for a TanStack Query `queryFn`/`mutationFn` — Query decides between
 * its success and error states by whether the function threw.
 *
 * `T` is asserted rather than inferred from `result.data`: openapi-fetch's `Readable<>`
 * response-typing helper matches a fixed-length tuple with its own `T extends (infer E)[]`
 * array branch and widens it to `E[]`, so a schema tuple like `roi: [number, number,
 * number, number]` comes back typed as plain `number[]`. The JSON on the wire still has
 * exactly four elements — this only re-asserts what `generated.ts` already promised.
 */
function unwrap<T>(result: { data?: unknown; error?: unknown }, what: string): T {
  if (result.error !== undefined || result.data === undefined) {
    throw new Error(describeError(result.error, what));
  }
  return result.data as T;
}

function describeError(error: unknown, what: string): string {
  if (error && typeof error === "object" && "detail" in error) {
    const { detail } = error as { detail?: unknown };
    if (typeof detail === "string") return detail;
    // FastAPI's validation errors are a list of per-field objects; the first one is
    // almost always the one worth showing.
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown };
      if (typeof first?.msg === "string") return first.msg.replace(/^Value error, /, "");
    }
  }
  return `The backend did not return ${what}.`;
}

const httpModelCrops = new Map<string, string>();

function createHttpBackend(): LabBackend {
  const baseUrl = resolveApiBaseUrl();
  const client = createClient<paths>({ baseUrl });
  const progressListeners = new Set<(p: OpProgress) => void>();

  async function timed<T>(op: string, fn: () => Promise<T>): Promise<T> {
    for (const cb of progressListeners) cb({ op, stage: "started", elapsed_ms: null });
    const started = performance.now();
    try {
      return await fn();
    } finally {
      const elapsed_ms = performance.now() - started;
      for (const cb of progressListeners) cb({ op, stage: "finished", elapsed_ms });
    }
  }

  return {
    async health() {
      const res = await client.GET("/api/health");
      return unwrap<{ status: string }>(res, "health status");
    },

    async listImages() {
      const res = await client.GET("/api/images");
      return unwrap<ImageOut[]>(res, "the image list");
    },

    imageAccept: () => ACCEPTED_IMAGE_EXTENSIONS.map((ext) => `.${ext}`).join(","),

    async uploadImage(file: File) {
      return timed("upload", async () => {
        const body = new FormData();
        body.append("file", file);
        const res = await client.POST("/api/images", {
          body: body as unknown as { file: string },
        });
        return unwrap<ImageOut>(res, "the uploaded image");
      });
    },

    async deleteImage(imageId: string) {
      const res = await client.DELETE("/api/images/{image_id}", {
        params: { path: { image_id: imageId } },
      });
      unwrap<unknown>(res, "delete image acknowledgement");
    },

    async loadSamples() {
      return timed("samples", async () => {
        const res = await client.POST("/api/samples");
        return unwrap<ImageOut[]>(res, "sample images");
      });
    },

    imageUrl(imageId: string, tier: ImageTier) {
      return Promise.resolve(`${baseUrl}/api/images/${imageId}/${tier}`);
    },

    async listModels() {
      const res = await client.GET("/api/models");
      return unwrap<ModelOut[]>(res, "the model list");
    },

    async teachPreview(req: TeachPreviewRequest) {
      return timed("teach_preview", async () => {
        const res = await client.POST("/api/models/preview", { body: req });
        return unwrap<TeachPreviewResponse>(res, "teach preview contours");
      });
    },

    async teachModel(req: ModelCreateRequest) {
      return timed("teach", async () => {
        const res = await client.POST("/api/models", { body: req });
        return unwrap<ModelOut>(res, "the taught model");
      });
    },

    async deleteModel(modelId: string) {
      const res = await client.DELETE("/api/models/{model_id}", {
        params: { path: { model_id: modelId } },
      });
      unwrap<unknown>(res, "delete model acknowledgement");
    },

    async modelGeometry(modelId: string, level: number, frame: "reference" | "model") {
      const res = await client.GET("/api/models/{model_id}/geometry", {
        params: { path: { model_id: modelId }, query: { level, frame } },
      });
      return unwrap<ModelGeometryOut>(res, "model geometry");
    },

    async modelCropUrl(modelId: string, rect: Roi, pxPerUnit: number) {
      const key = `${modelId}:${rect.join(",")}:${pxPerUnit}`;
      const cachedUrl = httpModelCrops.get(key);
      if (cachedUrl) return cachedUrl;
      const res = await client.POST("/api/models/{model_id}/crop", {
        params: { path: { model_id: modelId } },
        body: { rect, px_per_unit: pxPerUnit },
        parseAs: "blob",
      });
      const blob = unwrap<Blob>(res, "model crop PNG");
      const url = URL.createObjectURL(blob);
      httpModelCrops.set(key, url);
      return url;
    },

    async find(req: FindRequest) {
      return timed("find", async () => {
        const res = await client.POST("/api/find", { body: req });
        return unwrap<FindResponse>(res, "find results");
      });
    },

    async batchFind(req: BatchFindRequest) {
      return timed("batch_find", async () => {
        const res = await client.POST("/api/find/batch", { body: req });
        return unwrap<BatchFindResponse>(res, "batch find results");
      });
    },

    async measure(req: MeasureRequest) {
      return timed("measure", async () => {
        const res = await client.POST("/api/measure", { body: req });
        return unwrap<MeasureResponse>(res, "measure results");
      });
    },

    async rectify(req: RectifyRequest) {
      return timed("rectify", async () => {
        const res = await client.POST("/api/rectify", { body: req });
        return unwrap<RectifyResponse>(res, "rectify results");
      });
    },

    rectifyCropUrl(imageId: string, modelId: string, index: number) {
      return `${baseUrl}/api/rectify/${imageId}/${modelId}/${index}`;
    },

    resolveCropUrl(key: string) {
      if (key.startsWith("/")) {
        return Promise.resolve(`${baseUrl}${key}`);
      }
      return Promise.resolve(key);
    },

    async listCalibrations() {
      const res = await client.GET("/api/calibration");
      return unwrap<CalibrationOut[]>(res, "the calibration list");
    },

    async uploadCalibration(file: File) {
      const body = new FormData();
      body.append("file", file);
      const res = await client.POST("/api/calibration", {
        body: body as unknown as { file: string },
      });
      return unwrap<CalibrationOut>(res, "the uploaded calibration");
    },

    async deleteCalibration(calibrationId: string) {
      const res = await client.DELETE("/api/calibration/{calibration_id}", {
        params: { path: { calibration_id: calibrationId } },
      });
      unwrap<unknown>(res, "delete calibration acknowledgement");
    },

    async displacement(req: DisplacementRequest) {
      return timed("displacement", async () => {
        const res = await client.POST("/api/displacement", { body: req });
        return unwrap<DisplacementResponse>(res, "displacement results");
      });
    },

    async mosaic(req: MosaicRequest) {
      return timed("mosaic", async () => {
        const res = await client.POST("/api/mosaic", { body: req });
        return unwrap<MosaicResponse>(res, "mosaic results");
      });
    },

    mosaicImageUrl(mosaicId: string, feather: boolean) {
      return `${baseUrl}/api/mosaic/${mosaicId}/image${feather ? "?feather=true" : ""}`;
    },

    mosaicSourceIdUrl(mosaicId: string) {
      return `${baseUrl}/api/mosaic/${mosaicId}/source_id`;
    },

    async preprocess(req: PreprocessRequest) {
      return timed("preprocess", async () => {
        const res = await client.POST("/api/preprocess", { body: req });
        const data = unwrap<PreprocessResponse>(res, "preprocess result");
        return {
          ...data,
          image_url: data.image_url.startsWith("/") ? `${baseUrl}${data.image_url}` : data.image_url,
        };
      });
    },

    async savePreprocess(resultId: string, req?: PreprocessSaveRequest) {
      const res = await client.POST("/api/preprocess/{result_id}/save", {
        params: { path: { result_id: resultId } },
        body: req ?? {},
      });
      return unwrap<ImageOut>(res, "saved preprocessed image");
    },

    async featuresEdges(req: EdgesRequest) {
      return timed("edges", async () => {
        const res = await client.POST("/api/features/edges", { body: req });
        return unwrap<EdgesResponse>(res, "edge & contour features");
      });
    },

    async featuresLsd(req: LsdRequest) {
      return timed("lsd", async () => {
        const res = await client.POST("/api/features/lsd", { body: req });
        return unwrap<LsdResponse>(res, "line segments");
      });
    },

    async featuresSegment(req: SegmentRequest) {
      return timed("segment", async () => {
        const res = await client.POST("/api/features/segment", { body: req });
        const data = unwrap<SegmentResponse>(res, "segmentation & blobs");
        return {
          ...data,
          mask_url: data.mask_url.startsWith("/") ? `${baseUrl}${data.mask_url}` : data.mask_url,
        };
      });
    },

    async featuresLaser(req: LaserRequest) {
      return timed("laser", async () => {
        const res = await client.POST("/api/features/laser", { body: req });
        return unwrap<LaserResponse>(res, "laser stripe");
      });
    },

    async featuresRibbon(req: RibbonRequest) {
      return timed("ribbon", async () => {
        const res = await client.POST("/api/features/ribbon", { body: req });
        return unwrap<RibbonResponse>(res, "ribbon track");
      });
    },

    async findScale(req: ScaleFindRequest) {
      return timed("find_scale", async () => {
        const res = await client.POST("/api/find/scale", { body: req });
        return unwrap<ScaleFindResponse>(res, "scale-invariant find results");
      });
    },

    async displacementMasked(req: MaskedTranslationRequest) {
      return timed("displacement_masked", async () => {
        const res = await client.POST("/api/displacement/masked", { body: req });
        return unwrap<MaskedTranslationResponse>(res, "masked translation registration");
      });
    },

    async listRecipes() {
      const res = await client.GET("/api/recipes");
      return unwrap<RecipeListOut>(res, "the recipe list");
    },

    async createRecipe(recipe: RecipeIn) {
      const res = await client.POST("/api/recipes", { body: recipe });
      return unwrap<RecipeOut>(res, "the stored recipe");
    },

    async updateRecipe(recipeId: string, recipe: RecipeIn) {
      const res = await client.PUT("/api/recipes/{recipe_id}", { params: { path: { recipe_id: recipeId } }, body: recipe });
      return unwrap<RecipeOut>(res, "the stored recipe");
    },

    async renameRecipe(recipeId: string, name: string) {
      const res = await client.POST("/api/recipes/{recipe_id}/rename", { params: { path: { recipe_id: recipeId } }, body: { name } });
      return unwrap<RecipeOut>(res, "the renamed recipe");
    },

    async duplicateRecipe(recipeId: string) {
      const res = await client.POST("/api/recipes/{recipe_id}/duplicate", { params: { path: { recipe_id: recipeId } } });
      return unwrap<RecipeOut>(res, "the copied recipe");
    },

    async importRecipe(text: string) {
      const res = await client.POST("/api/recipes/import", { body: { text } });
      return unwrap<RecipeOut>(res, "the imported recipe");
    },

    async deleteRecipe(recipeId: string) {
      const res = await client.DELETE("/api/recipes/{recipe_id}", { params: { path: { recipe_id: recipeId } } });
      unwrap<unknown>(res, "delete recipe acknowledgement");
    },

    async runRecipe(recipeId: string, req: RecipeRunRequest) {
      const res = await client.POST("/api/recipes/{recipe_id}/run", { params: { path: { recipe_id: recipeId } }, body: req });
      return unwrap<RecipeRunResponse>(res, "inspection results");
    },

    async checkImage(imageId: string) {
      const res = await client.GET("/api/images/{image_id}/check", { params: { path: { image_id: imageId } } });
      return unwrap<ImageCheckOut>(res, "the image check");
    },

    saveTextFile(name: string, text: string) {
      const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = name;
      link.click();
      // The browser reads the blob after the click returns.
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
      return Promise.resolve(true);
    },

    // -- desktop filesystem-only operations ------------------------------------

    canOpenFiles: () => false,
    pickImages: () => unsupported("Opening files from disk"),
    pickFolder: () => unsupported("Opening a folder"),
    openImagePaths: () => unsupported("Opening images by path"),
    onFileDrop: () => () => {},
    scanDir: () => unsupported("Scanning a folder"),
    prewarmThumbnails: async () => {},
    onThumbReady: () => () => {},
    onBatchProgress: () => () => {},
    onProgress(cb: (p: OpProgress) => void) {
      progressListeners.add(cb);
      return () => {
        progressListeners.delete(cb);
      };
    },
  };
}

function unsupported(feature: string): never {
  throw new Error(`${feature} needs the desktop app (see lab/README.md).`);
}

let cached: LabBackend | undefined;

/**
 * The backend for this session.
 *
 * `isTauriShell()` (`shell.ts`) detects the Tauri webview via `@tauri-apps/api`'s own
 * `isTauri()` — nothing injected, nothing to configure. Every call site goes through
 * `LabBackend`, so this is the only place that chooses a transport; `tabs/`,
 * `components/`, and `transforms.ts` are unaffected either way.
 */
export function getBackend(): LabBackend {
  if (!cached) {
    cached = isTauriShell() ? createTauriBackend() : createHttpBackend();
  }
  return cached;
}
