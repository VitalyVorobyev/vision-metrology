import React, { useEffect, useMemo, useRef, useState } from "react";
import { BarChart3, BookOpen, Code2, Home, ImageUp, RotateCcw, SlidersHorizontal, Sparkles } from "lucide-react";
import initWasm, {
  generate_scene_json,
  run_ribbon_json,
  caliper,
  run_edges_contours_json,
  run_filter_bytes,
  run_fit_shape_json,
  laser_stripe,
  run_segment_blobs_json,
  shape_match,
} from "./wasm-pkg/vm_playbook_wasm";
import { Viewport } from "./components/Viewport";
import { Inspector } from "./components/Inspector";
import type {
  RibbonResult,
  BlobsResult,
  CaliperResult,
  EdgesContoursResult,
  FitResult,
  LaserResult,
  MatchResult,
  ShapeMatchOutput,
  RecipeId,
  SceneId,
  ScenePayload,
} from "./types";

const RECIPES: { id: RecipeId; label: string; blurb: string; defaultScene: SceneId }[] = [
  {
    id: "filters",
    label: "1. Filters & Morphology",
    blurb: "Separable box/binomial/Gaussian convolutions, exact O(1)-per-radius median, and van Herk grayscale morphology.",
    defaultScene: "blobs",
  },
  {
    id: "edges",
    label: "2. Edges & Contour Primitives",
    blurb: "Subpixel Scharr edgels -> Zhang-Suen contour graph -> RDP simplification -> lines & circular arcs.",
    defaultScene: "plate",
  },
  {
    id: "blobs",
    label: "3. Segmentation & Blobs",
    blurb: "Otsu / adaptive threshold, binary morphology, connected components, convex hull, and rotating-calipers boxes.",
    defaultScene: "blobs",
  },
  {
    id: "fit",
    label: "4. Robust Shape Fitting",
    blurb: "Taubin/Fitzgibbon initialization + Gauss-Newton refinement of orthogonal distance with Huber, Tukey GNC, and seeded RANSAC.",
    defaultScene: "ellipse",
  },
  {
    id: "caliper",
    label: "5. Interactive 1-D Caliper",
    blurb: "Click the image or tune angle & sigma to inspect cross-averaged 1-D profiles, derivatives, and subpixel hits.",
    defaultScene: "plate",
  },
  {
    id: "laser",
    label: "6. Laser Stripe Extraction",
    blurb: "Row-by-row opposite-polarity DoG edge pairing: subpixel centerlines even across flat-top clipped peaks.",
    defaultScene: "laser",
  },
  {
    id: "ribbon",
    label: "7. Curve-Prior Ribbon Tracking",
    blurb: "Multi-pass normal strips + clearance gating / coupled dynamic programming along a nominal S-curve prior.",
    defaultScene: "ribbon",
  },
  {
    id: "matching",
    label: "8. 360° Shape Matching",
    blurb: "Gradient-orientation template matching invariant to brightness shifts, clutter, and arbitrary rotation.",
    defaultScene: "matching",
  },
];

const SCENES: { id: SceneId; label: string }[] = [
  { id: "plate", label: "Machined Plate" },
  { id: "blobs", label: "Multi-Blob + Ramp" },
  { id: "laser", label: "Clipped Laser Stripe" },
  { id: "ribbon", label: "Ribbon + Gap" },
  { id: "matching", label: "Brackets + Clutter" },
  { id: "ellipse", label: "Tilted Ellipse + Outlier" },
];

export const App: React.FC = () => {
  const [wasmReady, setWasmReady] = useState(false);
  const [sceneId, setSceneId] = useState<SceneId>("plate");
  const [recipe, setRecipe] = useState<RecipeId>("edges");
  const [noiseDn, setNoiseDn] = useState(2.0);
  const [gradDn, setGradDn] = useState(20.0);

  const [imgWidth, setImgWidth] = useState(384);
  const [imgHeight, setImgHeight] = useState(288);
  const [pixels, setPixels] = useState<Uint8Array>(new Uint8Array(384 * 288));
  const [displayPixels, setDisplayPixels] = useState<Uint8Array>(new Uint8Array(384 * 288));
  const [roi, setRoi] = useState<[number, number, number, number]>([34, 84, 104, 84]);
  const [prior, setPrior] = useState<[number, number][]>([]);
  const [elapsedMs, setElapsedMs] = useState(0);

  // Per-recipe parameters
  const [filterOp, setFilterOp] = useState("median");
  const [filterParam, setFilterParam] = useState(2);

  const [smoothBinomial, setSmoothBinomial] = useState(true);
  const [autoHyst, setAutoHyst] = useState(true);
  const [lowThresh, setLowThresh] = useState(12);
  const [highThresh, setHighThresh] = useState(32);
  const [thinContours, setThinContours] = useState(true);
  const [segmentPrimitives, setSegmentPrimitives] = useState(true);
  const [maxLineDev, setMaxLineDev] = useState(0.75);
  const [maxArcDev, setMaxArcDev] = useState(0.75);
  const [cornerDeg, setCornerDeg] = useState(28);

  const [blobMode, setBlobMode] = useState<"otsu" | "adaptive" | "edge_regions">("adaptive");
  const [adaptRadius, setAdaptRadius] = useState(45);
  const [adaptOffset, setAdaptOffset] = useState(12);
  const [morphOp, setMorphOp] = useState("open");
  const [morphRadius, setMorphRadius] = useState(1);
  const [minArea, setMinArea] = useState(150);
  const [showMask, setShowMask] = useState(false);

  const [fitShape, setFitShape] = useState<"circle" | "ellipse" | "line">("ellipse");
  const [fitLoss, setFitLoss] = useState<"none" | "huber" | "tukey">("tukey");
  const [lossParam, setLossParam] = useState(1.5);
  const [useRansac, setUseRansac] = useState(true);
  const [inlierTol, setInlierTol] = useState(1.5);

  const [calCx, setCalCx] = useState(156);
  const [calCy, setCalCy] = useState(144);
  const [calAngle, setCalAngle] = useState(0);
  const [calHalfLen, setCalHalfLen] = useState(34);
  const [calHalfWidth, setCalHalfWidth] = useState(8);
  const [calSigma, setCalSigma] = useState(1.0);
  const [calDeriv, setCalDeriv] = useState<"dog" | "central" | "continuous">("dog");
  const [calPolarity, setCalPolarity] = useState<"any" | "rising" | "falling">("any");
  const [calThreshold, setCalThreshold] = useState(8);

  const [laserMinW, setLaserMinW] = useState(2.0);
  const [laserMaxW, setLaserMaxW] = useState(12.0);
  const [laserSigma, setLaserSigma] = useState(1.1);
  const [laserMedWin, setLaserMedWin] = useState(1);

  const [ribbonMinW, setRibbonMinW] = useState(8.0);
  const [ribbonMaxW, setRibbonMaxW] = useState(20.0);
  const [ribbonSpacing, setRibbonSpacing] = useState(6.0);
  const [ribbonClearance, setRibbonClearance] = useState(4.0);
  const [ribbonCoupled, setRibbonCoupled] = useState(true);

  const [matchMinScore, setMatchMinScore] = useState(0.7);
  const [matchPolarity, setMatchPolarity] = useState<"match" | "ignore_global" | "ignore_local">("match");
  const [matchGreediness, setMatchGreediness] = useState(0.8);

  const [edgesRes, setEdgesRes] = useState<EdgesContoursResult | null>(null);
  const [blobsRes, setBlobsRes] = useState<BlobsResult | null>(null);
  const [fitRes, setFitRes] = useState<FitResult | null>(null);
  const [caliperRes, setCaliperRes] = useState<CaliperResult | null>(null);
  const [laserRes, setLaserRes] = useState<LaserResult | null>(null);
  const [ribbonRes, setRibbonRes] = useState<RibbonResult | null>(null);
  const [matchRes, setMatchRes] = useState<MatchResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    void initWasm().then(() => setWasmReady(true));
  }, []);

  // Load synthetic scene whenever sceneId / noise / gradient changes (except custom uploads).
  useEffect(() => {
    if (!wasmReady || sceneId === "upload") return;
    try {
      const payload = JSON.parse(generate_scene_json(sceneId, noiseDn, gradDn)) as ScenePayload;
      const arr = Uint8Array.from(payload.pixels);
      setImgWidth(payload.width);
      setImgHeight(payload.height);
      setPixels(arr);
      setDisplayPixels(arr);
      setRoi(payload.roi);
      setPrior(payload.prior);
      setCalCx(payload.caliper[0]);
      setCalCy(payload.caliper[1]);
      setCalAngle(payload.caliper[2]);
      setCalHalfLen(payload.caliper[3]);
      setCalHalfWidth(payload.caliper[4]);
      setErrorMsg(null);
    } catch (err) {
      setErrorMsg(String(err));
    }
  }, [wasmReady, sceneId, noiseDn, gradDn]);

  // Execute active recipe whenever inputs or parameters update.
  useEffect(() => {
    if (!wasmReady || pixels.length !== imgWidth * imgHeight || pixels.length === 0) return;
    const t0 = performance.now();
    try {
      setErrorMsg(null);
      if (recipe === "filters") {
        const out = run_filter_bytes(pixels, imgWidth, imgHeight, filterOp, filterParam);
        setDisplayPixels(out);
      } else {
        setDisplayPixels(pixels);
      }
      if (recipe === "edges") {
        const json = run_edges_contours_json(
          pixels,
          imgWidth,
          imgHeight,
          JSON.stringify({
            smoothing: smoothBinomial ? "binomial3" : "none",
            hysteresis: autoHyst
              ? "auto"
              : { manual: { low: Math.min(lowThresh, highThresh), high: Math.max(lowThresh, highThresh) } },
            thin: thinContours,
            min_component_size: 8,
            max_line_dev: maxLineDev,
            max_arc_dev: maxArcDev,
            corner_angle_deg: cornerDeg,
          })
        );
        const res = JSON.parse(json) as EdgesContoursResult;
        setEdgesRes(segmentPrimitives ? res : { ...res, primitives: [] });
      } else if (recipe === "blobs") {
        const json = run_segment_blobs_json(
          pixels,
          imgWidth,
          imgHeight,
          JSON.stringify({
            mode: blobMode,
            adaptive_radius: adaptRadius,
            adaptive_offset: adaptOffset,
            morph_op: morphOp,
            morph_radius: morphRadius,
            min_area: minArea,
          })
        );
        setBlobsRes(JSON.parse(json) as BlobsResult);
      } else if (recipe === "fit") {
        const json = run_fit_shape_json(
          pixels,
          imgWidth,
          imgHeight,
          JSON.stringify({
            shape: fitShape,
            loss: fitLoss,
            loss_param: lossParam,
            use_ransac: useRansac,
            inlier_tol: inlierTol,
            ransac_iters: 150,
            low_thresh: lowThresh,
            high_thresh: highThresh,
          })
        );
        setFitRes(JSON.parse(json) as FitResult);
      } else if (recipe === "caliper") {
        const rad = (calAngle * Math.PI) / 180;
        const dx = calHalfLen * Math.cos(rad);
        const dy = calHalfLen * Math.sin(rad);
        const json = caliper(
          pixels,
          imgWidth,
          imgHeight,
          calCx - dx,
          calCy - dy,
          calCx + dx,
          calCy + dy,
          JSON.stringify({
            half_width: calHalfWidth,
            sigma: calSigma,
            threshold: calThreshold,
            polarity: calPolarity,
            derivative:
              calDeriv === "dog"
                ? "derivative_of_gaussian"
                : calDeriv === "central"
                  ? { smooth_then_central: { radius_px: Math.max(3 * calSigma, 1) } }
                  : "continuous",
          })
        );
        setCaliperRes(JSON.parse(json) as CaliperResult);
      } else if (recipe === "laser") {
        const json = laser_stripe(
          pixels,
          imgWidth,
          imgHeight,
          JSON.stringify({
            min_width: laserMinW,
            max_width: Math.max(laserMaxW, laserMinW + 0.5),
            sigma: laserSigma,
            median_half_window: laserMedWin > 0 ? laserMedWin : null,
          })
        );
        setLaserRes(JSON.parse(json) as LaserResult);
      } else if (recipe === "ribbon") {
        if (prior.length >= 2) {
          const json = run_ribbon_json(
            pixels,
            imgWidth,
            imgHeight,
            JSON.stringify({
              prior,
              light_ribbon: true,
              min_width: ribbonMinW,
              max_width: ribbonMaxW,
              spacing: ribbonSpacing,
              clearance: ribbonClearance,
              coupled: ribbonCoupled,
            })
          );
          setRibbonRes(JSON.parse(json) as RibbonResult);
        } else {
          setRibbonRes(null);
        }
      } else if (recipe === "matching") {
        const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
        const used: [number, number, number, number] = [
          clamp(roi[0], 0, imgWidth - 4),
          clamp(roi[1], 0, imgHeight - 4),
          clamp(roi[2], 8, imgWidth),
          clamp(roi[3], 8, imgHeight),
        ];
        const json = shape_match(
          pixels,
          imgWidth,
          imgHeight,
          ...used,
          JSON.stringify({
            min_score: matchMinScore,
            max_matches: 8,
            polarity: matchPolarity,
            greediness: matchGreediness,
            model_min_contrast: { raw: 12 },
          })
        );
        setMatchRes({ ...(JSON.parse(json) as ShapeMatchOutput), roi: used });
      }
      setElapsedMs(performance.now() - t0);
    } catch (err) {
      setErrorMsg(String(err));
    }
  }, [
    wasmReady,
    pixels,
    imgWidth,
    imgHeight,
    recipe,
    filterOp,
    filterParam,
    smoothBinomial,
    autoHyst,
    lowThresh,
    highThresh,
    thinContours,
    segmentPrimitives,
    maxLineDev,
    maxArcDev,
    cornerDeg,
    blobMode,
    adaptRadius,
    adaptOffset,
    morphOp,
    morphRadius,
    minArea,
    fitShape,
    fitLoss,
    lossParam,
    useRansac,
    inlierTol,
    calCx,
    calCy,
    calAngle,
    calHalfLen,
    calHalfWidth,
    calSigma,
    calDeriv,
    calPolarity,
    calThreshold,
    laserMinW,
    laserMaxW,
    laserSigma,
    laserMedWin,
    prior,
    ribbonMinW,
    ribbonMaxW,
    ribbonSpacing,
    ribbonClearance,
    ribbonCoupled,
    roi,
    matchMinScore,
    matchPolarity,
    matchGreediness,
  ]);

  const activeRecipe = useMemo(() => RECIPES.find((r) => r.id === recipe)!, [recipe]);

  const selectRecipe = (id: RecipeId) => {
    setRecipe(id);
    const info = RECIPES.find((r) => r.id === id);
    if (info && sceneId !== "upload" && info.defaultScene !== sceneId) {
      setSceneId(info.defaultScene);
    }
  };

  const handleUpload = (file: File) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      const scale = Math.min(1, 640 / Math.max(img.width, img.height));
      const w = Math.max(32, Math.round(img.width * scale));
      const h = Math.max(32, Math.round(img.height * scale));
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const gray = new Uint8Array(w * h);
      for (let i = 0; i < w * h; i++) {
        gray[i] = Math.round(0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]);
      }
      setSceneId("upload");
      setImgWidth(w);
      setImgHeight(h);
      setPixels(gray);
      setDisplayPixels(gray);
      setRoi([Math.round(w * 0.15), Math.round(h * 0.15), Math.round(w * 0.35), Math.round(h * 0.35)]);
      setCalCx(Math.round(w * 0.5));
      setCalCy(Math.round(h * 0.5));
      setPrior([
        [w * 0.15, h * 0.5],
        [w * 0.85, h * 0.5],
      ]);
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-5 w-5 text-sky-400" />
            <h1 className="text-base font-bold tracking-tight">
              vision-metrology <span className="font-normal text-sky-400">Playbook</span>
            </h1>
            <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[11px] font-medium text-sky-300">
              Rust WASM
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={sceneId}
              onChange={(e) => setSceneId(e.target.value as SceneId)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 focus:border-sky-500 focus:outline-none"
            >
              {SCENES.map((s) => (
                <option key={s.id} value={s.id}>
                  Scene: {s.label}
                </option>
              ))}
              {sceneId === "upload" && <option value="upload">Scene: Uploaded Image</option>}
            </select>

            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
            >
              <ImageUp className="h-3.5 w-3.5 text-sky-400" />
              Upload Image
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUpload(f);
              }}
            />

            <button
              type="button"
              onClick={() => {
                setNoiseDn(2.0);
                setGradDn(20.0);
                if (sceneId === "upload") setSceneId(activeRecipe.defaultScene);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-slate-300 hover:bg-slate-800"
              title="Reset synthetic perturbation sliders"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>

            <a
              href="../"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-300 hover:border-sky-500 hover:text-sky-300"
            >
              <Home className="h-3.5 w-3.5" />
              Home
            </a>
            <a
              href="../book/"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-300 hover:border-sky-500 hover:text-sky-300"
            >
              <BookOpen className="h-3.5 w-3.5" />
              Book
            </a>
            <a
              href="../api/"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-300 hover:border-sky-500 hover:text-sky-300"
            >
              <Code2 className="h-3.5 w-3.5" />
              Rust API
            </a>
            <a
              href="../performance/"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-300 hover:border-sky-500 hover:text-sky-300"
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Performance
            </a>
          </div>
        </div>
      </header>

      {/* Main layout */}
      <div className="mx-auto grid max-w-7xl grid-cols-1 gap-4 px-4 py-4 lg:grid-cols-12">
        {/* Sidebar: Recipes + Controls */}
        <aside className="space-y-4 lg:col-span-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
            <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Recipes
            </div>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-1">
              {RECIPES.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => selectRecipe(r.id)}
                  className={`rounded-lg px-3 py-2 text-left text-xs font-medium transition ${
                    recipe === r.id
                      ? "border border-sky-500/50 bg-sky-500/15 text-sky-200"
                      : "border border-transparent bg-slate-950/60 text-slate-300 hover:border-slate-700 hover:bg-slate-800/70"
                  }`}
                >
                  {r.label}
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 space-y-3">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Parameters
            </div>
            <p className="text-xs leading-relaxed text-slate-400">{activeRecipe.blurb}</p>

            {sceneId !== "upload" && (
              <div className="space-y-2 border-b border-slate-800 pb-3">
                <Slider label="Scene Noise (DN)" min={0} max={25} step={0.5} value={noiseDn} onChange={setNoiseDn} />
                <Slider label="Lighting Ramp (DN)" min={0} max={90} step={2} value={gradDn} onChange={setGradDn} />
              </div>
            )}

            {recipe === "filters" && (
              <div className="space-y-2.5 text-xs">
                <Select
                  label="Operator"
                  value={filterOp}
                  onChange={setFilterOp}
                  options={[
                    ["original", "Original"],
                    ["box_mean", "box_mean (O(1) radius)"],
                    ["binomial", "binomial (passes 1..4)"],
                    ["gaussian", "gaussian (f32 sigma)"],
                    ["median", "median (exact O(1))"],
                    ["erode_gray", "erode_gray (van Herk)"],
                    ["dilate_gray", "dilate_gray (van Herk)"],
                    ["open_gray", "open_gray"],
                    ["close_gray", "close_gray"],
                    ["morph_gradient", "morph_gradient"],
                    ["top_hat", "top_hat (I - open)"],
                    ["black_hat", "black_hat (close - I)"],
                  ]}
                />
                {filterOp !== "original" && (
                  <Slider
                    label={filterOp === "gaussian" ? "Sigma (px)" : filterOp === "binomial" ? "Passes" : "Radius (px)"}
                    min={filterOp === "gaussian" ? 0.5 : 1}
                    max={filterOp === "binomial" ? 4 : filterOp === "gaussian" ? 8 : 20}
                    step={filterOp === "gaussian" ? 0.25 : 1}
                    value={filterParam}
                    onChange={setFilterParam}
                  />
                )}
              </div>
            )}

            {recipe === "edges" && (
              <div className="space-y-2 text-xs">
                <Toggle label="Binomial3 pre-smooth" checked={smoothBinomial} onChange={setSmoothBinomial} />
                <Toggle label="Auto hysteresis thresholds" checked={autoHyst} onChange={setAutoHyst} />
                {!autoHyst && (
                  <>
                    <Slider label="Low thresh" min={1} max={60} step={1} value={lowThresh} onChange={setLowThresh} />
                    <Slider label="High thresh" min={5} max={100} step={1} value={highThresh} onChange={setHighThresh} />
                  </>
                )}
                <Toggle label="Zhang-Suen thinning" checked={thinContours} onChange={setThinContours} />
                <Toggle label="Segment Line / Arc primitives" checked={segmentPrimitives} onChange={setSegmentPrimitives} />
                {segmentPrimitives && (
                  <>
                    <Slider label="Max line dev (px)" min={0.2} max={3.0} step={0.05} value={maxLineDev} onChange={setMaxLineDev} />
                    <Slider label="Max arc dev (px)" min={0.2} max={3.0} step={0.05} value={maxArcDev} onChange={setMaxArcDev} />
                    <Slider label="Corner angle (deg)" min={10} max={75} step={2} value={cornerDeg} onChange={setCornerDeg} />
                  </>
                )}
              </div>
            )}

            {recipe === "blobs" && (
              <div className="space-y-2 text-xs">
                <Select
                  label="Segmentation Mode"
                  value={blobMode}
                  onChange={(v) => setBlobMode(v as "otsu" | "adaptive" | "edge_regions")}
                  options={[
                    ["adaptive", "adaptive_threshold"],
                    ["otsu", "otsu_threshold"],
                    ["edge_regions", "grow_regions (edgels)"],
                  ]}
                />
                {blobMode === "adaptive" && (
                  <>
                    <Slider label="Adaptive radius (px)" min={5} max={55} step={2} value={adaptRadius} onChange={setAdaptRadius} />
                    <Slider label="Adaptive offset (DN)" min={-20} max={40} step={1} value={adaptOffset} onChange={setAdaptOffset} />
                  </>
                )}
                <Select
                  label="Binary Morph Post-Pass"
                  value={morphOp}
                  onChange={setMorphOp}
                  options={[
                    ["none", "None"],
                    ["open", "open_binary"],
                    ["close", "close_binary"],
                    ["erode", "erode_binary"],
                    ["dilate", "dilate_binary"],
                  ]}
                />
                <Slider label="Morph radius" min={1} max={6} step={1} value={morphRadius} onChange={setMorphRadius} />
                <Slider label="Min area (px)" min={16} max={600} step={16} value={minArea} onChange={setMinArea} />
                <Toggle label="Show binary mask layer" checked={showMask} onChange={setShowMask} />
              </div>
            )}

            {recipe === "fit" && (
              <div className="space-y-2 text-xs">
                <Select
                  label="Geometric Model"
                  value={fitShape}
                  onChange={(v) => setFitShape(v as "circle" | "ellipse" | "line")}
                  options={[
                    ["ellipse", "fit_ellipse (Fitzgibbon + Gauss-Newton)"],
                    ["circle", "fit_circle (Taubin + Gauss-Newton)"],
                    ["line", "fit_line (Orthogonal TLS)"],
                  ]}
                />
                <Select
                  label="IRLS Robust Loss"
                  value={fitLoss}
                  onChange={(v) => setFitLoss(v as "none" | "huber" | "tukey")}
                  options={[
                    ["tukey", "Tukey (annealed)"],
                    ["huber", "Huber"],
                    ["none", "None (L2)"],
                  ]}
                />
                {fitLoss !== "none" && (
                  <Slider label="Loss threshold (px)" min={0.3} max={6.0} step={0.1} value={lossParam} onChange={setLossParam} />
                )}
                <Toggle label="Enable deterministic RANSAC" checked={useRansac} onChange={setUseRansac} />
                {useRansac && (
                  <Slider label="RANSAC inlier tol (px)" min={0.4} max={5.0} step={0.1} value={inlierTol} onChange={setInlierTol} />
                )}
              </div>
            )}

            {recipe === "caliper" && (
              <div className="space-y-2 text-xs">
                <Slider label="Angle (deg)" min={-180} max={180} step={2} value={calAngle} onChange={setCalAngle} />
                <Slider label="Half length (px)" min={10} max={90} step={2} value={calHalfLen} onChange={setCalHalfLen} />
                <Slider label="Half width (px)" min={0} max={24} step={1} value={calHalfWidth} onChange={setCalHalfWidth} />
                <Slider label="Sigma (px)" min={0.6} max={3.5} step={0.1} value={calSigma} onChange={setCalSigma} />
                <Select
                  label="Derivative Mode"
                  value={calDeriv}
                  onChange={(v) => setCalDeriv(v as "dog" | "central" | "continuous")}
                  options={[
                    ["dog", "DerivativeOfGaussian"],
                    ["central", "SmoothThenCentral"],
                    ["continuous", "Continuous (C¹ 2-D DoG)"],
                  ]}
                />
                <Select
                  label="Polarity"
                  value={calPolarity}
                  onChange={(v) => setCalPolarity(v as "any" | "rising" | "falling")}
                  options={[
                    ["any", "Any"],
                    ["rising", "Rising (dark->bright)"],
                    ["falling", "Falling (bright->dark)"],
                  ]}
                />
                <Slider label="Min contrast threshold" min={2} max={45} step={1} value={calThreshold} onChange={setCalThreshold} />
              </div>
            )}

            {recipe === "laser" && (
              <div className="space-y-2 text-xs">
                <Slider label="Min width (px)" min={1} max={10} step={0.5} value={laserMinW} onChange={setLaserMinW} />
                <Slider label="Max width (px)" min={4} max={25} step={0.5} value={laserMaxW} onChange={setLaserMaxW} />
                <Slider label="DoG sigma (px)" min={0.6} max={3.0} step={0.1} value={laserSigma} onChange={setLaserSigma} />
                <Slider label="Median smoothing window" min={0} max={5} step={1} value={laserMedWin} onChange={setLaserMedWin} />
              </div>
            )}

            {recipe === "ribbon" && (
              <div className="space-y-2 text-xs">
                <Slider label="Min width (px)" min={3} max={16} step={0.5} value={ribbonMinW} onChange={setRibbonMinW} />
                <Slider label="Max width (px)" min={10} max={32} step={0.5} value={ribbonMaxW} onChange={setRibbonMaxW} />
                <Slider label="Station spacing (px)" min={3} max={14} step={0.5} value={ribbonSpacing} onChange={setRibbonSpacing} />
                <Slider label="Clearance guard (px)" min={0} max={10} step={0.5} value={ribbonClearance} onChange={setRibbonClearance} />
                <Toggle label="Coupled DP pairing" checked={ribbonCoupled} onChange={setRibbonCoupled} />
              </div>
            )}

            {recipe === "matching" && (
              <div className="space-y-2 text-xs">
                <Slider label="Min score" min={0.35} max={0.95} step={0.05} value={matchMinScore} onChange={setMatchMinScore} />
                <Select
                  label="Polarity"
                  value={matchPolarity}
                  onChange={(v) => setMatchPolarity(v as "match" | "ignore_global" | "ignore_local")}
                  options={[
                    ["match", "Polarity::Match"],
                    ["ignore_global", "IgnoreGlobal"],
                    ["ignore_local", "IgnoreLocal"],
                  ]}
                />
                <Slider label="Greediness" min={0.0} max={1.0} step={0.05} value={matchGreediness} onChange={setMatchGreediness} />
              </div>
            )}
          </div>
        </aside>

        {/* Main Viewport + Inspector */}
        <main className="space-y-4 lg:col-span-8">
          {!wasmReady && (
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-6 text-center text-sm text-slate-400">
              Loading WebAssembly runtime…
            </div>
          )}

          {errorMsg && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
              {errorMsg}
            </div>
          )}

          <Viewport
            width={imgWidth}
            height={imgHeight}
            displayPixels={displayPixels}
            recipe={recipe}
            edgesRes={edgesRes}
            blobsRes={blobsRes}
            fitRes={fitRes}
            caliperRes={caliperRes}
            laserRes={laserRes}
            ribbonRes={ribbonRes}
            matchRes={matchRes}
            showMask={showMask}
            prior={prior}
            onPickPoint={
              recipe === "caliper"
                ? (x, y) => {
                    setCalCx(x);
                    setCalCy(y);
                  }
                : undefined
            }
          />

          <Inspector
            recipe={recipe}
            elapsedMs={elapsedMs}
            edgesRes={edgesRes}
            blobsRes={blobsRes}
            fitRes={fitRes}
            caliperRes={caliperRes}
            laserRes={laserRes}
            ribbonRes={ribbonRes}
            matchRes={matchRes}
          />
        </main>
      </div>
    </div>
  );
};

const Slider: React.FC<{
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}> = ({ label, min, max, step, value, onChange }) => (
  <label className="block space-y-1">
    <div className="flex justify-between text-slate-300">
      <span>{label}</span>
      <span className="font-mono text-sky-300">{value}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="h-1.5 w-full cursor-pointer accent-sky-400"
    />
  </label>
);

const Toggle: React.FC<{
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}> = ({ label, checked, onChange }) => (
  <label className="flex cursor-pointer items-center justify-between py-0.5 text-slate-300">
    <span>{label}</span>
    <input
      type="checkbox"
      checked={checked}
      onChange={(e) => onChange(e.target.checked)}
      className="h-4 w-4 accent-sky-400"
    />
  </label>
);

const Select: React.FC<{
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: [string, string][];
}> = ({ label, value, onChange, options }) => (
  <label className="block space-y-1">
    <span className="text-slate-300">{label}</span>
    <select
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200 focus:border-sky-500 focus:outline-none"
    >
      {options.map(([val, text]) => (
        <option key={val} value={val}>
          {text}
        </option>
      ))}
    </select>
  </label>
);
