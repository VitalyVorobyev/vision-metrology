export type SceneId = "plate" | "blobs" | "laser" | "ribbon" | "matching" | "ellipse" | "upload";

export type RecipeId =
  | "filters"
  | "edges"
  | "blobs"
  | "fit"
  | "caliper"
  | "laser"
  | "ribbon"
  | "matching";

export interface ScenePayload {
  width: number;
  height: number;
  pixels: number[];
  roi: [number, number, number, number];
  caliper: [number, number, number, number, number];
  prior: [number, number][];
}

export interface EdgelDto {
  x: number;
  y: number;
  nx: number;
  ny: number;
  strength: number;
}

export type PrimitiveDto =
  | { kind: "line"; polyline: number; p0: [number, number]; p1: [number, number]; rms: number; max_dev: number }
  | {
      kind: "arc";
      polyline: number;
      cx: number;
      cy: number;
      radius: number;
      start_angle: number;
      sweep_angle: number;
      p0: [number, number];
      p1: [number, number];
      rms: number;
      max_dev: number;
    };

export interface EdgesContoursResult {
  edgel_count: number;
  edgels: EdgelDto[];
  polylines: [number, number][][];
  junctions: [number, number][];
  primitives: PrimitiveDto[];
  unexplained: { polyline: number; reason: string; points: [number, number][] }[];
}

export interface BlobDto {
  label: number;
  pixel_count: number;
  centroid: [number, number];
  semi_major: number;
  semi_minor: number;
  orientation: number;
  elongation: number;
  perimeter: number;
  circularity: number;
  solidity: number;
  rectangularity: number;
  convex_hull: [number, number][];
  min_area_rect_corners: [number, number][];
}

export interface BlobsResult {
  threshold_used: number;
  mask_pixels: number[];
  blobs: BlobDto[];
}

export type FitShapeModel =
  | { shape: "circle"; cx: number; cy: number; radius: number }
  | { shape: "ellipse"; cx: number; cy: number; a: number; b: number; angle: number }
  | { shape: "line"; nx: number; ny: number; d: number; p0: [number, number]; p1: [number, number] };

export interface FitResult {
  total_edgels: number;
  n_used: number;
  rms: number;
  max_dev: number;
  model: FitShapeModel | null;
  points: [number, number][];
  inlier_flags: boolean[];
}

export interface CaliperEdgeDto {
  x: number;
  y: number;
  distance: number;
  amplitude: number;
  polarity: "rising" | "falling";
}

export interface CaliperResult {
  corners: [number, number][];
  edges: CaliperEdgeDto[];
  pairs: { first: CaliperEdgeDto; second: CaliperEdgeDto; center: [number, number]; width: number }[];
  rejected: string | null;
  profile: number[];
  response: number[];
  profile_spacing: number;
}

export interface LaserSampleDto {
  scan: number;
  left: number | null;
  center: number | null;
  right: number | null;
  width: number | null;
  score: number | null;
  valid: boolean;
}

export interface LaserResult {
  axis: "rows" | "columns";
  scan_count: number;
  valid_count: number;
  mean_width: number | null;
  samples: LaserSampleDto[];
}

export interface RibbonStationDto {
  x: number;
  y: number;
  hit: boolean;
  width: number | null;
  left: [number, number] | null;
  right: [number, number] | null;
  reason: string | null;
}

export interface RibbonResult {
  support: number;
  longest_gap: number;
  n_used: number;
  center_rms: number | null;
  width_mean: number | null;
  width_std: number | null;
  stations: RibbonStationDto[];
}

export interface MatchDto {
  x: number;
  y: number;
  /** Radians. */
  angle: number;
  scale?: number;
  score: number;
  support: number;
  contour: [number, number][];
}

export interface ShapeMatchOutput {
  model: { points: number; origin: [number, number] };
  matches: MatchDto[];
}

/** The tool's output plus the region it was taught from, for drawing. */
export interface MatchResult extends ShapeMatchOutput {
  roi: [number, number, number, number];
}
