export type SceneId = "plate" | "blobs" | "laser" | "bead" | "matching" | "ellipse" | "upload";

export type RecipeId =
  | "filters"
  | "edges"
  | "blobs"
  | "fit"
  | "caliper"
  | "laser"
  | "bead"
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
  | { kind: "line"; p0: [number, number]; p1: [number, number]; rms: number }
  | {
      kind: "arc";
      cx: number;
      cy: number;
      radius: number;
      start_angle: number;
      end_angle: number;
      rms: number;
    };

export interface EdgesContoursResult {
  edgel_count: number;
  edge_count: number;
  junction_count: number;
  edgels: EdgelDto[];
  polylines: [number, number][][];
  junctions: [number, number][];
  primitives: PrimitiveDto[];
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

export interface CaliperHitDto {
  x: number;
  y: number;
  t: number;
  amplitude: number;
  polarity: "rising" | "falling";
}

export interface CaliperResult {
  corners: [number, number][];
  axis_start: [number, number];
  axis_end: [number, number];
  profile: number[];
  response: number[];
  hits: CaliperHitDto[];
}

export interface LaserSampleDto {
  scan_i: number;
  left: number;
  center: number;
  right: number;
  width: number;
  valid: boolean;
}

export interface LaserResult {
  valid_count: number;
  total_rows: number;
  mean_width: number;
  samples: LaserSampleDto[];
}

export interface BeadStationDto {
  x: number;
  y: number;
  hit: boolean;
  width: number | null;
  left: [number, number] | null;
  right: [number, number] | null;
  reason: string | null;
}

export interface BeadResult {
  support: number;
  longest_gap: number;
  n_used: number;
  center_rms: number | null;
  width_mean: number | null;
  width_std: number | null;
  stations: BeadStationDto[];
}

export interface MatchDto {
  x: number;
  y: number;
  angle_deg: number;
  score: number;
  support: number;
  contour: [number, number][];
}

export interface MatchResult {
  model_points: number;
  roi: [number, number, number, number];
  matches: MatchDto[];
}
