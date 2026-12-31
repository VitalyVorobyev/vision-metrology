/** The JSON that `tools/review/server.py` speaks. */

export type Verdict = "good" | "acceptable" | "wrong";
export type SettingValue = string | number | boolean | null;
export type Settings = Record<string, SettingValue>;
/** `[x, y, width, height]` in image pixels; the centre of pixel i is at i. */
export type BoxXywh = [number, number, number, number];

export interface ReviewCase {
  id: string;
  operator: string;
  title: string;
  question: string;
  area: BoxXywh;
  licence: string;
  source: string;
  settings: Settings;
  /** Layers to show at first, instead of the operator's own choice. */
  show: string[] | null;
  /** Gain of the picture on screen, for dark images. */
  gain: number | null;
  private: boolean;
  /** Of the image that the case is about now. */
  sha256: string;
  /** Null when the image cannot be shown; `problem` says why. */
  size: [number, number] | null;
  problem: string | null;
}

export interface Library {
  version: string;
  commit: string | null;
}

export interface Run {
  name: string;
  library: Library;
  date: string;
  cases: string[];
}

export interface ResultLayer {
  id: string;
  label: string;
  shape: "lines" | "points";
  /** Flat `[x0, y0, x1, y1, …]` for a line, `[x, y]` for a point. */
  items: number[][];
  colour: string;
  dashed: boolean;
  visible: boolean;
  /** One value per item under each name. */
  facts: Record<string, SettingValue[]>;
}

export interface Result {
  case: string;
  operator: string;
  library: Library;
  date: string;
  settings: Settings;
  image: { sha256: string };
  layers: ResultLayer[];
  summary: Record<string, SettingValue>;
  ms?: number;
  /** The operator failed with this message; there are no layers. */
  error?: string;
}

export interface Remark {
  id: string;
  kind: "pin" | "box";
  x: number;
  y: number;
  width?: number;
  height?: number;
  category: string | null;
  comment: string;
  /** The nearest result of the run it was made on, as `<layer>:<index>`. */
  nearest: { id: string; distance: number } | null;
  run: string;
  at: string;
}

export interface CaseFeedback {
  verdict: Verdict | null;
  verdict_run: string | null;
  comment: string;
  remarks: Remark[];
}

export type Feedback = Record<string, CaseFeedback>;

export interface ServerState {
  cases: ReviewCase[];
  /** The installed library's first, each group newest first. */
  runs: Run[];
  feedback: Feedback;
  /** The version of each stored feedback, which a save has to name. */
  versions: Record<string, string>;
  categories: string[];
  operators: { id: string; label: string; defaults: Settings }[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly body: unknown,
  ) {
    super(message);
  }
}

/** The feedback that a refused save (409) has to start from. */
export interface Newer {
  feedback: CaseFeedback | null;
  version: string | null;
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    path,
    body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  );
  const data: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const text = data !== null && typeof data === "object" && "error" in data ? String(data.error) : `HTTP ${response.status}`;
    throw new ApiError(text, response.status, data);
  }
  return data as T;
}

const enc = encodeURIComponent;

export const api = {
  state: () => request<ServerState>("/api/state"),
  result: (caseId: string, run: string) => request<Result>(`/api/case/${enc(caseId)}/result/${enc(run)}`),
  save: (caseId: string, feedback: CaseFeedback, base: string | null) =>
    request<{ version: string | null }>("/api/feedback", { case: caseId, feedback, base }),
  rerun: (caseId: string, settings: Settings) => request<{ run: string; runs: Run[] }>("/api/rerun", { case: caseId, settings }),
};

export const imageUrl = (caseId: string) => `/api/case/${enc(caseId)}/image`;
export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
