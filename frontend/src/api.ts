// Client for roadvision-serve (src/roadvision/serve/app.py). Same-origin by default:
// the dev server and nginx forward /api/* to the service.

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "/api";

export interface Health {
  status: string;
  version: string;
  model_loaded: boolean;
  model_error: string | null;
}

export interface ModelCard {
  experiment?: { id?: string; name?: string } | string;
  bytes?: number;
  opset?: number;
  validation?: Record<string, number | null> | null;
  whole_image?: Record<string, Record<string, number | null>> | null;
  source?: { best_epoch?: number | null; mlflow_run_id?: string | null; git_commit?: string | null };
  [key: string]: unknown;
}

export interface ModelInfo {
  file: string;
  experiment: string;
  sha256: string;
  imgsz: number;
  classes: Record<string, string>;
  defaults: { conf: number; iou: number; max_det: number };
  limits: { max_upload_mb: number; max_pixels: number };
  card: ModelCard | null;
}

export interface Detection {
  box: [number, number, number, number];
  class_id: number;
  class_name: string;
  confidence: number;
}

export interface Prediction {
  image: { filename: string | null; width: number; height: number };
  detections: Detection[];
  counts: Record<string, number>;
  thresholds: { conf: number; iou: number; max_det: number };
  model: { experiment: string; sha256: string };
  timing_ms: { decode: number; inference: number };
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// FastAPI answers {"detail": "..."} for errors it raises and {"detail": [{msg, loc}]} for
// rejected parameters.
function describe(detail: unknown, status: number): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const field = Array.isArray(item?.loc) ? item.loc[item.loc.length - 1] : undefined;
        return field ? `${field}: ${item?.msg}` : String(item?.msg ?? "");
      })
      .filter(Boolean);
    if (messages.length) return messages.join("; ");
  }
  return `the service answered HTTP ${status}`;
}

async function call<T>(path: string, init?: RequestInit, base = API_BASE): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${base}${path}`, init);
  } catch {
    throw new ApiError(`The inference service at ${base} did not answer. Is roadvision-serve running?`, 0);
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail;
    throw new ApiError(describe(detail, response.status), response.status);
  }
  return body as T;
}

export const getHealth = (base?: string) => call<Health>("/health", undefined, base);
export const getModel = (base?: string) => call<ModelInfo>("/model", undefined, base);

export function predict(file: File, conf: number, base?: string): Promise<Prediction> {
  const form = new FormData();
  form.append("file", file, file.name);
  return call<Prediction>(`/predict?conf=${conf}`, { method: "POST", body: form }, base);
}
