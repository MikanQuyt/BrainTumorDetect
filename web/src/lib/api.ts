import type {
  AnalyzeResponse,
  DemoSample,
  InspectResponse,
  PresetsResponse,
} from "./types";

interface ApiErrorPayload {
  ok: false;
  error_code: string;
  error_message: string;
  warnings?: string[];
}

export class ApiClientError extends Error {
  code: string;
  warnings: string[];
  status: number;

  constructor(code: string, message: string, status: number, warnings: string[] = []) {
    super(message);
    this.name = "ApiClientError";
    this.code = code;
    this.status = status;
    this.warnings = warnings;
  }
}

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
  let body: unknown = null;
  try {
    body = await resp.json();
  } catch {
    throw new ApiClientError(
      "INVALID_RESPONSE",
      `Máy chủ trả về phản hồi không hợp lệ (HTTP ${resp.status}).`,
      resp.status
    );
  }
  if (!resp.ok || (body && typeof body === "object" && "ok" in body && (body as { ok: boolean }).ok === false)) {
    const err = (body && typeof body === "object" ? body : {}) as Partial<ApiErrorPayload> & {
      detail?: Partial<ApiErrorPayload>;
    };
    const detail = err.detail ?? err;
    throw new ApiClientError(
      detail.error_code || "API_ERROR",
      detail.error_message || `Không thể xử lý yêu cầu (HTTP ${resp.status}).`,
      resp.status,
      Array.isArray(detail.warnings) ? detail.warnings : []
    );
  }
  return body as T;
}

async function fetchSampleAsFile(sample: DemoSample, signal?: AbortSignal): Promise<File> {
  const resp = await fetch(sample.image_url, { signal });
  if (!resp.ok) {
    throw new ApiClientError(
      "SAMPLE_UNAVAILABLE",
      `Không thể tải ảnh mẫu ${sample.filename}.`,
      resp.status
    );
  }
  const blob = await resp.blob();
  return new File([blob], sample.filename, { type: blob.type || "image/png" });
}

export async function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  const resp = await fetch("/api/presets", { signal, cache: "no-store" });
  return parseJsonOrThrow<PresetsResponse>(resp);
}

export async function inspectMri(
  source: File | DemoSample,
  signal?: AbortSignal
): Promise<InspectResponse> {
  const file = source instanceof File ? source : await fetchSampleAsFile(source, signal);
  const form = new FormData();
  form.append("file", file, file.name);
  const resp = await fetch("/api/inspect", {
    method: "POST",
    body: form,
    signal,
  });
  return parseJsonOrThrow<InspectResponse>(resp);
}

export async function analyzeMri(
  params: {
    file?: File | null;
    sampleId?: string | null;
    preset: string;
    dyMm?: string;
    dxMm?: string;
    includeHeatmap?: boolean;
  },
  signal?: AbortSignal
): Promise<AnalyzeResponse> {
  const form = new FormData();
  if (params.file) {
    form.append("file", params.file, params.file.name);
  } else if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  }
  form.append("preset", params.preset);
  if (params.dyMm !== undefined && params.dyMm.trim() !== "") {
    form.append("dy_mm", params.dyMm.trim());
  }
  if (params.dxMm !== undefined && params.dxMm.trim() !== "") {
    form.append("dx_mm", params.dxMm.trim());
  }
  form.append("include_heatmap", params.includeHeatmap === false ? "false" : "true");

  const resp = await fetch("/api/analyze", {
    method: "POST",
    body: form,
    signal,
  });
  return parseJsonOrThrow<AnalyzeResponse>(resp);
}
