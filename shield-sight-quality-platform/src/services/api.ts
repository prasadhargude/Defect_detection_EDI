// Live FastAPI service client for HSS-IAD Industrial Inspection System.

import type {
  ApiInspection,
  CategoryInfo,
  DashboardResponse,
  DatasetResponse,
  ModelsRegistryResponse,
  SystemHealthResponse,
  ValSampleItem,
} from "@/types/inspection";

export const API_BASE = "/api";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) msg = body.detail;
    } catch {
      /* ignore non-json error */
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export interface InspectionQuery {
  search?: string;
  category?: string;
  result?: string;
  operator?: string;
}

export const api = {
  getCategories: (): Promise<CategoryInfo[]> =>
    fetchJson<CategoryInfo[]>(`${API_BASE}/categories`),

  getDashboard: (): Promise<DashboardResponse> =>
    fetchJson<DashboardResponse>(`${API_BASE}/dashboard`),

  getInspections: (q: InspectionQuery = {}): Promise<ApiInspection[]> => {
    const params = new URLSearchParams();
    if (q.search) params.set("search", q.search);
    if (q.category && q.category !== "ALL") params.set("category", q.category);
    if (q.result && q.result !== "ALL") params.set("result", q.result);
    if (q.operator && q.operator !== "ALL") params.set("operator", q.operator);
    const qs = params.toString();
    return fetchJson<ApiInspection[]>(`${API_BASE}/inspections${qs ? `?${qs}` : ""}`);
  },

  getInspection: (id: string): Promise<ApiInspection> =>
    fetchJson<ApiInspection>(`${API_BASE}/inspections/${encodeURIComponent(id)}`),

  inspectImage: (formData: FormData): Promise<ApiInspection> =>
    fetchJson<ApiInspection>(`${API_BASE}/inspect`, {
      method: "POST",
      body: formData,
    }),

  getSamples: (category?: string): Promise<ValSampleItem[]> => {
    const qs = category && category !== "ALL" ? `?category=${encodeURIComponent(category)}` : "";
    return fetchJson<ValSampleItem[]>(`${API_BASE}/samples${qs}`);
  },

  getModels: (): Promise<ModelsRegistryResponse> =>
    fetchJson<ModelsRegistryResponse>(`${API_BASE}/models`),

  reloadModels: (): Promise<{ ok: boolean } & ModelsRegistryResponse> =>
    fetchJson<{ ok: boolean } & ModelsRegistryResponse>(`${API_BASE}/models/reload`, {
      method: "POST",
    }),

  uploadModelFile: (formData: FormData): Promise<{ ok: boolean; saved_to: string }> =>
    fetchJson<{ ok: boolean; saved_to: string }>(`${API_BASE}/models/upload`, {
      method: "POST",
      body: formData,
    }),

  getDataset: (): Promise<DatasetResponse> =>
    fetchJson<DatasetResponse>(`${API_BASE}/dataset`),

  getReviewQueue: (): Promise<ApiInspection[]> =>
    fetchJson<ApiInspection[]>(`${API_BASE}/review-queue`),

  submitReview: (
    inspectionId: string,
    decision: "NORMAL" | "ANOMALOUS" | "REINSPECT",
    reason: string,
    reviewer: string,
  ): Promise<{
    ok: boolean;
    inspection_id: string;
    original_ai_verdict: string;
    effective_verdict: string;
    review_status: string;
  }> =>
    fetchJson(`${API_BASE}/review/${encodeURIComponent(inspectionId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ inspection_id: inspectionId, decision, reason, reviewer }),
    }),

  getSystemHealth: (): Promise<SystemHealthResponse> =>
    fetchJson<SystemHealthResponse>(`${API_BASE}/system-health`),

  getReports: (category?: string, result?: string): Promise<{ count: number; items: ApiInspection[] }> => {
    const params = new URLSearchParams();
    if (category && category !== "ALL") params.set("category", category);
    if (result && result !== "ALL") params.set("result", result);
    const qs = params.toString();
    return fetchJson(`${API_BASE}/reports${qs ? `?${qs}` : ""}`);
  },
};
