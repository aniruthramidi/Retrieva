import type {
  AnswerResponse,
  DocumentInfo,
  Mode,
  SearchResponse,
} from "./types";

/** An error the UI can show as-is, with the HTTP status when there is one. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// Answers wait on an LLM call (60s backend timeout, with retries), so the
// client timeout has to be generous; it exists to avoid hanging forever.
const TIMEOUT_MS = 120_000;

// Empty in dev (Vite proxies /api) and when the backend serves the UI.
// On Vercel set VITE_API_URL=https://<backend>.onrender.com (no trailing /).
const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

function detailMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    // FastAPI validation errors: [{loc: ["body", "query"], msg: "..."}]
    const first = detail[0] as { loc?: unknown[]; msg?: string };
    const field = Array.isArray(first.loc) ? String(first.loc[first.loc.length - 1]) : "";
    if (first.msg) return field ? `${field}: ${first.msg}` : first.msg;
  }
  return `Request failed (${status}).`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  const callerSignal = init?.signal;
  const onCallerAbort = () => controller.abort(callerSignal?.reason);
  callerSignal?.addEventListener("abort", onCallerAbort, { once: true });

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api${path}`, { ...init, signal: controller.signal });
  } catch (error) {
    if (callerSignal?.aborted) throw error;
    if (controller.signal.aborted) {
      throw new ApiError("The request timed out. Please try again.");
    }
    throw new ApiError(
      "Cannot reach the Retrieva server. Check that the backend is running.",
    );
  } finally {
    clearTimeout(timer);
    callerSignal?.removeEventListener("abort", onCallerAbort);
  }

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      // Non-JSON error body: fall through to the status message.
    }
    throw new ApiError(detailMessage(body, response.status), response.status);
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError("The server returned an unreadable response.", response.status);
  }
}

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const listDocuments = () => request<DocumentInfo[]>("/documents");

export function uploadDocument(file: File) {
  const form = new FormData();
  form.append("file", file);
  return request<DocumentInfo>("/documents", { method: "POST", body: form });
}

export const deleteDocument = (id: string) =>
  request<unknown>(`/documents/${id}`, { method: "DELETE" });

export const search = (
  query: string,
  mode: Mode,
  documentId: string | null,
) =>
  request<SearchResponse>(
    "/search",
    post({ query, mode, document_id: documentId }),
  );

export const ask = (
  question: string,
  mode: Mode,
  documentId: string | null,
) =>
  request<AnswerResponse>(
    "/answer",
    post({ question, mode, document_id: documentId }),
  );
