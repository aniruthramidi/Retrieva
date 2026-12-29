import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, ask, listDocuments } from "./api";

function json(body: unknown, status = 200) {
  return Promise.resolve(
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    }),
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("returns parsed JSON on success", async () => {
    vi.stubGlobal("fetch", vi.fn(() => json([{ document_id: "d1" }])));
    await expect(listDocuments()).resolves.toEqual([{ document_id: "d1" }]);
  });

  it("surfaces the server's detail message and status", async () => {
    vi.stubGlobal("fetch", vi.fn(() => json({ detail: "File is empty." }, 422)));
    const error = await listDocuments().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).message).toBe("File is empty.");
    expect((error as ApiError).status).toBe(422);
  });

  it("turns FastAPI validation arrays into a readable message", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        json(
          { detail: [{ loc: ["body", "query"], msg: "must not be blank" }] },
          422,
        ),
      ),
    );
    await expect(ask("", "hybrid", null)).rejects.toThrow(
      "query: must not be blank",
    );
  });

  it("handles non-JSON error bodies by status", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(new Response("<html>oops", { status: 500 }))),
    );
    await expect(listDocuments()).rejects.toThrow("Request failed (500).");
  });

  it("explains an unreachable backend instead of 'Failed to fetch'", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(new TypeError("Failed to fetch"))),
    );
    await expect(listDocuments()).rejects.toThrow(/Cannot reach the Retrieva server/);
  });

  it("times out a hung request", async () => {
    vi.useFakeTimers();
    try {
      vi.stubGlobal(
        "fetch",
        vi.fn(
          (_url: string, init?: RequestInit) =>
            new Promise((_resolve, reject) => {
              init?.signal?.addEventListener("abort", () =>
                reject(new DOMException("aborted", "AbortError")),
              );
            }),
        ),
      );
      const pending = listDocuments();
      const assertion = expect(pending).rejects.toThrow(/timed out/);
      await vi.advanceTimersByTimeAsync(120_000);
      await assertion;
    } finally {
      vi.useRealTimers();
    }
  });
});
