import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, getHealth, predict } from "./api";

const reply = (status: number, body: unknown) =>
  vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

afterEach(() => vi.unstubAllGlobals());

describe("api", () => {
  it("posts the photo as multipart form data to /api/predict", async () => {
    const fetch = reply(200, { detections: [] });
    vi.stubGlobal("fetch", fetch);
    await predict(new File(["x"], "road.jpg", { type: "image/jpeg" }), 0.05);
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe("/api/predict?conf=0.05");
    expect(init.method).toBe("POST");
    expect((init.body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("passes on the service's own explanation", async () => {
    vi.stubGlobal("fetch", reply(503, { detail: "no model configured: set ROADVISION_SERVE_MODEL" }));
    await expect(getHealth()).rejects.toEqual(new ApiError("no model configured: set ROADVISION_SERVE_MODEL", 503));
  });

  it("names the rejected parameter", async () => {
    vi.stubGlobal("fetch", reply(422, { detail: [{ loc: ["query", "conf"], msg: "Input should be less than or equal to 1" }] }));
    await expect(getHealth()).rejects.toThrow("conf: Input should be less than or equal to 1");
  });

  it("says when the service is not reachable at all", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const error = (await getHealth().catch((e: unknown) => e)) as ApiError;
    expect(error.status).toBe(0);
    expect(error.message).toMatch(/did not answer/);
  });
});
