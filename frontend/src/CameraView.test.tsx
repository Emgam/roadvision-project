import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

// jsdom has no camera, no video decoding and no canvas: the frame grabber is replaced.
vi.mock("./camera", async (original) => ({
  ...(await original<typeof import("./camera")>()),
  grabFrame: vi.fn(async () => ({
    file: new File(["jpeg"], "webcam.jpg", { type: "image/jpeg" }),
    width: 640,
    height: 360,
  })),
}));

const MODEL = {
  file: "model.onnx",
  experiment: "colab_E2_yolo11n_dev50_640_continue",
  sha256: "ab".repeat(32),
  imgsz: 640,
  classes: { "0": "longitudinal_crack", "1": "transverse_crack", "2": "alligator_crack", "3": "pothole" },
  defaults: { conf: 0.25, iou: 0.7, max_det: 300 },
  limits: { max_upload_mb: 10, max_pixels: 40_000_000 },
  card: null,
};
const FRAME = {
  image: { filename: "webcam.jpg", width: 640, height: 360 },
  detections: [
    { box: [100, 200, 220, 260], class_id: 3, class_name: "pothole", confidence: 0.81 },
    { box: [300, 50, 310, 340], class_id: 0, class_name: "longitudinal_crack", confidence: 0.1 },
  ],
  counts: {},
  thresholds: { conf: 0.05, iou: 0.7, max_det: 300 },
  model: { experiment: MODEL.experiment, sha256: MODEL.sha256 },
  timing_ms: { decode: 2, inference: 60 },
};

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
// Answers arrive on a timer, as over a network, so the frame loop yields between frames.
const later = (body: unknown, status = 200) =>
  new Promise<Response>((resolve) => setTimeout(() => resolve(json(body, status)), 5));

let predictStatus = 200;
const track = { stop: vi.fn() };
const getUserMedia = vi.fn();

beforeEach(() => {
  predictStatus = 200;
  track.stop.mockClear();
  getUserMedia.mockReset().mockResolvedValue({ getTracks: () => [track] });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
  HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const path = url.replace(/^\/api/, "").split("?")[0];
      if (path === "/health") return json({ status: "ok", version: "1", model_loaded: true, model_error: null });
      if (path === "/model") return json(MODEL);
      if (path === "/predict")
        return predictStatus === 200 ? later(FRAME) : later({ detail: "no model configured" }, predictStatus);
      throw new TypeError("Failed to fetch");
    }),
  );
});

afterEach(() => vi.unstubAllGlobals());

async function openCamera() {
  render(<App />);
  await userEvent.click(await screen.findByRole("button", { name: "Camera" }));
  await userEvent.click(screen.getByRole("button", { name: "Start camera" }));
}

describe("camera mode", () => {
  it("streams frames to the API and draws the boxes live", async () => {
    await openCamera();
    expect(getUserMedia).toHaveBeenCalledWith(
      expect.objectContaining({ video: expect.objectContaining({ facingMode: "environment" }), audio: false }),
    );
    expect(await screen.findByText(/frames\/s/)).toBeInTheDocument();
    // default threshold 25%: the 10% crack is hidden, the pothole is drawn and listed
    expect(screen.getByLabelText("1 damage area marked")).toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Damage found" });
    expect(within(list).getByText("Pothole")).toBeInTheDocument();
    const calls = (fetch as unknown as { mock: { calls: string[][] } }).mock.calls;
    expect(calls.filter(([url]) => url.startsWith("/api/predict?conf=0.05")).length).toBeGreaterThan(0);

    await userEvent.click(screen.getByRole("button", { name: "Stop camera" }));
    expect(track.stop).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Start camera" })).toBeInTheDocument();
  });

  it("releases the camera when switching back to photos", async () => {
    await openCamera();
    await screen.findByText(/frames\/s/);
    await userEvent.click(screen.getByRole("button", { name: "Photo" }));
    expect(track.stop).toHaveBeenCalled();
    expect(screen.getByText("Choose photo")).toBeInTheDocument();
  });

  it("says why when the browser refuses the camera", async () => {
    getUserMedia.mockRejectedValue(new DOMException("denied", "NotAllowedError"));
    await openCamera();
    expect(await screen.findByRole("alert")).toHaveTextContent("Camera access was refused");
  });

  it("stops and explains when the API refuses a frame", async () => {
    predictStatus = 503;
    await openCamera();
    expect(await screen.findByRole("alert")).toHaveTextContent("no model configured");
    expect(track.stop).toHaveBeenCalled();
  });

  it("needs a secure page", async () => {
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: undefined });
    await openCamera();
    expect(await screen.findByRole("alert")).toHaveTextContent("secure page");
  });
});
