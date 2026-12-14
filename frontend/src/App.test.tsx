import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

const CLASSES = { "0": "longitudinal_crack", "1": "transverse_crack", "2": "alligator_crack", "3": "pothole" };
const MODEL = {
  file: "model.onnx",
  experiment: "colab_E2_yolo11n_dev50_640_continue",
  sha256: "abcdef0123456789".repeat(4),
  imgsz: 640,
  classes: CLASSES,
  defaults: { conf: 0.25, iou: 0.7, max_det: 300 },
  limits: { max_upload_mb: 10, max_pixels: 40_000_000 },
  card: { validation: { mAP50: 0.4768, "mAP50-95": 0.2144 }, source: { best_epoch: 16 } },
};
const PREDICTION = {
  image: { filename: "road.jpg", width: 1280, height: 720 },
  detections: [
    { box: [100, 200, 300, 260], class_id: 3, class_name: "pothole", confidence: 0.91 },
    { box: [400, 100, 420, 600], class_id: 0, class_name: "longitudinal_crack", confidence: 0.42 },
    { box: [500, 300, 700, 320], class_id: 1, class_name: "transverse_crack", confidence: 0.12 },
  ],
  counts: {},
  thresholds: { conf: 0.05, iou: 0.7, max_det: 300 },
  model: { experiment: MODEL.experiment, sha256: MODEL.sha256 },
  timing_ms: { decode: 9.1, inference: 84.6 },
};

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

function service(routes: Record<string, () => Response | Promise<Response>>) {
  const fetch = vi.fn(async (url: string) => {
    const path = url.replace(/^\/api/, "").split("?")[0];
    const route = routes[path];
    if (!route) throw new TypeError("Failed to fetch");
    return route();
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

beforeEach(() => {
  vi.unstubAllGlobals();
  URL.createObjectURL = vi.fn(() => "blob:photo");
  URL.revokeObjectURL = vi.fn();
});

describe("dashboard", () => {
  it("explains why nothing can be inspected when no model is loaded", async () => {
    service({
      "/health": () => json(200, { status: "ok", version: "1", model_loaded: false, model_error: "no model configured: set ROADVISION_SERVE_MODEL" }),
    });
    render(<App />);
    expect(await screen.findByText("No model is loaded")).toBeInTheDocument();
    expect(screen.getByText(/set ROADVISION_SERVE_MODEL/)).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("No model loaded");
    expect(screen.queryByText("Choose photo")).not.toBeInTheDocument();
  });

  it("says so when the service is down, and checks again on request", async () => {
    const fetch = service({});
    render(<App />);
    expect(await screen.findByText("The inference service did not answer")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Check again" }));
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("inspects a photo, lists the damage and filters it with the slider", async () => {
    const fetch = service({
      "/health": () => json(200, { status: "ok", version: "1", model_loaded: true, model_error: null }),
      "/model": () => json(200, MODEL),
      "/predict": () => json(200, PREDICTION),
    });
    render(<App />);
    expect(await screen.findByText("Choose photo")).toBeInTheDocument();
    expect(screen.getByText("colab_E2_yolo11n_dev50_640_continue")).toBeInTheDocument();
    expect(screen.getByText("0.477")).toBeInTheDocument();
    expect(screen.getByText("Best epoch").nextSibling).toHaveTextContent("16");

    await userEvent.upload(screen.getByTestId("file-input"), new File(["jpeg"], "road.jpg", { type: "image/jpeg" }));
    expect(await screen.findByText("Inspected in 85 ms")).toBeInTheDocument();
    const predictCall = fetch.mock.calls.find(([url]) => String(url).startsWith("/api/predict"));
    expect(predictCall?.[0]).toBe("/api/predict?conf=0.05");

    // default 25%: the 12% transverse crack is hidden
    const list = screen.getByRole("list", { name: "Damage found" });
    expect(within(list).getAllByRole("button")).toHaveLength(2);
    expect(screen.getByLabelText("2 damage areas marked")).toBeInTheDocument();
    const tally = screen.getByRole("list", { name: "Count by type" });
    expect(within(tally).getByText("Pothole").closest("li")).toHaveTextContent("1");
    expect(within(tally).getByText("Alligator crack").closest("li")).toHaveTextContent("0");

    fireEvent.change(screen.getByRole("slider"), { target: { value: "0.1" } });
    expect(within(screen.getByRole("list", { name: "Damage found" })).getAllByRole("button")).toHaveLength(3);
    fireEvent.change(screen.getByRole("slider"), { target: { value: "0.95" } });
    expect(screen.getByText(/Nothing found at 95% or more/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Inspect another photo" }));
    expect(screen.getByText("Choose photo")).toBeInTheDocument();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:photo");
  });

  it("refuses files that are not photos before uploading them", async () => {
    const fetch = service({
      "/health": () => json(200, { status: "ok", version: "1", model_loaded: true, model_error: null }),
      "/model": () => json(200, MODEL),
    });
    render(<App />);
    await screen.findByText("Choose photo");
    await userEvent.upload(screen.getByTestId("file-input"), new File(["%PDF"], "report.pdf", { type: "application/pdf" }), {
      applyAccept: false,
    });
    expect(screen.getByRole("alert")).toHaveTextContent("report.pdf is not a photo the model can read");
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/predict"))).toBe(false);
  });

  it("shows the service's reason when a photo is refused", async () => {
    service({
      "/health": () => json(200, { status: "ok", version: "1", model_loaded: true, model_error: null }),
      "/model": () => json(200, MODEL),
      "/predict": () => json(413, { detail: "image is 9000x9000; at most 40,000,000 pixels" }),
    });
    render(<App />);
    await screen.findByText("Choose photo");
    await userEvent.upload(screen.getByTestId("file-input"), new File(["jpeg"], "huge.jpg", { type: "image/jpeg" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("image is 9000x9000; at most 40,000,000 pixels");
  });
});
