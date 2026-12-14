import { describe, expect, it } from "vitest";
import { cameraError, frameSize } from "./camera";

describe("camera helpers", () => {
  it("sends frames at most the model's input size on their longer side", () => {
    expect(frameSize(1280, 720, 640)).toEqual({ width: 640, height: 360 });
    expect(frameSize(720, 1280, 640)).toEqual({ width: 360, height: 640 });
    expect(frameSize(320, 240, 640)).toEqual({ width: 320, height: 240 });
  });

  it("explains why the camera did not start", () => {
    expect(cameraError(new DOMException("", "NotAllowedError"))).toMatch(/refused/);
    expect(cameraError(new DOMException("", "NotFoundError"))).toMatch(/No camera/);
    expect(cameraError(new DOMException("", "NotReadableError"))).toMatch(/in use/);
    expect(cameraError(new Error("boom"))).toBe("boom");
  });
});
