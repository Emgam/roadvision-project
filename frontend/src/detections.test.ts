import { describe, expect, it } from "vitest";
import type { Detection } from "./api";
import { boxSize, countByClass, displayName, percent, recordedScores, visibleDetections } from "./detections";

const CLASSES = { "0": "longitudinal_crack", "1": "transverse_crack", "2": "alligator_crack", "3": "pothole" };
const det = (class_id: number, confidence: number): Detection => ({
  box: [10, 20, 110, 70],
  class_id,
  class_name: CLASSES[String(class_id) as keyof typeof CLASSES],
  confidence,
});

describe("detections", () => {
  it("keeps boxes at or above the threshold", () => {
    const all = [det(3, 0.9), det(0, 0.25), det(1, 0.2499)];
    expect(visibleDetections(all, 0.25).map((d) => d.confidence)).toEqual([0.9, 0.25]);
    expect(visibleDetections(all, 0.05)).toHaveLength(3);
  });

  it("counts every class, zeros included, in class order", () => {
    expect(countByClass([det(3, 0.9), det(3, 0.5), det(0, 0.4)], CLASSES)).toEqual([
      { id: 0, name: "longitudinal_crack", count: 1 },
      { id: 1, name: "transverse_crack", count: 0 },
      { id: 2, name: "alligator_crack", count: 0 },
      { id: 3, name: "pothole", count: 2 },
    ]);
  });

  it("lists only the classes found when a model has many", () => {
    const coco = Object.fromEntries(Array.from({ length: 80 }, (_, i) => [String(i), `class${i}`]));
    const found = { box: [0, 0, 1, 1] as [number, number, number, number], class_id: 5, class_name: "class5", confidence: 0.5 };
    expect(countByClass([found], coco)).toEqual([{ id: 5, name: "class5", count: 1 }]);
  });

  it("formats names, percentages and sizes for people", () => {
    expect(displayName("alligator_crack")).toBe("Alligator crack");
    expect(displayName("pothole")).toBe("Pothole");
    expect(percent(0.874)).toBe("87%");
    expect(boxSize(det(0, 0.5))).toBe("100 × 50 px");
  });

  it("shows only the scores recorded in the model card", () => {
    expect(recordedScores(null)).toEqual([]);
    expect(
      recordedScores({
        validation: { mAP50: 0.4768, "mAP50-95": 0.2144, precision: 0.55 },
        whole_image: { val: { mAP50: 0.4588, "mAP50-95": null } },
      }),
    ).toEqual([
      { label: "Validation mAP50", value: "0.477" },
      { label: "Validation mAP50-95", value: "0.214" },
      { label: "Whole-image mAP50 (val)", value: "0.459" },
    ]);
  });
});
