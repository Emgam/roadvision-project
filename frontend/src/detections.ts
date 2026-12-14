import type { Detection, ModelCard } from "./api";

// The dashboard asks the service once, at the lowest threshold the slider allows, and
// filters in the browser as the slider moves. That gives the same boxes as asking again
// at each threshold: non-maximum suppression keeps a box unless a *higher*-scoring box of
// the same class overlaps it, and boxes under the threshold are never higher-scoring.
export const CONF_FLOOR = 0.05;
export const CONF_STEP = 0.05;

export function visibleDetections(detections: Detection[], conf: number): Detection[] {
  return detections.filter((d) => d.confidence >= conf - 1e-9);
}

/** Count per class in class-id order. With a few classes (RDD2022 has four) every class
 *  is listed, zeros included, since "no potholes" is a finding too; with many classes
 *  only those found are. */
export function countByClass(
  detections: Detection[],
  classes: Record<string, string>,
  listAllUpTo = 8,
): { id: number; name: string; count: number }[] {
  const rows = Object.entries(classes)
    .map(([id, name]) => ({ id: Number(id), name, count: 0 }))
    .sort((a, b) => a.id - b.id);
  for (const detection of detections) {
    const row = rows.find((r) => r.id === detection.class_id);
    if (row) row.count += 1;
  }
  return rows.length <= listAllUpTo ? rows : rows.filter((row) => row.count > 0);
}

/** "longitudinal_crack" -> "Longitudinal crack" */
export function displayName(name: string): string {
  const words = name.replace(/[_-]+/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export const percent = (value: number): string => `${Math.round(value * 100)}%`;

// One colour per RDD2022 class, picked to stand out on grey asphalt; other models (for
// example a COCO test export) cycle through the same set by class id.
const CLASS_COLOURS: Record<string, string> = {
  longitudinal_crack: "#4C9AFF",
  transverse_crack: "#2EC4B6",
  alligator_crack: "#E05BB4",
  pothole: "#FF7A3D",
};
const CYCLE = ["#4C9AFF", "#2EC4B6", "#E05BB4", "#FF7A3D", "#9B8CFF", "#7BD94B"];

export function classColour(name: string, id: number): string {
  return CLASS_COLOURS[name] ?? CYCLE[id % CYCLE.length];
}

export function boxSize(detection: Detection): string {
  const [x1, y1, x2, y2] = detection.box;
  return `${Math.round(x2 - x1)} × ${Math.round(y2 - y1)} px`;
}

/** The numbers recorded with the model at export time; nothing here is computed. */
export function recordedScores(card: ModelCard | null): { label: string; value: string }[] {
  if (!card) return [];
  const rows: { label: string; value: string }[] = [];
  const fmt = (v: unknown) => (typeof v === "number" ? v.toFixed(3) : null);
  const validation = card.validation ?? {};
  for (const key of ["mAP50", "mAP50-95"]) {
    const value = fmt(validation[key]);
    if (value) rows.push({ label: `Validation ${key}`, value });
  }
  for (const [split, scores] of Object.entries(card.whole_image ?? {})) {
    for (const key of ["mAP50", "mAP50-95"]) {
      const value = fmt(scores?.[key]);
      if (value) rows.push({ label: `Whole-image ${key} (${split})`, value });
    }
  }
  return rows;
}
