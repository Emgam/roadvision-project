import type { ReactNode } from "react";
import type { ModelInfo } from "../api";
import { recordedScores } from "../detections";

function Row({ label, children, title }: { label: string; children: ReactNode; title?: string }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd title={title}>{children}</dd>
    </div>
  );
}

export function ModelPanel({ model }: { model: ModelInfo }) {
  const scores = recordedScores(model.card);
  const epoch = model.card?.source?.best_epoch;
  return (
    <section className="model" aria-labelledby="model-title">
      <h2 id="model-title">Model</h2>
      <dl>
        <Row label="Experiment">
          <span className="wrap">{model.experiment}</span>
        </Row>
        <Row label="Input size">{model.imgsz} px</Row>
        <Row label="Classes">{Object.keys(model.classes).length}</Row>
        {typeof epoch === "number" && <Row label="Best epoch">{epoch}</Row>}
        {scores.map((row) => (
          <Row key={row.label} label={row.label}>
            {row.value}
          </Row>
        ))}
        <Row label="Fingerprint" title={model.sha256}>
          sha256 {model.sha256.slice(0, 12)}
        </Row>
      </dl>
      <p className="quiet small">
        {scores.length > 0
          ? "Scores recorded when the model was evaluated, before export. They describe the validation photos, not the photo you upload."
          : "No evaluation scores were recorded with this model."}
      </p>
    </section>
  );
}
