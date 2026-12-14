import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, getHealth, getModel, predict, type ModelInfo, type Prediction } from "./api";
import { CameraView } from "./components/CameraView";
import { ACCEPTED, DropZone } from "./components/DropZone";
import { Findings } from "./components/Findings";
import { ImageView } from "./components/ImageView";
import { ModelPanel } from "./components/ModelPanel";
import { CONF_FLOOR, CONF_STEP, visibleDetections } from "./detections";

type Service =
  | { kind: "checking" }
  | { kind: "down"; message: string }
  | { kind: "no-model"; reason: string }
  | { kind: "ready"; model: ModelInfo };

type Mode = "photo" | "camera";

type Inspection =
  | { kind: "idle" }
  | { kind: "working"; src: string }
  | { kind: "done"; src: string; result: Prediction }
  | { kind: "failed"; message: string };

const snap = (value: number) =>
  Math.min(0.95, Math.max(CONF_FLOOR, Math.round(value / CONF_STEP) * CONF_STEP));

export function App() {
  const [service, setService] = useState<Service>({ kind: "checking" });
  const [inspection, setInspection] = useState<Inspection>({ kind: "idle" });
  const [conf, setConf] = useState(0.25);
  const [selected, setSelected] = useState<number | null>(null);
  const [mode, setMode] = useState<Mode>("photo");
  const [live, setLive] = useState<Prediction | null>(null);
  const onFrame = useCallback((result: Prediction | null) => setLive(result), []);

  const check = useCallback(async () => {
    setService({ kind: "checking" });
    try {
      const health = await getHealth();
      if (!health.model_loaded) {
        setService({ kind: "no-model", reason: health.model_error ?? "No model is loaded." });
        return;
      }
      const model = await getModel();
      setService({ kind: "ready", model });
      setConf(snap(model.defaults.conf));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (error instanceof ApiError && error.status === 503) setService({ kind: "no-model", reason: message });
      else setService({ kind: "down", message });
    }
  }, []);

  useEffect(() => {
    void check();
  }, [check]);

  const src = inspection.kind === "working" || inspection.kind === "done" ? inspection.src : null;
  useEffect(() => {
    return () => {
      if (src) URL.revokeObjectURL(src);
    };
  }, [src]);

  const inspect = async (file: File, model: ModelInfo) => {
    setSelected(null);
    if (file.type && !ACCEPTED.includes(file.type)) {
      setInspection({
        kind: "failed",
        message: `${file.name} is not a photo the model can read. Choose a JPEG, PNG, BMP or WebP file.`,
      });
      return;
    }
    if (file.size > model.limits.max_upload_mb * 1024 * 1024) {
      const mb = (file.size / 1024 / 1024).toFixed(1);
      setInspection({
        kind: "failed",
        message: `${file.name} is ${mb} MB; the limit is ${model.limits.max_upload_mb} MB.`,
      });
      return;
    }
    const url = URL.createObjectURL(file);
    setInspection({ kind: "working", src: url });
    try {
      const result = await predict(file, CONF_FLOOR);
      setInspection({ kind: "done", src: url, result });
    } catch (error) {
      // leaving "working" revokes the preview URL (see the effect above)
      const message = error instanceof Error ? error.message : String(error);
      setInspection({ kind: "failed", message });
      if (error instanceof ApiError && (error.status === 503 || error.status === 0)) void check();
    }
  };

  const current = mode === "camera" ? live : inspection.kind === "done" ? inspection.result : null;
  const shown = useMemo(() => (current ? visibleDetections(current.detections, conf) : []), [current, conf]);

  return (
    <div className="app">
      <header className="masthead">
        <div className="brand">
          <span className="lane" aria-hidden="true" />
          <div>
            <h1>RoadVision</h1>
            <p>Road damage inspection</p>
          </div>
        </div>
        <ServiceStatus service={service} />
      </header>

      <main className="workspace">
        <section className="stage" aria-label={mode === "camera" ? "Camera" : "Photo"}>
          {service.kind === "ready" && (
            <div className="modes" role="group" aria-label="Input">
              {(["photo", "camera"] as const).map((value) => (
                <button
                  key={value}
                  type="button"
                  aria-pressed={mode === value}
                  onClick={() => {
                    setSelected(null);
                    setMode(value);
                  }}
                >
                  {value === "photo" ? "Photo" : "Camera"}
                </button>
              ))}
            </div>
          )}
          {service.kind === "ready" && mode === "camera" ? (
            <CameraView
              imgsz={service.model.imgsz}
              detections={shown}
              selected={selected}
              onSelect={setSelected}
              onFrame={onFrame}
            />
          ) : (
            <Stage
              service={service}
              inspection={inspection}
              shown={shown}
              selected={selected}
              onSelect={setSelected}
              onFile={(file) => service.kind === "ready" && void inspect(file, service.model)}
              onReset={() => setInspection({ kind: "idle" })}
              onRetry={() => void check()}
            />
          )}
        </section>

        <aside className="rail">
          {current && service.kind === "ready" ? (
            <Findings
              classes={service.model.classes}
              detections={shown}
              conf={conf}
              onConf={(value) => {
                setSelected(null);
                setConf(value);
              }}
              selected={selected}
              onSelect={setSelected}
            />
          ) : (
            <section className="findings">
              <h2>Findings</h2>
              <p className="quiet">
                Cracks and potholes the model finds are listed here, with how sure it is of
                each{mode === "camera" ? ", updated with every camera frame" : ""}.
              </p>
            </section>
          )}
          {service.kind === "ready" && <ModelPanel model={service.model} />}
        </aside>
      </main>
    </div>
  );
}

function ServiceStatus({ service }: { service: Service }) {
  const text = {
    checking: "Connecting to the service",
    down: "Service unreachable",
    "no-model": "No model loaded",
    ready: "Model ready",
  }[service.kind];
  return (
    <p className={`status ${service.kind}`} role="status">
      <span className="dot" aria-hidden="true" />
      {text}
    </p>
  );
}

interface StageProps {
  service: Service;
  inspection: Inspection;
  shown: ReturnType<typeof visibleDetections>;
  selected: number | null;
  onSelect: (index: number | null) => void;
  onFile: (file: File) => void;
  onReset: () => void;
  onRetry: () => void;
}

function Stage({ service, inspection, shown, selected, onSelect, onFile, onReset, onRetry }: StageProps) {
  if (service.kind === "checking") return <p className="stage-note">Connecting to the inference service…</p>;
  if (service.kind === "down" || service.kind === "no-model") {
    return (
      <div className="stage-note problem">
        <h2>{service.kind === "down" ? "The inference service did not answer" : "No model is loaded"}</h2>
        <p>{service.kind === "down" ? service.message : service.reason}</p>
        <button type="button" className="primary" onClick={onRetry}>
          Check again
        </button>
      </div>
    );
  }
  const maxMb = service.model.limits.max_upload_mb;
  if (inspection.kind === "working") {
    return (
      <div className="working">
        <img className="preview" src={inspection.src} alt="Photo being inspected" />
        <p className="working-note" role="status">
          Inspecting…
        </p>
      </div>
    );
  }
  if (inspection.kind === "done") {
    const { image, timing_ms } = inspection.result;
    return (
      <>
        <ImageView
          src={inspection.src}
          width={image.width}
          height={image.height}
          detections={shown}
          selected={selected}
          onSelect={onSelect}
        />
        <div className="caption">
          <span className="wrap">{image.filename}</span>
          <span>
            {image.width} × {image.height} px
          </span>
          <span>Inspected in {Math.round(timing_ms.inference)} ms</span>
          <button type="button" className="secondary" onClick={onReset}>
            Inspect another photo
          </button>
        </div>
      </>
    );
  }
  return (
    <>
      {inspection.kind === "failed" && (
        <p className="error" role="alert">
          {inspection.message}
        </p>
      )}
      <DropZone maxMb={maxMb} disabled={false} onFile={onFile} />
    </>
  );
}
