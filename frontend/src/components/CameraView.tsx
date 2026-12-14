import { useCallback, useEffect, useRef, useState } from "react";
import { predict, type Detection, type Prediction } from "../api";
import { cameraError, cameraSupported, grabFrame } from "../camera";
import { CONF_FLOOR } from "../detections";
import { BoxesOverlay, Frame } from "./ImageView";

interface Props {
  imgsz: number;
  detections: Detection[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  onFrame: (result: Prediction | null) => void;
}

type Status = "idle" | "starting" | "live";

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

// Live detection on the webcam. One frame is in flight at a time: the next one is taken
// when the answer to the previous one arrives, so the rate adapts to the API's speed and
// requests never pile up. The boxes are drawn over the live video, one request behind it.
export function CameraView({ imgsz, detections, selected, onSelect, onFrame }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const running = useRef(false);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [videoSize, setVideoSize] = useState({ width: 16, height: 9 });
  const [frame, setFrame] = useState<{ width: number; height: number } | null>(null);
  const [stats, setStats] = useState<{ fps: number; ms: number } | null>(null);

  const stop = useCallback(() => {
    running.current = false;
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    setStatus("idle");
    setFrame(null);
    setStats(null);
    onFrame(null);
  }, [onFrame]);

  // Leaving the camera mode (or the page) always releases the camera.
  useEffect(
    () => () => {
      running.current = false;
      stream.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  const loop = async () => {
    let last = performance.now();
    while (running.current && video.current) {
      try {
        const captured = await grabFrame(video.current, imgsz);
        const sent = performance.now();
        const result = await predict(captured.file, CONF_FLOOR);
        if (!running.current) break;
        const now = performance.now();
        setFrame({ width: result.image.width, height: result.image.height });
        setStats({ fps: 1000 / Math.max(1, now - last), ms: now - sent });
        onFrame(result);
        last = now;
      } catch (problem) {
        if (!running.current) break;
        if (problem instanceof Error && problem.message.startsWith("The camera has not sent")) {
          await wait(100);
          continue;
        }
        stop();
        setError(problem instanceof Error ? problem.message : String(problem));
        break;
      }
    }
  };

  const start = async () => {
    setError(null);
    if (!cameraSupported()) {
      setError("The camera needs a secure page: open the dashboard at http://localhost or over HTTPS.");
      return;
    }
    setStatus("starting");
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      stream.current = media;
      const element = video.current;
      if (!element) throw new Error("The video element is missing.");
      element.srcObject = media;
      await element.play();
      if (element.videoWidth && element.videoHeight) {
        setVideoSize({ width: element.videoWidth, height: element.videoHeight });
      }
      running.current = true;
      setStatus("live");
      void loop();
    } catch (problem) {
      stop();
      setError(cameraError(problem));
    }
  };

  return (
    <div className="camera">
      {status !== "live" && (
        <div className="dropzone">
          <p className="drop-title">Point a camera at the road</p>
          <button type="button" className="primary" disabled={status === "starting"} onClick={() => void start()}>
            {status === "starting" ? "Starting camera…" : "Start camera"}
          </button>
          <p className="drop-hint">
            The browser asks for permission first. Frames go to the API one at a time and are not stored.
          </p>
        </div>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div hidden={status !== "live"} className="live-wrap">
        <Frame width={videoSize.width} height={videoSize.height} live>
          <video
            ref={video}
            muted
            playsInline
            aria-label="Live camera"
            onLoadedMetadata={(event) => {
              const element = event.currentTarget;
              if (element.videoWidth && element.videoHeight) {
                setVideoSize({ width: element.videoWidth, height: element.videoHeight });
              }
            }}
          />
          {frame && (
            <BoxesOverlay
              width={frame.width}
              height={frame.height}
              detections={detections}
              selected={selected}
              onSelect={onSelect}
            />
          )}
        </Frame>
      </div>
      {status === "live" && (
        <div className="caption">
          <span className="live-dot">Live</span>
          <span>{stats ? `${stats.fps.toFixed(1)} frames/s` : "Waiting for the first frame"}</span>
          {stats && <span>{Math.round(stats.ms)} ms per frame</span>}
          <button type="button" className="secondary" onClick={stop}>
            Stop camera
          </button>
        </div>
      )}
    </div>
  );
}
