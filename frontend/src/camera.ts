// Webcam frames for /predict. Kept apart from the component so tests can replace it
// (jsdom has no camera, no video decoding and no canvas).

export interface CapturedFrame {
  file: File;
  width: number;
  height: number;
}

/** Frames are sent at most this size on their longer side: the model works at its own
 *  input size (640 px) anyway, so larger frames would only cost upload and decoding. */
export function frameSize(videoWidth: number, videoHeight: number, maxSide: number) {
  const scale = Math.min(1, maxSide / Math.max(videoWidth, videoHeight));
  return { width: Math.round(videoWidth * scale), height: Math.round(videoHeight * scale) };
}

export async function grabFrame(
  video: HTMLVideoElement,
  maxSide: number,
  canvas: HTMLCanvasElement = document.createElement("canvas"),
): Promise<CapturedFrame> {
  if (!video.videoWidth || !video.videoHeight) {
    throw new Error("The camera has not sent a picture yet.");
  }
  const { width, height } = frameSize(video.videoWidth, video.videoHeight, maxSide);
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("This browser cannot capture camera frames.");
  context.drawImage(video, 0, 0, width, height);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
  if (!blob) throw new Error("A camera frame could not be captured.");
  return { file: new File([blob], "webcam.jpg", { type: "image/jpeg" }), width, height };
}

/** What to tell the person when the camera cannot start. */
export function cameraError(error: unknown): string {
  const name = error instanceof DOMException || error instanceof Error ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Camera access was refused. Allow the camera for this page in the browser's site settings, then start it again.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No camera was found on this device.";
  }
  if (name === "NotReadableError") {
    return "The camera is in use by another application. Close it and start the camera again.";
  }
  return error instanceof Error ? error.message : String(error);
}

export function cameraSupported(): boolean {
  return typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
}
