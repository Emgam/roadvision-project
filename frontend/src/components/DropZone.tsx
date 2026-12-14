import { useRef, useState } from "react";

export const ACCEPTED = ["image/jpeg", "image/png", "image/bmp", "image/webp"];

interface Props {
  maxMb: number;
  disabled: boolean;
  onFile: (file: File) => void;
}

export function DropZone({ maxMb, disabled, onFile }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const take = (files: FileList | null) => {
    const file = files?.[0];
    if (file) onFile(file);
  };
  return (
    <div
      className={over ? "dropzone over" : "dropzone"}
      onDragOver={(event) => {
        event.preventDefault();
        if (!disabled) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(event) => {
        event.preventDefault();
        setOver(false);
        if (!disabled) take(event.dataTransfer.files);
      }}
    >
      <p className="drop-title">Drop a road photo here</p>
      <button type="button" className="primary" disabled={disabled} onClick={() => input.current?.click()}>
        Choose photo
      </button>
      <p className="drop-hint">
        JPEG, PNG, BMP or WebP, up to {maxMb} MB. Dashcam and phone photos work best.
      </p>
      <input
        ref={input}
        type="file"
        accept={ACCEPTED.join(",")}
        hidden
        data-testid="file-input"
        onChange={(event) => {
          take(event.target.files);
          event.target.value = "";
        }}
      />
    </div>
  );
}
