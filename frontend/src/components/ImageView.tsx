import type { Detection } from "../api";
import { classColour, displayName, percent } from "../detections";

interface Props {
  src: string;
  width: number;
  height: number;
  detections: Detection[];
  selected: number | null;
  onSelect: (index: number | null) => void;
}

// The photo with its boxes. The overlay's viewBox is the image's own pixel grid (as the
// service measured it, after EXIF rotation, which browsers apply to <img> too), so boxes
// stay on the damage at any display size.
export function ImageView({ src, width, height, detections, selected, onSelect }: Props) {
  // Label height as a share of the photo, so it reads at about 14-20 px on screen
  // whatever the photo's resolution.
  const label = Math.max(10, Math.round(Math.max(width, height) / 50));
  return (
    // Width is capped so the height stays under 74vh: the figure then has exactly the
    // photo's proportions and the overlay cannot drift off it.
    <figure
      className="photo"
      style={{ aspectRatio: `${width} / ${height}`, width: `min(100%, calc(74vh * ${(width / height).toFixed(4)}))` }}
    >
      <img src={src} alt="Uploaded road photo" draggable={false} />
      <svg
        className="overlay"
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`${detections.length} damage ${detections.length === 1 ? "area" : "areas"} marked`}
      >
        {detections.map((d, index) => {
          const [x1, y1, x2, y2] = d.box;
          const colour = classColour(d.class_name, d.class_id);
          const dimmed = selected !== null && selected !== index;
          const text = `${displayName(d.class_name)} ${percent(d.confidence)}`;
          const above = y1 - label * 1.5 >= 0;
          const tagY = above ? y1 - label * 1.5 : y1;
          return (
            <g
              key={index}
              className={dimmed ? "box dimmed" : selected === index ? "box selected" : "box"}
              onMouseEnter={() => onSelect(index)}
              onMouseLeave={() => onSelect(null)}
            >
              <rect
                x={x1}
                y={y1}
                width={x2 - x1}
                height={y2 - y1}
                fill="none"
                stroke={colour}
                strokeWidth={selected === index ? 4 : 2.5}
                vectorEffect="non-scaling-stroke"
              />
              <rect
                x={x1}
                y={tagY}
                width={text.length * label * 0.56 + label * 0.8}
                height={label * 1.5}
                fill={colour}
              />
              <text x={x1 + label * 0.4} y={tagY + label * 1.1} fontSize={label} className="tag">
                {text}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
