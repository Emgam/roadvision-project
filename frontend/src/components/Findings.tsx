import type { Detection } from "../api";
import {
  CONF_FLOOR,
  CONF_STEP,
  boxSize,
  classColour,
  countByClass,
  displayName,
  percent,
} from "../detections";

interface Props {
  classes: Record<string, string>;
  detections: Detection[];
  conf: number;
  onConf: (conf: number) => void;
  selected: number | null;
  onSelect: (index: number | null) => void;
}

export function Findings({ classes, detections, conf, onConf, selected, onSelect }: Props) {
  const counts = countByClass(detections, classes);
  return (
    <section className="findings" aria-labelledby="findings-title">
      <h2 id="findings-title">Findings</h2>
      <ul className="tally" aria-label="Count by type">
        {counts.map((row) => (
          <li key={row.id} className={row.count ? "" : "none"}>
            <span className="swatch" style={{ background: classColour(row.name, row.id) }} />
            <span className="tally-name">{displayName(row.name)}</span>
            <span className="tally-count" aria-label={`${row.count} found`}>
              {row.count}
            </span>
          </li>
        ))}
      </ul>

      <label className="threshold">
        <span>
          Show damage found with at least <strong>{percent(conf)}</strong> confidence
        </span>
        <input
          type="range"
          min={CONF_FLOOR}
          max={0.95}
          step={CONF_STEP}
          value={conf}
          onChange={(event) => onConf(Number(event.target.value))}
        />
      </label>

      {detections.length === 0 ? (
        <p className="quiet">
          Nothing found at {percent(conf)} or more. Lower the threshold to see weaker
          candidates.
        </p>
      ) : (
        <ol className="detections" aria-label="Damage found">
          {detections.map((d, index) => (
            <li key={index}>
              <button
                type="button"
                className={selected === index ? "active" : ""}
                onMouseEnter={() => onSelect(index)}
                onMouseLeave={() => onSelect(null)}
                onFocus={() => onSelect(index)}
                onBlur={() => onSelect(null)}
              >
                <span className="swatch" style={{ background: classColour(d.class_name, d.class_id) }} />
                <span className="det-name">{displayName(d.class_name)}</span>
                <span className="det-conf">{percent(d.confidence)}</span>
                <span className="det-size">{boxSize(d)}</span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
