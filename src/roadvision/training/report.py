"""``roadvision-train report``: one comparison of every experiment, from files on disk only.

Numbers come exclusively from the run folders (``runs/<experiment>/metrics.json`` written
by training, ``runs/<experiment>/coco_<split>/metrics.json`` written by
``roadvision-train evaluate``). An experiment without them is shown as **Pending**; no
value is ever estimated, copied from elsewhere or carried over from another experiment.

Two kinds of validation numbers are shown, and never mixed in one column:

* *Ultralytics val*: the validator Ultralytics ran on ``best.pt`` after training. For a
  tiled experiment (E4) it ran on validation TILES, so it is marked and excluded from the
  ranking;
* *whole-image*: :mod:`roadvision.training.final_eval`, identical for every experiment
  (sliced inference for tiled ones). This is the column the ranking uses when available.

Runs on an experimental split protocol carry another ``split_id`` and are listed apart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roadvision.training.config import TrainConfig, load_train_config
from roadvision.utils.paths import write_text_lf
from roadvision.utils.settings import Settings

PENDING = "Pending"
# Experiment code -> config file(s) under configs/train. Several files: one per model
# size; the one used depends on the winner of E1 (YOLO11n) vs E2 (YOLO11s).
REGISTRY: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("E0", ("yolo11n_baseline",)),
    ("E1", ("E1_yolo11n_640_rfs",)),
    ("E2", ("E2_yolo11s_640_rfs",)),
    ("E3", ("E3_yolo11n_960_rfs", "E3_yolo11s_960_rfs")),
    ("E4", ("E4_yolo11n_tiles1024_rfs", "E4_yolo11s_tiles1024_rfs")),
    ("E5a", ("E5a_yolo11n_640_clspw", "E5a_yolo11s_640_clspw")),
    ("E5b", ("E5b_yolo11n_640_unweighted", "E5b_yolo11s_640_unweighted")),
    ("A1", ("A1_yolo11n_640_default_aug",)),
)
DEPENDS_ON_WINNER = {"E3", "E4", "E5a", "E5b"}


class ReportError(RuntimeError):
    """The requested experiment cannot be resolved yet."""


@dataclass
class Row:
    code: str
    config: str
    config_obj: TrainConfig
    training: dict[str, Any] | None = None  # runs/<name>/metrics.json
    whole: dict[str, Any] | None = None  # runs/<name>/coco_<split>/metrics.json
    status: str = PENDING
    notes: list[str] = field(default_factory=list)

    @property
    def tiled(self) -> bool:
        return self.config_obj.data.tiles is not None

    @property
    def model(self) -> str:
        return self.config_obj.model.weights.removesuffix(".pt")


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_row(code: str, name: str, settings: Settings, split: str) -> Row:
    root = settings.project_root
    config = load_train_config(root / "configs" / "train" / f"{name}.yaml", root)
    run_dir = settings.runs_path / config.experiment.name
    row = Row(code, name, config)
    state = _read(run_dir / "roadvision_run.json")
    row.training = _read(run_dir / "metrics.json")
    row.whole = _read(run_dir / f"coco_{split}" / "metrics.json")
    if row.training is not None:
        row.status = "finished"
    elif state is not None:
        row.status = f"{state.get('status', 'started')} ({state.get('epochs_done', 0)} epochs)"
    return row


def winner_size(settings: Settings, split: str = "val") -> str:
    """``n`` or ``s``: the better of E1 (YOLO11n) and E2 (YOLO11s) on validation."""
    e1 = load_row("E1", REGISTRY[1][1][0], settings, split)
    e2 = load_row("E2", REGISTRY[2][1][0], settings, split)
    if e1.training is None or e2.training is None:
        raise ReportError("E1 and E2 must both be finished before E3, E4 and E5 can be chosen")
    a, b = quality(e1), quality(e2)
    if a is None or b is None:
        raise ReportError("E1 or E2 has no validation mAP50-95")
    return "s" if b[0] > a[0] else "n"  # a tie keeps the smaller, faster model


def resolve(code: str, settings: Settings, size: str | None = None) -> str:
    """Config name of experiment `code` (E3/E4/E5: for the E1/E2 winner, or `size`)."""
    for registered, names in REGISTRY:
        if registered.lower() == code.lower():
            if len(names) == 1:
                return names[0]
            chosen = size or winner_size(settings)
            return next(n for n in names if f"yolo11{chosen}_" in n)
    known = ", ".join(c for c, _ in REGISTRY)
    raise ReportError(f"unknown experiment {code!r}; known: {known}")


def quality(row: Row) -> tuple[float, str] | None:
    """mAP50-95 used to rank `row`, and its source; None when not comparable or missing."""
    if row.whole is not None and row.whole.get("mAP50-95") is not None:
        return float(row.whole["mAP50-95"]), "whole-image"
    if row.training is not None and not row.tiled:
        return float(row.training["overall"]["mAP50-95"]), "Ultralytics val"
    return None


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return PENDING
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def collect(settings: Settings, split: str = "val") -> list[Row]:
    rows = []
    for code, names in REGISTRY:
        loaded = [load_row(code, name, settings, split) for name in names]
        started = [r for r in loaded if r.status != PENDING]
        if started:
            rows.extend(started)
            continue
        if code in DEPENDS_ON_WINNER:
            try:
                size = winner_size(settings, split)
                rows.append(next(r for r in loaded if f"yolo11{size}_" in r.config))
            except ReportError:
                pending = loaded[0]
                pending.notes.append("model chosen after E1/E2")
                rows.append(pending)
        else:
            rows.append(loaded[0])
    return rows


def choose_best(rows: list[Row], tolerance: float) -> dict[str, Any]:
    """Best quality, and the cheapest model within `tolerance` mAP50-95 of it."""
    ranked = [(q, r) for r in rows if (q := quality(r)) is not None]
    if not ranked:
        return {"quality": None, "cost": None, "note": "no finished, comparable experiment yet"}
    sources = {q[1] for q, _ in ranked}
    if len(sources) > 1:  # never rank whole-image numbers against Ultralytics val numbers
        ranked = [(q, r) for q, r in ranked if q[1] == "whole-image"]
    best_q, best = max(ranked, key=lambda item: item[0][0])

    def cost(row: Row) -> tuple[float, float]:
        latency = (row.whole or {}).get("latency_ms_per_image")
        if latency is None and row.training is not None:
            latency = row.training.get("latency_ms")
        seconds = ((row.training or {}).get("training") or {}).get("train_seconds") or 0.0
        return (float(latency) if latency is not None else float("inf"), float(seconds))

    close = [(q, r) for q, r in ranked if q[0] >= best_q[0] - tolerance]
    cheap_q, cheap = min(close, key=lambda item: cost(item[1]))
    return {
        "metric": f"mAP50-95 ({best_q[1]})",
        "quality": {"experiment": best.code, "config": best.config, "mAP50-95": best_q[0]},
        "cost": {
            "experiment": cheap.code,
            "config": cheap.config,
            "mAP50-95": cheap_q[0],
            "latency_ms_per_image": cost(cheap)[0] if cost(cheap)[0] != float("inf") else None,
            "rule": f"fastest inference within {tolerance} mAP50-95 of the best",
        },
    }


def render(rows: list[Row], split: str, best: dict[str, Any]) -> str:
    lines = [
        "# RoadVision experiment comparison",
        "",
        f"Generated by `roadvision-train report --split {split}` from the run folders. "
        f"**{PENDING}** = no result on disk yet (nothing is estimated). E0 trains on the full "
        "training split; E1-E5 and A1 on dev50 (same validation images).",
        "",
        "| Exp | Config | Model | imgsz | Data | Balancing | Ultralytics val mAP50 | "
        "Ultralytics val mAP50-95 | Whole-image mAP50 | Whole-image mAP50-95 | "
        "Best / trained epochs | Stop | Train h | s/epoch | GPU GB | ms/image |",
        "|---|---|---|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        cfg = row.config_obj
        training = (row.training or {}).get("training") or {}
        overall = (row.training or {}).get("overall") or {}
        mark = " (tiles)" if row.tiled and row.training else ""
        epochs = (
            f"{training.get('best_epoch') or '?'} / {training.get('epochs_trained')}"
            if training else row.status if row.status != PENDING else PENDING
        )  # fmt: skip
        seconds = training.get("train_seconds")
        per_epoch = seconds / training["epochs_trained"] if seconds and training.get("epochs_trained") else None  # fmt: skip
        data = "full" if cfg.data.mode == "full" else cfg.data.mode.split(":")[-1]
        data += " + tiles" if row.tiled else ""
        latency = (row.whole or {}).get("latency_ms_per_image")
        if latency is None and row.training:
            latency = row.training.get("latency_ms")
        note = f" ({'; '.join(row.notes)})" if row.notes else ""
        lines.append(
            f"| {row.code} | `{row.config}`{note} | {row.model} | {cfg.train.imgsz} | {data} | "
            f"{cfg.balancing} | {_fmt(overall.get('mAP50'))}{mark} | "
            f"{_fmt(overall.get('mAP50-95'))}{mark} | {_fmt((row.whole or {}).get('mAP50'))} | "
            f"{_fmt((row.whole or {}).get('mAP50-95'))} | {epochs} | "
            f"{training.get('stopping_reason') or PENDING} | "
            f"{_fmt(seconds / 3600 if seconds else None, 2)} | {_fmt(per_epoch, 0)} | "
            f"{_fmt(training.get('gpu_mem_peak_gb'), 2)} | {_fmt(latency, 1)} |"
        )
    lines += ["", "## Best model", ""]
    if best.get("quality"):
        q, c = best["quality"], best["cost"]
        lines += [
            f"- by quality ({best['metric']}): **{q['experiment']}** (`{q['config']}`), "
            f"{q['mAP50-95']:.4f};",
            f"- by cost ({c['rule']}): **{c['experiment']}** (`{c['config']}`), "
            f"{c['mAP50-95']:.4f}, {_fmt(c['latency_ms_per_image'], 1)} ms/image.",
        ]
    else:
        lines.append(f"{PENDING}: {best.get('note')}.")
    lines += ["", "## Per class (whole-image if evaluated, else Ultralytics val)", ""]
    lines += ["| Exp | Class | AP50 | AP50-95 | Precision | Recall | Objects | Source |",
              "|---|---|---:|---:|---:|---:|---:|---|"]  # fmt: skip
    for row in rows:
        source, per_class = None, None
        if row.whole is not None:
            source, per_class = "whole-image", row.whole["per_class"]
        elif row.training is not None:
            source = "Ultralytics val" + (" (tiles)" if row.tiled else "")
            per_class = row.training.get("per_class", {})
        if not per_class:
            lines.append(f"| {row.code} | all | {PENDING} | {PENDING} | {PENDING} | {PENDING} | {PENDING} | |")  # fmt: skip
            continue
        for name, v in per_class.items():
            objects = v.get("objects", v.get("instances"))
            lines.append(
                f"| {row.code} | {name} | {_fmt(v.get('AP50'))} | {_fmt(v.get('AP50-95'))} | "
                f"{_fmt(v.get('precision'))} | {_fmt(v.get('recall'))} | "
                f"{_fmt(int(objects) if objects is not None else None)} | {source} |"
            )
    lines += ["", "## Per object size and per country (whole-image mAP50-95)", ""]
    countries = sorted({c for r in rows if r.whole for c in r.whole.get("countries", {})})
    header = ["Exp", "small", "medium", "large", *countries]
    lines += ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    for row in rows:
        if row.whole is None:
            lines.append(f"| {row.code} | " + " | ".join([PENDING] * (len(header) - 1)) + " |")
            continue
        sizes = [_fmt(row.whole["sizes"][b].get("mAP50-95")) for b in ("small", "medium", "large")]
        by_country = [_fmt(row.whole["countries"].get(c, {}).get("mAP50-95")) for c in countries]
        lines.append(f"| {row.code} | " + " | ".join(sizes + by_country) + " |")
    return "\n".join(lines) + "\n"


def write_report(settings: Settings, split: str, out_dir: Path | None, tolerance: float = 0.01) -> tuple[str, dict[str, Any]]:  # fmt: skip
    rows = collect(settings, split)
    best = choose_best(rows, tolerance)
    text = render(rows, split, best)
    summary = {
        "split": split,
        "best": best,
        "experiments": [
            {
                "code": r.code,
                "config": r.config,
                "status": r.status,
                "ultralytics_val": (r.training or {}).get("overall"),
                "ultralytics_val_on_tiles": bool(r.tiled and r.training),
                "whole_image": (
                    {k: (r.whole or {}).get(k) for k in ("mAP50", "mAP50-95")} if r.whole else None
                ),
                "training": (r.training or {}).get("training"),
            }
            for r in rows
        ],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_text_lf(out_dir / "README.md", text)
        write_text_lf(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    return text, summary
